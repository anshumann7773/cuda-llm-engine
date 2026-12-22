// The language model on the GPU, with one kernel for every step.
// Follows engine/model.py and engine_cpu.cpp.
#include <algorithm>
#include <cmath>

#include "cli.h"
#include "cuda_common.h"
#include "kernels.h"
#include "simd.h"

class CudaEngine : public Engine {
public:
    CudaEngine(const ModelFile& file, bool by_columns, int max_tokens, int max_new)
        : Engine(file.config, max_tokens), file_(file), by_columns_(by_columns),
          weights_(arrange(file, by_columns)),
          keys_(cache_size() * config.layers), values_(cache_size() * config.layers),
          cos_(angles(false)), sin_(angles(true)),
          tokens_(max_new), x_(numbers(max_new, config.dim)), y_(numbers(max_new, config.dim)),
          normed_(numbers(max_new, config.dim)), q_(numbers(max_new, config.dim)),
          k_(numbers(max_new, kv_dim())), v_(numbers(max_new, kv_dim())),
          mixed_(numbers(max_new, config.dim)),
          attention_(numbers(max_new, config.heads) * max_tokens),
          gate_(numbers(max_new, config.hidden_dim)), up_(numbers(max_new, config.hidden_dim)),
          scores_(config.vocab) {}

    std::vector<float> forward(const std::vector<int>& tokens, bool all_scores) override {
        const int n = int(tokens.size()), dim = config.dim;
        tokens_.upload(tokens);
        embed<<<blocks_for(numbers(n, dim), THREADS), THREADS>>>(
            x_.data(), table(file_.embedding), tokens_.data(), n, config.vocab, dim, by_columns_);

        for (int i = 0; i < config.layers; ++i) {
            const Layer& layer = file_.layers[i];
            normalize(layer.attention_norm, n);
            attention(i, n);
            add<<<blocks_for(numbers(n, dim), THREADS), THREADS>>>(x_.data(), y_.data(), n * dim);
            normalize(layer.feed_forward_norm, n);
            feed_forward(layer, n);
            add<<<blocks_for(numbers(n, dim), THREADS), THREADS>>>(x_.data(), y_.data(), n * dim);
        }
        length += n;
        normalize(file_.final_norm, n);

        // Usually only the last token's scores are needed. The tests ask for all of them.
        std::vector<float> result;
        for (int t = all_scores ? 0 : n - 1; t < n; ++t) {
            multiply(scores_.data(), normed_.data() + size_t(t) * dim, file_.output, 1, config.vocab, dim);
            const std::vector<float> row = scores_.download(config.vocab);
            result.insert(result.end(), row.begin(), row.end());
        }
        CHECK(cudaGetLastError());          // catches a kernel that could not start
        return result;
    }

private:
    static size_t numbers(int tokens, int width) { return size_t(tokens) * width; }
    int kv_dim() const { return config.kv_heads * config.head_dim(); }
    size_t cache_size() const { return size_t(max_tokens) * kv_dim(); }         // of one layer
    const float* table(size_t position) const { return weights_.data() + position; }

    // Converts the weights to float and, if asked, turns every table on its side.
    static std::vector<float> arrange(const ModelFile& file, bool by_columns) {
        const Config& c = file.config;
        std::vector<float> result(file.numbers.size());
        auto add_table = [&](size_t start, int rows, int columns) {
            for (int r = 0; r < rows; ++r)
                for (int i = 0; i < columns; ++i)
                    result[start + place(r, i, rows, columns, by_columns)] =
                        to_float(file.numbers[start + size_t(r) * columns + i]);
        };
        const int kv_dim = c.kv_heads * c.head_dim();
        add_table(file.embedding, c.vocab, c.dim);
        for (const Layer& l : file.layers) {
            add_table(l.attention_norm, 1, c.dim);
            add_table(l.q, c.dim, c.dim);
            add_table(l.k, kv_dim, c.dim);
            add_table(l.v, kv_dim, c.dim);
            add_table(l.o, c.dim, c.dim);
            add_table(l.feed_forward_norm, 1, c.dim);
            add_table(l.gate, c.hidden_dim, c.dim);
            add_table(l.up, c.hidden_dim, c.dim);
            add_table(l.down, c.dim, c.hidden_dim);
        }
        add_table(file.final_norm, 1, c.dim);
        if (!c.tied) add_table(file.output, c.vocab, c.dim);
        return result;
    }

    // The sine or cosine of the angle for every position and pair of numbers.
    std::vector<float> angles(bool sine) const {
        const int pairs = config.head_dim() / 2;
        std::vector<float> result;
        for (int position = 0; position < max_tokens; ++position)
            for (int i = 0; i < pairs; ++i) {
                const double angle = position * std::pow(double(config.rope_theta), -double(i) / pairs);
                result.push_back(float(sine ? std::sin(angle) : std::cos(angle)));
            }
        return result;
    }

    void multiply(float* y, const float* x, size_t weights, int n, int rows, int columns) {
        matmul<<<blocks_for(numbers(n, rows), THREADS), THREADS>>>(
            y, x, table(weights), n, rows, columns, by_columns_);
    }

    void normalize(size_t weights, int n) {
        rms_norm<<<n, VECTOR_THREADS>>>(normed_.data(), x_.data(), table(weights), config.dim,
                                        config.norm_eps);
    }

    void attention(int index, int n) {
        const Layer& layer = file_.layers[index];
        const int dim = config.dim, head_dim = config.head_dim(), heads = config.heads;
        const int kv_heads = config.kv_heads, sharing = heads / kv_heads;
        float* keys = keys_.data() + index * cache_size();
        float* values = values_.data() + index * cache_size();

        multiply(q_.data(), normed_.data(), layer.q, n, dim, dim);
        multiply(k_.data(), normed_.data(), layer.k, n, kv_dim(), dim);
        multiply(v_.data(), normed_.data(), layer.v, n, kv_dim(), dim);
        apply_rope<<<blocks_for(numbers(n, dim) / 2, THREADS), THREADS>>>(
            q_.data(), cos_.data(), sin_.data(), n, heads, head_dim, length);
        apply_rope<<<blocks_for(numbers(n, kv_dim()) / 2, THREADS), THREADS>>>(
            k_.data(), cos_.data(), sin_.data(), n, kv_heads, head_dim, length);
        append_to_cache<<<blocks_for(numbers(n, kv_dim()), THREADS), THREADS>>>(
            keys, k_.data(), n, kv_heads, head_dim, length, max_tokens);
        append_to_cache<<<blocks_for(numbers(n, kv_dim()), THREADS), THREADS>>>(
            values, v_.data(), n, kv_heads, head_dim, length, max_tokens);

        const int positions = length + n;
        attention_scores<<<blocks_for(numbers(n, heads) * positions, THREADS), THREADS>>>(
            attention_.data(), q_.data(), keys, n, heads, sharing, head_dim, length, max_tokens);
        softmax<<<n * heads, VECTOR_THREADS>>>(attention_.data(), positions);
        attention_mix<<<blocks_for(numbers(n, dim), THREADS), THREADS>>>(
            mixed_.data(), attention_.data(), values, n, heads, sharing, head_dim, length, max_tokens);
        multiply(y_.data(), mixed_.data(), layer.o, n, dim, dim);
    }

    void feed_forward(const Layer& layer, int n) {
        const int dim = config.dim, hidden = config.hidden_dim;
        multiply(gate_.data(), normed_.data(), layer.gate, n, hidden, dim);
        multiply(up_.data(), normed_.data(), layer.up, n, hidden, dim);
        apply_gate<<<blocks_for(numbers(n, hidden), THREADS), THREADS>>>(up_.data(), gate_.data(), n * hidden);
        multiply(y_.data(), up_.data(), layer.down, n, dim, hidden);
    }

    const ModelFile& file_;
    const bool by_columns_;
    GpuArray<float> weights_, keys_, values_, cos_, sin_;
    GpuArray<int> tokens_;
    GpuArray<float> x_, y_, normed_, q_, k_, v_, mixed_, attention_, gate_, up_, scores_;
};

int main(int argc, char** argv) {
    const Options options(argc, argv, {{"--layout", "columns"}});
    const std::string layout = options["--layout"];
    if (layout != "rows" && layout != "columns") fail("--layout has to be rows or columns");
    const ModelFile file = load_model(options.model);
    CudaEngine engine(file, layout == "columns", options.max_tokens(), int(options.prompt.size()));
    run(engine, options);
}
