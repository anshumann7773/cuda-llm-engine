// The language model on the CPU. Follows engine/model.py step by step.
#include <cmath>
#include <memory>

#include "cli.h"
#include "matmul.h"
#include "model_file.h"

// W is how the weights are kept in memory: float (4 bytes) or uint16_t (bfloat16, 2 bytes).
template <class W>
class CpuEngine : public Engine {
public:
    CpuEngine(const ModelFile& file, MatMul kind, int max_tokens)
        : Engine(file.config, max_tokens), file_(file), kind_(kind) {
        weights_.reserve(file.numbers.size());
        for (uint16_t number : file.numbers) {
            if constexpr (std::is_same_v<W, float>) weights_.push_back(to_float(number));
            else weights_.push_back(number);
        }
        const size_t cache = size_t(config.layers) * config.kv_heads * max_tokens * config.head_dim();
        keys_.resize(cache);
        values_.resize(cache);

        const int pairs = config.head_dim() / 2;
        for (int position = 0; position < max_tokens; ++position)
            for (int i = 0; i < pairs; ++i) {
                const double angle = position * std::pow(double(config.rope_theta), -double(i) / pairs);
                cos_.push_back(float(std::cos(angle)));
                sin_.push_back(float(std::sin(angle)));
            }
    }

    std::vector<float> forward(const std::vector<int>& tokens, bool all_scores) override {
        const int n = int(tokens.size()), dim = config.dim;
        check_room(n);
        std::vector<float> x(size_t(n) * dim), y(x.size()), normed(x.size());
        for (int t = 0; t < n; ++t) {
            const W* row = table(file_.embedding) + size_t(tokens[t]) * dim;
            for (int i = 0; i < dim; ++i) x[size_t(t) * dim + i] = to_float(row[i]);
        }

        for (int i = 0; i < config.layers; ++i) {
            const Layer& layer = file_.layers[i];
            rms_norm(normed, x, layer.attention_norm);
            attention(y, normed, i, n);
            for (size_t k = 0; k < x.size(); ++k) x[k] += y[k];
            rms_norm(normed, x, layer.feed_forward_norm);
            feed_forward(y, normed, layer, n);
            for (size_t k = 0; k < x.size(); ++k) x[k] += y[k];
        }
        length += n;

        // Only the last token's scores are needed to choose the next token.
        rms_norm(normed, x, file_.final_norm);
        const int rows = all_scores ? n : 1;
        std::vector<float> scores(size_t(rows) * config.vocab);
        multiply(scores.data(), normed.data() + size_t(n - rows) * dim, file_.output,
                 rows, config.vocab, dim);
        return scores;
    }

private:
    const W* table(size_t position) const { return weights_.data() + position; }

    void multiply(float* y, const float* x, size_t weights, int tokens, int rows, int columns) {
        matmul(kind_, y, x, table(weights), tokens, rows, columns);
    }

    void rms_norm(std::vector<float>& y, const std::vector<float>& x, size_t weights) {
        const int dim = config.dim;
        const W* w = table(weights);
        for (size_t start = 0; start < x.size(); start += dim) {
            float total = 0;
            for (int i = 0; i < dim; ++i) total += x[start + i] * x[start + i];
            const float scale = 1 / std::sqrt(total / dim + config.norm_eps);
            for (int i = 0; i < dim; ++i) y[start + i] = x[start + i] * scale * to_float(w[i]);
        }
    }

    // Rotates the vector of one head by the angles that belong to a position.
    void apply_rope(float* x, int position) const {
        const int half = config.head_dim() / 2;
        const float* cos = &cos_[size_t(position) * half];
        const float* sin = &sin_[size_t(position) * half];
        for (int i = 0; i < half; ++i) {
            const float a = x[i], b = x[i + half];
            x[i] = a * cos[i] - b * sin[i];
            x[i + half] = b * cos[i] + a * sin[i];
        }
    }

    void attention(std::vector<float>& y, const std::vector<float>& x, int index, int n) {
        const Layer& layer = file_.layers[index];
        const int dim = config.dim, head_dim = config.head_dim(), kv_dim = config.kv_heads * head_dim;
        std::vector<float> q(size_t(n) * dim), k(size_t(n) * kv_dim), v(k.size()), mixed(q.size());
        multiply(q.data(), x.data(), layer.q, n, dim, dim);
        multiply(k.data(), x.data(), layer.k, n, kv_dim, dim);
        multiply(v.data(), x.data(), layer.v, n, kv_dim, dim);

        // Cache layout: layer, head, token, number. One head's keys lie side by side.
        auto cache = [&](std::vector<float>& numbers, int head) {
            return numbers.data() + (size_t(index) * config.kv_heads + head) * max_tokens * head_dim;
        };
        for (int t = 0; t < n; ++t)
            for (int head = 0; head < config.kv_heads; ++head) {
                float* key = &k[size_t(t) * kv_dim + head * head_dim];
                const float* value = &v[size_t(t) * kv_dim + head * head_dim];
                apply_rope(key, length + t);
                const size_t place = size_t(length + t) * head_dim;
                std::copy(key, key + head_dim, cache(keys_, head) + place);
                std::copy(value, value + head_dim, cache(values_, head) + place);
            }

        const int sharing = config.heads / config.kv_heads;
        const float scale = 1 / std::sqrt(float(head_dim));
        #pragma omp parallel for collapse(2) schedule(static)
        for (int head = 0; head < config.heads; ++head)
            for (int t = 0; t < n; ++t) {
                float* query = &q[size_t(t) * dim + head * head_dim];
                float* out = &mixed[size_t(t) * dim + head * head_dim];
                const float* keys = cache(keys_, head / sharing);
                const float* values = cache(values_, head / sharing);
                apply_rope(query, length + t);

                // Only earlier tokens are visited, so no mask is needed.
                const int visible = length + t + 1;
                std::vector<float> share(visible);
                float largest = -INFINITY, total = 0;
                for (int s = 0; s < visible; ++s) {
                    share[s] = scale * dot(query, keys + size_t(s) * head_dim, head_dim);
                    largest = std::max(largest, share[s]);
                }
                for (float& s : share) total += s = std::exp(s - largest);
                for (int s = 0; s < visible; ++s) {
                    const float weight = share[s] / total;
                    const float* value = values + size_t(s) * head_dim;
                    for (int i = 0; i < head_dim; ++i) out[i] += weight * value[i];
                }
            }
        multiply(y.data(), mixed.data(), layer.o, n, dim, dim);
    }

    void feed_forward(std::vector<float>& y, const std::vector<float>& x, const Layer& layer, int n) {
        const int dim = config.dim, hidden = config.hidden_dim;
        std::vector<float> gate(size_t(n) * hidden), up(gate.size());
        multiply(gate.data(), x.data(), layer.gate, n, hidden, dim);
        multiply(up.data(), x.data(), layer.up, n, hidden, dim);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < gate.size(); ++i)
            up[i] *= gate[i] / (1 + std::exp(-gate[i]));        // SiLU
        multiply(y.data(), up.data(), layer.down, n, dim, hidden);
    }

    const ModelFile& file_;
    MatMul kind_;
    std::vector<W> weights_;
    std::vector<float> keys_, values_, cos_, sin_;
};

int main(int argc, char** argv) {
    const Options options(argc, argv, {{"--matmul", "tiled"}, {"--weights", "bf16"}});
    const std::string name = options["--matmul"], weights = options["--weights"];
    MatMul kind;
    if (name == "plain") kind = MatMul::plain;
    else if (name == "simd") kind = MatMul::simd;
    else if (name == "tiled") kind = MatMul::tiled;
    else fail("--matmul has to be plain, simd or tiled");

    const ModelFile file = load_model(options.model);
    std::unique_ptr<Engine> engine;
    if (weights == "bf16") engine = std::make_unique<CpuEngine<uint16_t>>(file, kind, options.max_tokens());
    else if (weights == "f32") engine = std::make_unique<CpuEngine<float>>(file, kind, options.max_tokens());
    else fail("--weights has to be bf16 or f32");
    run(*engine, options);
}
