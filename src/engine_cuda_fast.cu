// The language model on the GPU, optimised. Same results as engine_cuda.cu.
#include <memory>

#include "cli.h"
#include "cuda_common.h"
#include "kernel_token.h"

template <class Format>
class FastEngine : public Engine {
public:
    FastEngine(const ModelFile& file, int max_tokens, int max_new, bool one_launch, bool profile)
        : Engine(file.config, max_tokens), packed_(pack(file)), norms_(gather_norms(file)),
          words_(packed_.words), scales_(packed_.scales),
          keys_(cache_size() * config.layers), values_(cache_size() * config.layers),
          cos_(angles(config, max_tokens, false)), sin_(angles(config, max_tokens, true)),
          tokens_(max_new), x_(numbers(max_new, config.dim)), normed_(numbers(max_new, config.dim)),
          qkv_(numbers(max_new, qkv_width())), mixed_(numbers(max_new, config.dim)),
          attention_(numbers(max_new, config.heads) * max_tokens),
          gate_up_(numbers(max_new, 2 * config.hidden_dim)),
          hidden_(numbers(max_new, config.hidden_dim)), scores_(config.vocab),
          processors_(count_processors()), one_launch_(one_launch), best_scores_(processors_),
          best_tokens_(processors_), arrived_(std::vector<int>{0}), profiler(profile) {
        packed_ = {};                       // the copy on the GPU is enough
        if (std::max(config.dim, config.hidden_dim) > MAX_WIDTH) one_launch_ = false;
    }

    int next(int token) override {
        if (!one_launch_) return Engine::next(token);
        profiler.start();
        launch_token(token);
        const int best = best_tokens_.download(1)[0];
        profiler.mark("whole token");
        CHECK(cudaGetLastError());
        return best;
    }

    std::vector<float> forward(const std::vector<int>& tokens, bool all_scores) override {
        if (tokens.size() == 1 && one_launch_) {
            launch_token(tokens[0]);
            CHECK(cudaGetLastError());
            return scores_.download(config.vocab);
        }
        const int n = int(tokens.size()), dim = config.dim, hidden = config.hidden_dim;
        const int kv_dim = config.kv_heads * config.head_dim();
        AttentionShape shape{config.heads, config.kv_heads, config.head_dim(), n, length, max_tokens};
        profiler.start();
        tokens_.upload(tokens);
        embed_packed<Format><<<blocks_for(numbers(n, dim), THREADS), THREADS>>>(
            x_.data(), words_.data(), scales_.data(), tokens_.data(), n, config.vocab, dim);
        profiler.mark("other");

        next_ = {size_t(config.vocab) * (dim / Format::PER_WORD), size_t(config.vocab)};
        for (int i = 0; i < config.layers; ++i) {
            normalize(2 * i, n);
            multiply(qkv_.data(), normed_.data(), n, dim + 2 * kv_dim, dim, false);
            const size_t cache = i * cache_size();
            rotate_and_store<<<blocks_for(numbers(n, dim + 2 * kv_dim) / 2, THREADS), THREADS>>>(
                qkv_.data(), keys_.data() + cache, values_.data() + cache, cos_.data(), sin_.data(), shape);
            attention_joined<<<dim3(config.heads, n), THREADS>>>(
                mixed_.data(), qkv_.data(), keys_.data() + cache, values_.data() + cache,
                attention_.data(), shape);
            profiler.mark("attention");
            multiply(x_.data(), mixed_.data(), n, dim, dim, true);

            normalize(2 * i + 1, n);
            multiply(gate_up_.data(), normed_.data(), n, 2 * hidden, dim, false);
            join_gate<<<blocks_for(numbers(n, hidden), THREADS), THREADS>>>(
                hidden_.data(), gate_up_.data(), n, hidden);
            profiler.mark("gate");
            multiply(x_.data(), hidden_.data(), n, dim, hidden, true);
        }
        length += n;
        normalize(2 * config.layers, n);

        // Usually only the last token's scores are needed. The tests ask for all of them.
        std::vector<float> result;
        const Place output = config.tied ? Place{0, 0} : next_;
        for (int t = all_scores ? 0 : n - 1; t < n; ++t) {
            next_ = output;
            multiply(scores_.data(), normed_.data() + size_t(t) * dim, 1, config.vocab, dim, false);
            const std::vector<float> row = scores_.download(config.vocab);
            result.insert(result.end(), row.begin(), row.end());
        }
        profiler.mark("copy scores to the CPU");
        CHECK(cudaGetLastError());          // catches a kernel that could not start
        return result;
    }

private:
    struct Place { size_t words, scales; };

    static size_t numbers(int tokens, int width) { return size_t(tokens) * width; }
    int qkv_width() const { return config.dim + 2 * config.kv_heads * config.head_dim(); }
    size_t cache_size() const { return size_t(max_tokens) * config.kv_heads * config.head_dim(); }

    // Packs the tables in the order in which forward() uses them. Tables with the same
    // input become one: q, k and v, and also gate and up.
    static PackedWeights<Format> pack(const ModelFile& file) {
        const Config& c = file.config;
        if (c.dim % 4 || c.hidden_dim % 4) fail("the fast engine needs widths that 4 divides");
        if (c.head_dim() > THREADS) fail("the attention heads are too wide for the fast engine");
        const int kv_dim = c.kv_heads * c.head_dim();
        PackedWeights<Format> packed;
        packed.add(file.numbers, {file.embedding}, {c.vocab}, c.dim);
        for (const Layer& l : file.layers) {
            packed.add(file.numbers, {l.q, l.k, l.v}, {c.dim, kv_dim, kv_dim}, c.dim);
            packed.add(file.numbers, {l.o}, {c.dim}, c.dim);
            packed.add(file.numbers, {l.gate, l.up}, {c.hidden_dim, c.hidden_dim}, c.dim);
            packed.add(file.numbers, {l.down}, {c.dim}, c.hidden_dim);
        }
        if (!c.tied) packed.add(file.numbers, {file.output}, {c.vocab}, c.dim);
        return packed;
    }

    static int count_processors() {
        int device, count;
        CHECK(cudaGetDevice(&device));
        CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device));
        return count;
    }

    // Computes everything for one token with a single launch, one block per processor.
    void launch_token(int token) {
        const TokenWork work{
            words_.data(), scales_.data(), norms_.data(), cos_.data(), sin_.data(), keys_.data(),
            values_.data(), x_.data(), qkv_.data(), mixed_.data(), gate_up_.data(), scores_.data(),
            attention_.data(), best_scores_.data(), best_tokens_.data(), arrived_.data(),
            config.layers, config.dim, config.hidden_dim, config.vocab, config.norm_eps,
            bool(config.tied),
            {config.heads, config.kv_heads, config.head_dim(), 1, length, max_tokens}};
        arrived_.upload({0});
        compute_token<Format><<<processors_, TOKEN_THREADS>>>(work, token, 0);
        ++length;
    }

    // The norm weights stay float: they are tiny.
    static std::vector<float> gather_norms(const ModelFile& file) {
        std::vector<float> result;
        auto add = [&](size_t start) {
            for (int i = 0; i < file.config.dim; ++i) result.push_back(to_float(file.numbers[start + i]));
        };
        for (const Layer& l : file.layers) {
            add(l.attention_norm);
            add(l.feed_forward_norm);
        }
        add(file.final_norm);
        return result;
    }

    // Multiplies with the next table and moves on to the one after it.
    void multiply(float* y, const float* x, int n, int rows, int columns, bool add) {
        const uint32_t* words = words_.data() + next_.words;
        const float* scales = scales_.data() + next_.scales;
        if (n == 1)
            matmul_one<Format><<<blocks_for(rows, GROUP), THREADS>>>(y, x, words, scales, rows, columns, add);
        else
            matmul_tiled<Format><<<dim3(blocks_for(rows, TILE), blocks_for(n, TILE)), TILE_THREADS>>>(
                y, x, words, scales, n, rows, columns, add);
        next_.words += size_t(rows) * (columns / Format::PER_WORD);
        next_.scales += rows;
        profiler.mark("matrix multiply");
    }

    void normalize(int number, int n) {
        rms_norm<<<n, VECTOR_THREADS>>>(normed_.data(), x_.data(), norms_.data() + size_t(number) * config.dim,
                                        config.dim, config.norm_eps);
        profiler.mark("norm");
    }

    PackedWeights<Format> packed_;
    GpuArray<float> norms_;
    GpuArray<uint32_t> words_;
    GpuArray<float> scales_, keys_, values_, cos_, sin_;
    GpuArray<int> tokens_;
    GpuArray<float> x_, normed_, qkv_, mixed_, attention_, gate_up_, hidden_, scores_;
    Place next_{0, 0};                      // the table that multiply() uses next

    const int processors_;
    bool one_launch_;
    GpuArray<float> best_scores_;
    GpuArray<int> best_tokens_, arrived_;

public:
    Profiler profiler;
};

template <class Format>
void start(const ModelFile& file, const Options& options) {
    FastEngine<Format> engine(file, options.max_tokens(), int(options.prompt.size()),
                              options["--launches"] == "one", options.number("--profile"));
    run(engine, options);
    engine.profiler.print();
}

int main(int argc, char** argv) {
    const Options options(argc, argv, {{"--weights", "int8"}, {"--launches", "one"}, {"--profile", "0"}});
    const std::string weights = options["--weights"], launches = options["--launches"];
    if (launches != "one" && launches != "many") fail("--launches has to be one or many");
    const ModelFile file = load_model(options.model);
    if (weights == "f32") start<Float32>(file, options);
    else if (weights == "bf16") start<BFloat16>(file, options);
    else if (weights == "int8") start<Int8>(file, options);
    else fail("--weights has to be f32, bf16 or int8");
}
