// Loads the file written by tools/export_model.py: a 64-byte header, then every
// weight table one after the other as bfloat16.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

struct Config {
    int32_t magic;
    int32_t dim;            // length of the vector that describes one token
    int32_t layers;
    int32_t heads;          // attention heads (queries)
    int32_t kv_heads;       // key/value heads, each shared by heads / kv_heads queries
    int32_t hidden_dim;     // width inside the feed-forward part
    int32_t vocab;
    int32_t tied;           // 1: the embedding table also produces the scores
    int32_t eos[4];         // tokens that end an answer, -1 if unused
    float norm_eps;
    float rope_theta;
    int32_t unused[2];

    int head_dim() const { return dim / heads; }
    bool ends_answer(int token) const {
        for (int id : eos)
            if (id == token) return true;
        return false;
    }
};
static_assert(sizeof(Config) == 64, "the header has to match tools/export_model.py");

// Positions of the tables in the file, counted in numbers.
struct Layer {
    size_t attention_norm, q, k, v, o;
    size_t feed_forward_norm, gate, up, down;
};

struct ModelFile {
    Config config;
    std::vector<uint16_t> numbers;
    size_t embedding, final_norm, output;
    std::vector<Layer> layers;
};

[[noreturn]] inline void fail(const std::string& message) {
    std::fprintf(stderr, "error: %s\n", message.c_str());
    std::exit(1);
}

inline ModelFile load_model(const std::string& path) {
    FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) fail("cannot open " + path);
    ModelFile model;
    Config& c = model.config;
    if (std::fread(&c, sizeof c, 1, file) != 1 || c.magic != 0x314D4C4C)    // "LLM1"
        fail(path + " was not made by tools/export_model.py");

    size_t size = 0;
    auto table = [&](size_t rows, size_t columns) {
        const size_t start = size;
        size += rows * columns;
        return start;
    };
    const size_t dim = c.dim, hidden = c.hidden_dim, kv_dim = c.kv_heads * c.head_dim();
    model.embedding = table(c.vocab, dim);
    for (int i = 0; i < c.layers; ++i) {
        Layer l;
        l.attention_norm = table(1, dim);
        l.q = table(dim, dim);
        l.k = table(kv_dim, dim);
        l.v = table(kv_dim, dim);
        l.o = table(dim, dim);
        l.feed_forward_norm = table(1, dim);
        l.gate = table(hidden, dim);
        l.up = table(hidden, dim);
        l.down = table(dim, hidden);
        model.layers.push_back(l);
    }
    model.final_norm = table(1, dim);
    model.output = c.tied ? model.embedding : table(c.vocab, dim);

    model.numbers.resize(size);
    const size_t read = std::fread(model.numbers.data(), sizeof(uint16_t), size, file);
    const bool at_end = std::fgetc(file) == EOF;
    std::fclose(file);
    if (read != size || !at_end) fail(path + " has the wrong size");
    return model;
}
