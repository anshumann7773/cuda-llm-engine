// The faster kernels. Compared with kernels.h they
//   - put enough threads on every multiplication to keep the memory busy,
//   - use each loaded weight for 64 tokens while reading a prompt,
//   - join steps, so that a layer needs 9 launches and not 19,
//   - read packed weights (weight_formats.h).
#pragma once
#include "kernels.h"
#include "weight_formats.h"

constexpr int GROUP = 32;               // threads that move in step (a "warp")
constexpr int FEW = 8;                  // most tokens per block in matmul_few
constexpr int TILE = 64;                // tokens and rows per block in matmul_tiled
constexpr int STEP = 32;                // columns that it works on at a time
constexpr int TILE_THREADS = 256;

// x[t] = row number tokens[t] of the embedding table
template <class Format>
__global__ void embed_packed(float* x, const uint32_t* words, const float* scales, const int* tokens,
                             int n, int vocab, int dim) {
    const int index = thread_index();
    if (index >= n * dim) return;
    const int token = tokens[index / dim], i = index % dim;
    const uint32_t word = words[size_t(i / Format::PER_WORD) * vocab + token];
    x[index] = Format::get(word, i % Format::PER_WORD) * scales[token];
}

// A few tokens: y[t][r] = sum over i of x[t][i] * w[r][i], or += if `add` is set.
//
// A block computes 32 * EACH rows for TOKENS tokens. Its 8 groups of threads split the
// columns between them and add their parts together at the end. With one thread per
// row, as in kernels.h, most of the time goes into waiting for memory.
//
// Every thread loads 4 columns of x at once and uses them for EACH rows. Loading each
// number alone took longer than the multiplications. The unrolled loop starts several
// loads before it needs the first one, unless that would take too many registers.
template <class Format, int TOKENS, int EACH>
__global__ void matmul_few(float* y, const float* x, const uint32_t* words, const float* scales,
                           int n, int rows, int columns, bool add) {
    constexpr int GROUPS = THREADS / GROUP, UNROLL = TOKENS * EACH > 10 ? 1 : 4;
    constexpr int WORDS = 4 / Format::PER_WORD;             // words with the weights of 4 columns
    __shared__ float parts[EACH][TOKENS][THREADS];
    const int me = threadIdx.x, group = me / GROUP;
    const int first_row = blockIdx.x * GROUP * EACH + me % GROUP, first = blockIdx.y * TOKENS;
    x += size_t(first) * columns;           // there is room for full blocks, also after the last token
    float totals[EACH][TOKENS] = {};
#pragma unroll UNROLL
    for (int i = group * 4; i < columns; i += GROUPS * 4) {
        float4 input[TOKENS];
        for (int t = 0; t < TOKENS; ++t)
            input[t] = *reinterpret_cast<const float4*>(x + size_t(t) * columns + i);
        for (int e = 0; e < EACH; ++e) {
            const int row = first_row + e * GROUP;
            if (row >= rows) continue;
            float w[4];
            for (int j = 0; j < WORDS; ++j) {
                const uint32_t word = words[size_t(i / 4 * WORDS + j) * rows + row];
                for (int k = 0; k < Format::PER_WORD; ++k) w[j * Format::PER_WORD + k] = Format::get(word, k);
            }
            for (int t = 0; t < TOKENS; ++t)
                totals[e][t] += input[t].x * w[0] + input[t].y * w[1] + input[t].z * w[2] + input[t].w * w[3];
        }
    }
    for (int e = 0; e < EACH; ++e)
        for (int t = 0; t < TOKENS; ++t) parts[e][t][me] = totals[e][t];
    __syncthreads();
    if (group > 0) return;
    for (int e = 0; e < EACH; ++e) {
        const int row = first_row + e * GROUP;
        for (int t = 0; t < TOKENS && first + t < n && row < rows; ++t) {
            float total = 0;
            for (int g = 0; g < GROUPS; ++g) total += parts[e][t][g * GROUP + me];
            total *= scales[row];
            float* out = y + size_t(first + t) * rows + row;
            *out = add ? *out + total : total;
        }
    }
}

// Many tokens: y[t][r] = sum over i of x[t][i] * w[r][i], or += if `add` is set.
//
// A block computes 64 tokens x 64 rows. It copies 32 columns of x and w into shared
// memory, multiplies them, and goes on with the next 32 columns. Every thread is
// responsible for 4 tokens x 4 rows, so each number that it loads from shared memory
// is used 4 times. This is the same idea as the tiles in matmul.h.
template <class Format>
__global__ void matmul_tiled(float* y, const float* x, const uint32_t* words, const float* scales,
                             int n, int rows, int columns, bool add) {
    constexpr int EACH = 4, SIDE = TILE / EACH;             // SIDE x SIDE threads
    constexpr int WORDS = STEP / Format::PER_WORD;
    __shared__ float inputs[TILE * STEP];                   // [token][column]
    __shared__ uint32_t weights[WORDS * TILE];              // [word][row]
    const int me = threadIdx.x;
    const int first_row = blockIdx.x * TILE, first_token = blockIdx.y * TILE;
    const int my_rows = me % SIDE * EACH, my_tokens = me / SIDE * EACH;
    float totals[EACH][EACH] = {};

    for (int first = 0; first < columns; first += STEP) {
        for (int k = me; k < TILE * STEP; k += TILE_THREADS) {
            const int token = first_token + k / STEP, column = first + k % STEP;
            inputs[k] = token < n && column < columns ? x[size_t(token) * columns + column] : 0;
        }
        for (int k = me; k < WORDS * TILE; k += TILE_THREADS) {
            const int j = first / Format::PER_WORD + k / TILE, row = first_row + k % TILE;
            const bool inside = row < rows && j < columns / Format::PER_WORD;
            weights[k] = inside ? words[size_t(j) * rows + row] : 0;
        }
        __syncthreads();
        for (int j = 0; j < WORDS; ++j) {
            uint32_t word[EACH];
            for (int r = 0; r < EACH; ++r) word[r] = weights[j * TILE + my_rows + r];
            for (int k = 0; k < Format::PER_WORD; ++k) {
                float weight[EACH];
                for (int r = 0; r < EACH; ++r) weight[r] = Format::get(word[r], k);
                for (int t = 0; t < EACH; ++t) {
                    const float input = inputs[(my_tokens + t) * STEP + j * Format::PER_WORD + k];
                    for (int r = 0; r < EACH; ++r) totals[t][r] += input * weight[r];
                }
            }
        }
        __syncthreads();
    }
    for (int t = 0; t < EACH; ++t)
        for (int r = 0; r < EACH; ++r) {
            const int token = first_token + my_tokens + t, row = first_row + my_rows + r;
            if (token >= n || row >= rows) continue;
            float* out = y + size_t(token) * rows + row;
            const float total = totals[t][r] * scales[row];
            *out = add ? *out + total : total;
        }
}

// Where a token belongs: the text, and the position in it.
struct Place {
    int text, position;
};

// What the attention kernels need to know about the model and the new tokens.
struct AttentionShape {
    int heads, kv_heads, head_dim;
    int n;                              // new tokens
    int first;                          // tokens that are already in the cache
    int max_tokens;                     // room for each text in the cache
    const Place* places = nullptr;      // of each new token, if there are several texts

    __device__ Place place(int t) const { return places ? places[t] : Place{0, first + t}; }
    // Numbers in the cache of one layer that belong to one text.
    __device__ size_t cache_size() const { return size_t(kv_heads) * head_dim * max_tokens; }
};

// Rotates the new queries and keys by their position, and puts the keys and values
// into the cache. qkv holds, for every token, all queries, then keys, then values.
// keys: [text][head][number][position], values: [text][head][position][number]
__global__ void rotate_and_store(float* qkv, float* keys, float* values, const float* cos,
                                 const float* sin, AttentionShape s) {
    const int half = s.head_dim / 2, vectors = s.heads + 2 * s.kv_heads;
    const int index = thread_index();
    if (index >= s.n * vectors * half) return;
    const int i = index % half, vector = index / half % vectors, t = index / half / vectors;
    const Place place = s.place(t);
    const int position = place.position;
    keys += place.text * s.cache_size();
    values += place.text * s.cache_size();
    float* pair = qkv + (size_t(t) * vectors + vector) * s.head_dim + i;
    const float a = pair[0], b = pair[half];
    if (vector >= s.heads + s.kv_heads) {
        const size_t head = vector - s.heads - s.kv_heads;
        float* value = values + (head * s.max_tokens + position) * s.head_dim + i;
        value[0] = a;
        value[half] = b;
        return;
    }
    const float c = cos[position * half + i], d = sin[position * half + i];
    const float new_a = a * c - b * d, new_b = b * c + a * d;
    if (vector < s.heads) {
        pair[0] = new_a;
        pair[half] = new_b;
    } else {
        const size_t head = vector - s.heads;
        keys[(head * s.head_dim + i) * s.max_tokens + position] = new_a;
        keys[(head * s.head_dim + i + half) * s.max_tokens + position] = new_b;
    }
}

// The whole attention of QUERIES heads and one token in one block. These heads have to
// share their keys and values, which then only need to be loaded once.
// scores: [token][head][position], only used inside this kernel
template <int QUERIES>
__global__ void attention_joined(float* y, const float* qkv, const float* keys, const float* values,
                                 float* scores, AttentionShape s) {
    __shared__ float parts[QUERIES][THREADS];
    __shared__ float result[QUERIES];
    const int me = threadIdx.x, head = blockIdx.x * QUERIES, t = blockIdx.y;
    const Place place = s.place(t);
    const int visible = place.position + 1, vectors = s.heads + 2 * s.kv_heads;
    const size_t kv_head = head / (s.heads / s.kv_heads);
    const float* query = qkv + (size_t(t) * vectors + head) * s.head_dim;       // [head][number]
    float* rows = scores + (size_t(t) * s.heads + head) * s.max_tokens;         // [head][position]
    keys += place.text * s.cache_size() + kv_head * s.head_dim * s.max_tokens;
    values += place.text * s.cache_size() + kv_head * s.max_tokens * s.head_dim;

    // Scores of the visible positions, and the largest of them.
    const float scale = 1 / sqrtf(float(s.head_dim));
    float largest[QUERIES];
    for (int q = 0; q < QUERIES; ++q) largest[q] = -INFINITY;
    for (int p = me; p < visible; p += THREADS) {
        float totals[QUERIES] = {};
        for (int i = 0; i < s.head_dim; ++i) {
            const float key = keys[size_t(i) * s.max_tokens + p];
            for (int q = 0; q < QUERIES; ++q) totals[q] += query[q * s.head_dim + i] * key;
        }
        for (int q = 0; q < QUERIES; ++q) {
            rows[q * s.max_tokens + p] = totals[q] * scale;
            largest[q] = fmaxf(largest[q], totals[q] * scale);
        }
    }
    for (int q = 0; q < QUERIES; ++q) parts[q][me] = largest[q];
    __syncthreads();
    if (me < QUERIES) {
        float most = parts[me][0];
        for (int k = 1; k < THREADS; ++k) most = fmaxf(most, parts[me][k]);
        result[me] = most;
    }
    __syncthreads();

    // Softmax: the exponentials and their sum.
    float sums[QUERIES] = {};
    for (int p = me; p < visible; p += THREADS)
        for (int q = 0; q < QUERIES; ++q) {
            float& score = rows[q * s.max_tokens + p];
            sums[q] += score = expf(score - result[q]);
        }
    for (int q = 0; q < QUERIES; ++q) parts[q][me] = sums[q];
    __syncthreads();
    if (me < QUERIES) {
        float sum = 0;
        for (int k = 0; k < THREADS; ++k) sum += parts[me][k];
        result[me] = sum;
    }
    __syncthreads();

    // Mix the values. Several teams of head_dim threads split the positions.
    const int teams = THREADS / s.head_dim, team = me / s.head_dim, i = me % s.head_dim;
    float mixed[QUERIES] = {};
    if (team < teams)
        for (int p = team; p < visible; p += teams) {
            const float value = values[size_t(p) * s.head_dim + i];
            for (int q = 0; q < QUERIES; ++q) mixed[q] += rows[q * s.max_tokens + p] * value;
        }
    for (int q = 0; q < QUERIES; ++q) parts[q][me] = mixed[q];
    __syncthreads();
    if (team > 0) return;
    for (int q = 0; q < QUERIES; ++q) {
        for (int k = 1; k < teams; ++k) mixed[q] += parts[q][k * s.head_dim + i];
        y[(size_t(t) * s.heads + head + q) * s.head_dim + i] = mixed[q] / result[q];
    }
}

// hidden = SiLU(gate) * up. gate_up holds, for every token, all gates and then all ups.
__global__ void join_gate(float* hidden, const float* gate_up, int n, int width) {
    const int index = thread_index();
    if (index >= n * width) return;
    const float* row = gate_up + size_t(index / width) * 2 * width;
    const float gate = row[index % width];
    hidden[index] = gate / (1 + expf(-gate)) * row[width + index % width];
}

// best[t] = the number of the highest score in row t. One block per row.
__global__ void find_best(int* best, const float* scores, int width) {
    __shared__ float highest[THREADS];
    __shared__ int places[THREADS];
    const int me = threadIdx.x;
    const float* row = scores + size_t(blockIdx.x) * width;
    float high = -INFINITY;
    int place = 0;
    for (int i = me; i < width; i += THREADS)
        if (row[i] > high) {
            high = row[i];
            place = i;
        }
    highest[me] = high;
    places[me] = place;
    __syncthreads();
    if (me > 0) return;
    for (int k = 1; k < THREADS; ++k)
        if (highest[k] > high || (highest[k] == high && places[k] < place)) {
            high = highest[k];
            place = places[k];
        }
    best[blockIdx.x] = place;
}
