// The faster kernels. Compared with kernels.h they
//   - put enough threads on every multiplication to keep the memory busy,
//   - use each loaded weight for 64 tokens while reading a prompt,
//   - join steps, so that a layer needs 9 launches and not 19,
//   - read packed weights (weight_formats.h).
#pragma once
#include "kernels.h"
#include "weight_formats.h"

constexpr int GROUP = 32;               // threads that move in step (a "warp")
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

// One token: y[r] = sum over i of x[i] * w[r][i], or y[r] += ... if `add` is set.
//
// A block computes 32 rows. Its 8 groups of threads split the columns between them
// and add their parts together at the end. With one thread per row, as in
// kernels.h, most of the time goes into waiting for memory.
template <class Format>
__global__ void matmul_one(float* y, const float* x, const uint32_t* words, const float* scales,
                           int rows, int columns, bool add) {
    __shared__ float parts[THREADS];
    constexpr int GROUPS = THREADS / GROUP;
    const int me = threadIdx.x, group = me / GROUP, row = blockIdx.x * GROUP + me % GROUP;
    float total = 0;
    if (row < rows)
        for (int j = group; j < columns / Format::PER_WORD; j += GROUPS) {
            const uint32_t word = words[size_t(j) * rows + row];
            for (int k = 0; k < Format::PER_WORD; ++k)
                total += x[j * Format::PER_WORD + k] * Format::get(word, k);
        }
    parts[me] = total;
    __syncthreads();
    if (group > 0 || row >= rows) return;
    for (int g = 1; g < GROUPS; ++g) total += parts[g * GROUP + me];
    total *= scales[row];
    y[row] = add ? y[row] + total : total;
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

// What the attention kernels need to know about the model and the text.
struct AttentionShape {
    int heads, kv_heads, head_dim;
    int n;                              // new tokens
    int first;                          // tokens that are already in the cache
    int max_tokens;
};

// Rotates the new queries and keys by their position, and puts the keys and values
// into the cache. qkv holds, for every token, all queries, then keys, then values.
// keys: [head][number][position], values: [head][position][number]
__global__ void rotate_and_store(float* qkv, float* keys, float* values, const float* cos,
                                 const float* sin, AttentionShape s) {
    const int half = s.head_dim / 2, vectors = s.heads + 2 * s.kv_heads;
    const int index = thread_index();
    if (index >= s.n * vectors * half) return;
    const int i = index % half, vector = index / half % vectors, t = index / half / vectors;
    const int position = s.first + t;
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

// The whole attention of one head and one token in one block.
// scores: [token][head][position], only used inside this kernel
__global__ void attention_joined(float* y, const float* qkv, const float* keys, const float* values,
                                 float* scores, AttentionShape s) {
    __shared__ float parts[THREADS];
    __shared__ float result;
    const int me = threadIdx.x, head = blockIdx.x, t = blockIdx.y;
    const int visible = s.first + t + 1, vectors = s.heads + 2 * s.kv_heads;
    const size_t kv_head = head / (s.heads / s.kv_heads);
    const float* query = qkv + (size_t(t) * vectors + head) * s.head_dim;
    float* row = scores + (size_t(t) * s.heads + head) * s.max_tokens;
    keys += kv_head * s.head_dim * s.max_tokens;
    values += kv_head * s.max_tokens * s.head_dim;

    // Scores of the visible positions, and the largest of them.
    const float scale = 1 / sqrtf(float(s.head_dim));
    float largest = -INFINITY;
    for (int p = me; p < visible; p += THREADS) {
        float total = 0;
        for (int i = 0; i < s.head_dim; ++i) total += query[i] * keys[size_t(i) * s.max_tokens + p];
        row[p] = total * scale;
        largest = fmaxf(largest, row[p]);
    }
    parts[me] = largest;
    __syncthreads();
    if (me == 0) {
        result = parts[0];
        for (int k = 1; k < THREADS; ++k) result = fmaxf(result, parts[k]);
    }
    __syncthreads();

    // Softmax: the exponentials and their sum.
    float sum = 0;
    for (int p = me; p < visible; p += THREADS) sum += row[p] = expf(row[p] - result);
    parts[me] = sum;
    __syncthreads();
    if (me == 0) {
        result = 0;
        for (int k = 0; k < THREADS; ++k) result += parts[k];
    }
    __syncthreads();

    // Mix the values. Several teams of head_dim threads split the positions.
    const int teams = THREADS / s.head_dim, team = me / s.head_dim, i = me % s.head_dim;
    float mixed = 0;
    if (team < teams)
        for (int p = team; p < visible; p += teams) mixed += row[p] * values[size_t(p) * s.head_dim + i];
    parts[me] = mixed;
    __syncthreads();
    if (team > 0) return;
    for (int k = 1; k < teams; ++k) mixed += parts[k * s.head_dim + i];
    y[(size_t(t) * s.heads + head) * s.head_dim + i] = mixed / result;
}

// hidden = SiLU(gate) * up. gate_up holds, for every token, all gates and then all ups.
__global__ void join_gate(float* hidden, const float* gate_up, int n, int width) {
    const int index = thread_index();
    if (index >= n * width) return;
    const float* row = gate_up + size_t(index / width) * 2 * width;
    const float gate = row[index % width];
    hidden[index] = gate / (1 + expf(-gate)) * row[width + index % width];
}
