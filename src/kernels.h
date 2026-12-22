// The GPU kernels, one for each step of the model.
//
// Most kernels give every thread one number to compute. The thread finds out
// which one from its index, and threads beyond the end have nothing to do.
// rms_norm and softmax are different: they need a sum over a whole vector, so a
// block of threads works on one vector together.
#pragma once
#include <cuda_runtime.h>

constexpr int THREADS = 256;            // per block, for one number per thread
constexpr int VECTOR_THREADS = 64;      // per block, for one vector per block

__device__ inline int thread_index() { return blockIdx.x * blockDim.x + threadIdx.x; }

// Where a table keeps the weight of row r and column i.
//   by rows:     neighbours in a row lie side by side, as in the model file
//   by columns:  neighbours in a column lie side by side
__host__ __device__ inline size_t place(int r, int i, int rows, int columns, bool by_columns) {
    return by_columns ? size_t(i) * rows + r : size_t(r) * columns + i;
}

// x[t] = row number tokens[t] of the embedding table
__global__ void embed(float* x, const float* table, const int* tokens, int n, int vocab, int dim,
                      bool by_columns) {
    const int index = thread_index();
    if (index >= n * dim) return;
    const int t = index / dim, i = index % dim;
    x[index] = table[place(tokens[t], i, vocab, dim, by_columns)];
}

// y[t][r] = sum over i of x[t][i] * w[r][i]
__global__ void matmul(float* y, const float* x, const float* w, int n, int rows, int columns,
                       bool by_columns) {
    const int index = thread_index();
    if (index >= n * rows) return;
    const int t = index / rows, r = index % rows;
    float total = 0;
    for (int i = 0; i < columns; ++i)
        total += x[t * columns + i] * w[place(r, i, rows, columns, by_columns)];
    y[index] = total;
}

// x += y
__global__ void add(float* x, const float* y, int count) {
    const int index = thread_index();
    if (index < count) x[index] += y[index];
}

// up *= SiLU(gate)
__global__ void apply_gate(float* up, const float* gate, int count) {
    const int index = thread_index();
    if (index < count) up[index] *= gate[index] / (1 + expf(-gate[index]));
}

// One block per token. Every thread adds up its share of the squares, then
// thread 0 combines the shares.
__global__ void rms_norm(float* y, const float* x, const float* weight, int dim, float eps) {
    __shared__ float shares[VECTOR_THREADS];
    __shared__ float scale;
    const int me = threadIdx.x;
    const size_t start = size_t(blockIdx.x) * dim;

    float squares = 0;
    for (int i = me; i < dim; i += VECTOR_THREADS) squares += x[start + i] * x[start + i];
    shares[me] = squares;
    __syncthreads();                    // wait until all shares are there
    if (me == 0) {
        float total = 0;
        for (int k = 0; k < VECTOR_THREADS; ++k) total += shares[k];
        scale = 1 / sqrtf(total / dim + eps);
    }
    __syncthreads();                    // wait for the scale
    for (int i = me; i < dim; i += VECTOR_THREADS) y[start + i] = x[start + i] * scale * weight[i];
}

// Rotates pairs of numbers by the angle of their position. One thread per pair.
// x: [token][head][number], and the first token is at position `first`
__global__ void apply_rope(float* x, const float* cos, const float* sin, int n, int heads,
                           int head_dim, int first) {
    const int index = thread_index(), half = head_dim / 2;
    if (index >= n * heads * half) return;
    const int i = index % half, vector = index / half, t = vector / heads;
    float* a = x + vector * head_dim + i;
    float* b = a + half;
    const float c = cos[(first + t) * half + i], s = sin[(first + t) * half + i];
    const float old_a = *a;
    *a = old_a * c - *b * s;
    *b = *b * c + old_a * s;
}

// Copies new keys or values behind the ones that are already in the cache.
// x: [token][head][number]     cache: [head][position][number]
__global__ void append_to_cache(float* cache, const float* x, int n, int heads, int head_dim,
                                int first, int max_tokens) {
    const int index = thread_index();
    if (index >= n * heads * head_dim) return;
    const int i = index % head_dim, vector = index / head_dim;
    const int head = vector % heads, t = vector / heads;
    cache[(size_t(head) * max_tokens + first + t) * head_dim + i] = x[index];
}

// How well does the query of token t fit the key at position s? One thread per answer.
// scores: [head][token][position]
__global__ void attention_scores(float* scores, const float* queries, const float* keys, int n,
                                 int heads, int sharing, int head_dim, int first, int max_tokens) {
    const int index = thread_index(), positions = first + n;
    if (index >= heads * n * positions) return;
    const int s = index % positions, t = index / positions % n, head = index / positions / n;
    if (s > first + t) {                // a later token: not allowed to look at it
        scores[index] = -INFINITY;
        return;
    }
    const float* query = queries + (size_t(t) * heads + head) * head_dim;
    const float* key = keys + (size_t(head / sharing) * max_tokens + s) * head_dim;
    float total = 0;
    for (int i = 0; i < head_dim; ++i) total += query[i] * key[i];
    scores[index] = total / sqrtf(float(head_dim));
}

// One block per row of scores, built like rms_norm: first the largest, then the sum.
__global__ void softmax(float* scores, int positions) {
    __shared__ float shares[VECTOR_THREADS];
    __shared__ float result;
    const int me = threadIdx.x;
    float* row = scores + size_t(blockIdx.x) * positions;

    float largest = -INFINITY;
    for (int s = me; s < positions; s += VECTOR_THREADS) largest = fmaxf(largest, row[s]);
    shares[me] = largest;
    __syncthreads();
    if (me == 0) {
        result = shares[0];
        for (int k = 1; k < VECTOR_THREADS; ++k) result = fmaxf(result, shares[k]);
    }
    __syncthreads();

    float total = 0;
    for (int s = me; s < positions; s += VECTOR_THREADS) total += row[s] = expf(row[s] - result);
    shares[me] = total;
    __syncthreads();                    // everyone is done with the largest score
    if (me == 0) {
        result = 0;
        for (int k = 0; k < VECTOR_THREADS; ++k) result += shares[k];
    }
    __syncthreads();
    for (int s = me; s < positions; s += VECTOR_THREADS) row[s] /= result;
}

// Mixes the values of all visible positions. One thread per number.
// y: [token][head][number]
__global__ void attention_mix(float* y, const float* shares, const float* values, int n, int heads,
                              int sharing, int head_dim, int first, int max_tokens) {
    const int index = thread_index(), positions = first + n;
    if (index >= n * heads * head_dim) return;
    const int i = index % head_dim, head = index / head_dim % heads, t = index / head_dim / heads;
    const float* share = shares + (size_t(head) * n + t) * positions;
    const float* value = values + size_t(head / sharing) * max_tokens * head_dim + i;
    float total = 0;
    for (int s = 0; s <= first + t; ++s) total += share[s] * value[size_t(s) * head_dim];
    y[index] = total;
}
