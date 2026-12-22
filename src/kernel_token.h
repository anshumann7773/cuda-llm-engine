// One kernel that computes a whole token.
//
// Starting a kernel costs a few microseconds, and a token needs hundreds of small
// steps. Here the GPU gets a single launch. One block per processor of the GPU stays
// until the token is finished, and global_barrier() makes all blocks wait for each
// other between the steps.
#pragma once
#include "kernels_fast.h"

constexpr int TOKEN_THREADS = 1024;     // per block: everything one processor can hold
constexpr int TOKEN_GROUPS = TOKEN_THREADS / GROUP;
constexpr int MAX_WIDTH = 8192;         // longest input vector that fits in shared memory

#ifndef WAIT_A_MOMENT                   // the stand-in for CUDA lets other blocks run here
#define WAIT_A_MOMENT()
#endif

struct TokenWork {
    const uint32_t* words;              // all tables, in the order of FastEngine::pack
    const float *scales, *norms, *cos, *sin;
    float *keys, *values;               // the KV cache
    float *x, *qkv, *mixed, *gate_up, *scores;      // results of the steps
    float* attention;
    float* best_scores;                 // one per block
    int* best_tokens;                   // one per block, the winner ends up in the first
    int* arrived;                       // counts blocks at the barrier
    int layers, dim, hidden, vocab;
    float eps;
    bool tied;
    AttentionShape shape;
};

// Waits until all blocks have come here, and makes their results visible to everyone.
// `goal` is how many arrivals there have been in total when the last block comes.
__device__ inline void global_barrier(int* arrived, int& goal) {
    goal += gridDim.x;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();                // first show our results, then report our arrival
        atomicAdd(arrived, 1);
        while (*(volatile int*)arrived < goal) WAIT_A_MOMENT();
        __threadfence();                // from here on, read the results of the others
    }
    __syncthreads();
}

// The sum of one number from every thread of the block, for all threads.
__device__ inline float block_sum(float mine, float* parts) {
    parts[threadIdx.x] = mine;
    __syncthreads();
    // Halve the number of parts until one is left.
    for (int half = TOKEN_THREADS / 2; half > 0; half /= 2) {
        if (int(threadIdx.x) < half) parts[threadIdx.x] += parts[threadIdx.x + half];
        __syncthreads();
    }
    const float total = parts[0];
    __syncthreads();
    return total;
}

// Every block normalizes x for itself. That is less work than waiting for another block.
__device__ inline void load_normalized(float* input, const float* x, const float* weight, int dim,
                                       float eps, float* parts) {
    float squares = 0;
    for (int i = threadIdx.x; i < dim; i += TOKEN_THREADS) squares += x[i] * x[i];
    const float scale = 1 / sqrtf(block_sum(squares, parts) / dim + eps);
    for (int i = threadIdx.x; i < dim; i += TOKEN_THREADS) input[i] = x[i] * scale * weight[i];
    __syncthreads();
}

struct Best {
    float score;
    int row;
};

// Like matmul_few, but the blocks share the rows by themselves and the input is in
// shared memory. Returns the best result among the rows of this thread.
template <class Format>
__device__ inline Best multiply_rows(float* y, const float* input, const uint32_t* words,
                                     const float* scales, int rows, int columns, bool add,
                                     float* parts) {
    const int me = threadIdx.x, group = me / GROUP;
    Best best{-INFINITY, 0};
    for (int first = blockIdx.x * GROUP; first < rows; first += gridDim.x * GROUP) {
        const int row = first + me % GROUP;
        float total = 0;
        if (row < rows)
            for (int j = group; j < columns / Format::PER_WORD; j += TOKEN_GROUPS) {
                const uint32_t word = words[size_t(j) * rows + row];
                for (int k = 0; k < Format::PER_WORD; ++k)
                    total += input[j * Format::PER_WORD + k] * Format::get(word, k);
            }
        parts[me] = total;
        __syncthreads();
        // Halve the number of groups until one is left.
        for (int half = TOKEN_GROUPS / 2; half > 0; half /= 2) {
            if (group < half) parts[me] += parts[me + half * GROUP];
            __syncthreads();
        }
        if (group == 0 && row < rows) {
            total = parts[me] * scales[row];
            if (add) total += y[row];
            y[row] = total;
            if (total > best.score) best = {total, row};
        }
        __syncthreads();
    }
    return best;
}

// Attention of one head for one new token. The block rotates the query and key itself.
__device__ inline void attend(const TokenWork& w, float* keys, float* values, float* parts) {
    const AttentionShape s = w.shape;
    const int me = threadIdx.x, head = blockIdx.x, half = s.head_dim / 2, position = s.first;
    for (int h = head; h < s.heads; h += gridDim.x) {
        const size_t kv_head = h / (s.heads / s.kv_heads);
        const float* query = w.qkv + size_t(h) * s.head_dim;
        const float* key = w.qkv + (s.heads + kv_head) * s.head_dim;
        const float* value = key + size_t(s.kv_heads) * s.head_dim;
        float* my_keys = keys + kv_head * s.head_dim * s.max_tokens;
        float* my_values = values + kv_head * s.max_tokens * s.head_dim;
        float* row = w.attention + size_t(h) * s.max_tokens;

        // Heads that share a key all store the same numbers, so it does not matter who is last.
        if (me < half) {
            const float c = w.cos[position * half + me], d = w.sin[position * half + me];
            const float a = key[me], b = key[me + half];
            my_keys[size_t(me) * s.max_tokens + position] = a * c - b * d;
            my_keys[size_t(me + half) * s.max_tokens + position] = b * c + a * d;
            const float qa = query[me], qb = query[me + half];
            parts[me] = qa * c - qb * d;
            parts[me + half] = qb * c + qa * d;
            my_values[size_t(position) * s.head_dim + me] = value[me];
            my_values[size_t(position) * s.head_dim + me + half] = value[me + half];
        }
        __syncthreads();

        const int visible = position + 1;
        const float scale = 1 / sqrtf(float(s.head_dim));
        float largest = -INFINITY;
        for (int p = me; p < visible; p += TOKEN_THREADS) {
            float total = 0;
            for (int i = 0; i < s.head_dim; ++i)
                total += parts[i] * my_keys[size_t(i) * s.max_tokens + p];
            row[p] = total * scale;
            largest = fmaxf(largest, row[p]);
        }
        __syncthreads();
        parts[me] = largest;
        __syncthreads();
        for (int k = TOKEN_THREADS / 2; k > 0; k /= 2) {
            if (me < k) parts[me] = fmaxf(parts[me], parts[me + k]);
            __syncthreads();
        }
        largest = parts[0];
        __syncthreads();

        float sum = 0;
        for (int p = me; p < visible; p += TOKEN_THREADS) sum += row[p] = expf(row[p] - largest);
        sum = block_sum(sum, parts);

        const int teams = TOKEN_THREADS / s.head_dim, team = me / s.head_dim, i = me % s.head_dim;
        float mixed = 0;
        if (team < teams)
            for (int p = team; p < visible; p += teams)
                mixed += row[p] * my_values[size_t(p) * s.head_dim + i];
        parts[me] = mixed;
        __syncthreads();
        if (team == 0) {
            for (int k = 1; k < teams; ++k) mixed += parts[k * s.head_dim + i];
            w.mixed[size_t(h) * s.head_dim + i] = mixed / sum;
        }
        __syncthreads();
    }
}

// __launch_bounds__ tells the compiler to use so few registers that a block fits.
template <class Format>
__global__ __launch_bounds__(TOKEN_THREADS) void compute_token(TokenWork w, int token, int goal) {
    __shared__ float input[MAX_WIDTH];
    __shared__ float parts[TOKEN_THREADS];
    const int me = threadIdx.x, dim = w.dim, hidden = w.hidden;
    const int kv_dim = w.shape.kv_heads * w.shape.head_dim;
    const size_t cache = size_t(kv_dim) * w.shape.max_tokens;
    const uint32_t* words = w.words;
    const float* scales = w.scales;
    // Uses the next table and moves on to the one after it.
    auto multiply = [&](float* y, int rows, int columns, bool add) {
        const Best best = multiply_rows<Format>(y, input, words, scales, rows, columns, add, parts);
        words += size_t(rows) * (columns / Format::PER_WORD);
        scales += rows;
        return best;
    };

    if (blockIdx.x == 0)                // the embedding of the token
        for (int i = me; i < dim; i += TOKEN_THREADS)
            w.x[i] = Format::get(words[size_t(i / Format::PER_WORD) * w.vocab + token],
                                 i % Format::PER_WORD) * scales[token];
    global_barrier(w.arrived, goal);
    words += size_t(w.vocab) * (dim / Format::PER_WORD);
    scales += w.vocab;

    for (int layer = 0; layer < w.layers; ++layer) {
        load_normalized(input, w.x, w.norms + size_t(2 * layer) * dim, dim, w.eps, parts);
        multiply(w.qkv, dim + 2 * kv_dim, dim, false);
        global_barrier(w.arrived, goal);
        attend(w, w.keys + layer * cache, w.values + layer * cache, parts);
        global_barrier(w.arrived, goal);
        for (int i = me; i < dim; i += TOKEN_THREADS) input[i] = w.mixed[i];
        __syncthreads();
        multiply(w.x, dim, dim, true);
        global_barrier(w.arrived, goal);

        load_normalized(input, w.x, w.norms + size_t(2 * layer + 1) * dim, dim, w.eps, parts);
        multiply(w.gate_up, 2 * hidden, dim, false);
        global_barrier(w.arrived, goal);
        for (int i = me; i < hidden; i += TOKEN_THREADS) {
            const float gate = w.gate_up[i];
            input[i] = gate / (1 + expf(-gate)) * w.gate_up[hidden + i];
        }
        __syncthreads();
        multiply(w.x, dim, hidden, true);
        global_barrier(w.arrived, goal);
    }

    // Scores for the next token. Every block finds the best among its rows, then
    // the first block compares the blocks.
    load_normalized(input, w.x, w.norms + size_t(2 * w.layers) * dim, dim, w.eps, parts);
    if (w.tied) {
        words = w.words;
        scales = w.scales;
    }
    __shared__ Best bests[GROUP];
    const Best mine = multiply(w.scores, w.vocab, dim, false);
    if (me < GROUP) bests[me] = mine;
    __syncthreads();
    if (me == 0) {
        Best best = bests[0];
        for (int k = 1; k < GROUP; ++k)
            if (bests[k].score > best.score || (bests[k].score == best.score && bests[k].row < best.row))
                best = bests[k];
        w.best_scores[blockIdx.x] = best.score;
        w.best_tokens[blockIdx.x] = best.row;
    }
    global_barrier(w.arrived, goal);
    if (blockIdx.x == 0 && me == 0)
        for (int b = 1; b < int(gridDim.x); ++b)
            if (w.best_scores[b] > w.best_scores[0]
                || (w.best_scores[b] == w.best_scores[0] && w.best_tokens[b] < w.best_tokens[0])) {
                w.best_scores[0] = w.best_scores[b];
                w.best_tokens[0] = w.best_tokens[b];
            }
}
