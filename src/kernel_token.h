// One kernel that computes a whole token.
//
// Starting a kernel costs a few microseconds, and a token needs hundreds of small
// steps. Here the GPU gets a single launch. One block per processor of the GPU stays
// until the token is finished, and global_barrier() makes all blocks wait for each
// other between the steps.
#pragma once
#include "kernels_fast.h"

constexpr int TOKEN_THREADS = 1024;     // per block: everything one processor can hold
constexpr int MAX_WIDTH = 8192;         // longest vector that fits in shared memory
constexpr int MAX_HEAD = 256;           // widest attention head
constexpr int WARP = 32;                // threads that move together
constexpr int AHEAD = 4;                // weight words that a thread requests at once
constexpr int MAX_SPLIT = 4;            // at most this many blocks share an attention head

#ifndef WAIT_A_MOMENT                   // the stand-in for CUDA lets other blocks run here
#define WAIT_A_MOMENT()
#endif

struct TokenWork {
    const uint32_t* words;              // all tables, in the order of FastEngine::pack
    const float *scales, *norms, *cos, *sin;
    float *keys, *values;               // the KV cache
    float *x, *qkv, *mixed, *gate_up, *scores;      // results of the steps, see attend for mixed
    float* best_scores;                 // one per block
    int* best_tokens;                   // one per block, the winner ends up in the first
    int* arrived;                       // counts blocks at the barrier
    int layers, dim, hidden, vocab;
    float eps;
    bool tied;
    AttentionShape shape;
    struct { int qkv, out, gate_up, down, scores; } pieces;     // see rows_per_piece
};

// Waiting for all blocks takes two steps, so that a block can do something useful in
// between. arrive() makes the results of this block visible and reports it.
// `goal` is how many arrivals there have been in total when the last block comes.
__device__ inline void arrive(int* arrived, int& goal) {
    goal += gridDim.x;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();                // first show our results, then report our arrival
        atomicAdd(arrived, 1);
    }
}

__device__ inline void wait_for_all(int* arrived, int goal) {
    if (threadIdx.x == 0) {
        while (*(volatile int*)arrived < goal) WAIT_A_MOMENT();
        __threadfence();                // from here on, read the results of the others
    }
    __syncthreads();
}

struct Add {
    __device__ float operator()(float a, float b) const { return a + b; }
};

struct Largest {
    __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

struct Best {
    float score;
    int row;
};

struct Better {                         // the first row wins if two are equal
    __device__ Best operator()(Best a, Best b) const {
        return b.score > a.score || (b.score == a.score && b.row < a.row) ? b : a;
    }
};

__device__ inline float from_lane(float mine, int distance) {
    return __shfl_xor_sync(0xFFFFFFFFu, mine, distance);
}
__device__ inline Best from_lane(Best mine, int distance) {
    return {from_lane(mine.score, distance), __shfl_xor_sync(0xFFFFFFFFu, mine.row, distance)};
}

// Joins one part from each of the 32 threads of a warp, for all of them. The threads of
// a warp can hand each other numbers directly, without shared memory and __syncthreads().
template <class Part, class Join>
__device__ inline Part join_warp(Part mine, Join join) {
    for (int distance = WARP / 2; distance > 0; distance /= 2) mine = join(mine, from_lane(mine, distance));
    return mine;
}

// The same for all threads of the block: first in each warp, then one part per warp.
// All threads have to call it. `parts` can be used again after the next __syncthreads().
template <class Part, class Join>
__device__ inline Part join_block(Part mine, Join join, Part* parts) {
    static_assert(TOKEN_THREADS == WARP * WARP, "there has to be one thread for each warp");
    const int me = threadIdx.x;
    mine = join_warp(mine, join);
    if (me % WARP == 0) parts[me / WARP] = mine;
    __syncthreads();
    return join_warp(parts[me % WARP], join);
}

// Every block normalizes x for itself. That is less work than waiting for another block.
__device__ inline void load_normalized(float* input, const float* x, const float* weight, int dim,
                                       float eps, float* parts) {
    const int me = threadIdx.x;
    float squares = 0;
    for (int i = me; i < dim; i += TOKEN_THREADS) {
        const float value = x[i], factor = weight[i];       // request both, then use them
        input[i] = value * factor;
        squares += value * value;
    }
    const float scale = 1 / sqrtf(join_block(squares, Add(), parts) / dim + eps);
    for (int i = me; i < dim; i += TOKEN_THREADS) input[i] *= scale;
    __syncthreads();
}

// How the threads of a block share a piece of a table: thread t works on row t % rows,
// and the threads with the same row share its columns.
struct Team {
    int row, group, groups;
    __device__ explicit Team(int rows)
        : row(threadIdx.x % rows), group(threadIdx.x / rows), groups(TOKEN_THREADS / rows) {}
    __device__ bool works() const { return group < groups; }    // some threads can be left over
};

// Adds up the parts of each row. The first group ends up with the sums. These threads are
// in different warps, so this needs shared memory: each round joins up to 8 groups.
__device__ inline float join_groups(const Team& team, int rows, float mine, float* parts) {
    constexpr int FAN_IN = 8;
    const int me = threadIdx.x;
    parts[me] = mine;
    __syncthreads();
    for (int count = team.groups; count > 1;) {
        const int left = (count + FAN_IN - 1) / FAN_IN;
        if (team.group < left) {
            float others[FAN_IN];
            for (int k = 1; k < FAN_IN; ++k) {              // request all, then use them
                const int group = team.group + k * left;
                others[k] = group < count ? parts[group * rows + team.row] : 0;
            }
            for (int k = 1; k < FAN_IN; ++k) mine += others[k];
            parts[me] = mine;
        }
        __syncthreads();
        count = left;
    }
    return mine;
}

// A table on the GPU: word j of a row is at words[j * stride + row].
struct Columns {
    const uint32_t* words;
    size_t stride;
    int count;                          // words per row
};

// Requests the next words of this thread's row, starting with word j.
__device__ inline void request(uint32_t* ahead, const Columns& table, int row, int j, int groups) {
    for (int a = 0; a < AHEAD; ++a, j += groups)
        if (j < table.count) ahead[a] = table.words[size_t(j) * table.stride + row];
}

// This thread's part of one row of a matrix multiply. If `ready`, the first words have
// been requested before.
template <class Format>
__device__ inline float multiply_part(const float* input, const Columns& table, int row,
                                      const Team& team, uint32_t* ahead, bool ready) {
    float total = 0;
    for (int j = team.group; j < table.count; j += AHEAD * team.groups) {
        if (!ready) request(ahead, table, row, j, team.groups);
        ready = false;
        for (int a = 0; a < AHEAD; ++a) {
            const int c = j + a * team.groups;
            if (c < table.count)
                for (int k = 0; k < Format::PER_WORD; ++k)
                    total += input[c * Format::PER_WORD + k] * Format::get(ahead[a], k);
        }
    }
    return total;
}

// Requests the first words that this thread needs in multiply_rows.
__device__ inline void request_first(uint32_t* ahead, const Columns& table, int rows, int piece) {
    const Team team(piece);
    const int row = blockIdx.x * piece + team.row;
    if (row < rows && team.works()) request(ahead, table, row, team.group, team.groups);
}

// Like matmul_few, but the blocks share the rows by themselves and the input is in
// shared memory. Each block takes `piece` rows at a time (see rows_per_piece). The first
// words must have been requested. Returns the best result among the rows of this thread.
template <class Format>
__device__ inline Best multiply_rows(float* y, const float* input, const Columns& table,
                                     const float* scales, int rows, int piece, bool add,
                                     uint32_t* ahead, float* parts) {
    const Team team(piece);
    const int step = gridDim.x * piece;
    Best best{-INFINITY, 0};
    for (int start = blockIdx.x * piece, first = start; first < rows; first += step) {
        const int row = first + team.row;
        const bool finishes = team.group == 0 && row < rows;
        float scale = 0, old = 0, total = 0;
        if (finishes) {
            scale = scales[row];
            if (add) old = y[row];
        }
        if (row < rows && team.works())
            total = multiply_part<Format>(input, table, row, team, ahead, first == start);
        total = join_groups(team, piece, total, parts);
        if (finishes) {
            total = old + total * scale;
            y[row] = total;
            if (total > best.score) best = {total, row};
        }
        if (first + step < rows) __syncthreads();       // before `parts` is used again
    }
    return best;
}

// How many blocks share the tokens of each attention head.
__device__ inline int blocks_per_head(int heads) {
    return max(1, min(MAX_SPLIT, int(gridDim.x) / heads));
}

// Attention for one new token. Each head is split between several blocks, and each block
// looks at some of the tokens. It cannot know the largest score of the others, so it
// uses its own. It stores that and the sum of its weights behind its result, and
// gather_attention corrects for the difference.
__device__ inline void attend(const TokenWork& w, float* keys, float* values, float* query,
                              float* weights, uint32_t* ahead, float* parts) {
    const AttentionShape s = w.shape;
    const int me = threadIdx.x, half = s.head_dim / 2, position = s.first, visible = position + 1;
    const int split = blocks_per_head(s.heads);
    const int size = ((visible + split - 1) / split + 7) / 8 * 8;       // tokens per block
    for (int slot = blockIdx.x; slot < s.heads * split; slot += gridDim.x) {
        const int h = slot % s.heads, begin = slot / s.heads * size;
        const int count = max(0, min(size, visible - begin));
        const size_t kv_head = h / (s.heads / s.kv_heads);
        const float* new_query = w.qkv + size_t(h) * s.head_dim;
        const float* key = w.qkv + (s.heads + kv_head) * s.head_dim;
        const float* value = key + size_t(s.kv_heads) * s.head_dim;
        float* my_keys = keys + kv_head * s.head_dim * s.max_tokens;
        float* my_values = values + kv_head * s.max_tokens * s.head_dim;

        // The block that looks at the new token stores its key and value. Heads that share
        // a key all store the same numbers, so it does not matter who is last.
        const bool stores = begin <= position && position < begin + size;
        if (me < half) {
            const float c = w.cos[position * half + me], d = w.sin[position * half + me];
            const float qa = new_query[me], qb = new_query[me + half];
            const float a = key[me], b = key[me + half], va = value[me], vb = value[me + half];
            query[me] = qa * c - qb * d;
            query[me + half] = qb * c + qa * d;
            if (stores) {
                my_keys[size_t(me) * s.max_tokens + position] = a * c - b * d;
                my_keys[size_t(me + half) * s.max_tokens + position] = b * c + a * d;
                my_values[size_t(position) * s.head_dim + me] = va;
                my_values[size_t(position) * s.head_dim + me + half] = vb;
            }
        }
        __syncthreads();

        // The scores are a matrix multiply: the keys are a table with a row for each token.
        const int piece = min(size, TOKEN_THREADS);
        const Team team(piece);
        const Columns key_table{(const uint32_t*)my_keys + begin, size_t(s.max_tokens), s.head_dim};
        const float scale = 1 / sqrtf(float(s.head_dim));
        float largest = -INFINITY;
        for (int first = 0; first < count; first += piece) {
            const int p = first + team.row;
            float total = 0;
            if (p < count && team.works())
                total = multiply_part<Float32>(query, key_table, p, team, ahead, false);
            total = join_groups(team, piece, total, parts);
            if (team.group == 0 && p < count) {
                weights[p] = total * scale;
                largest = fmaxf(largest, weights[p]);
            }
            __syncthreads();
        }
        largest = join_block(largest, Largest(), parts);
        float sum = 0;
        for (int p = me; p < count; p += TOKEN_THREADS) sum += weights[p] = expf(weights[p] - largest);
        __syncthreads();
        sum = join_block(sum, Add(), parts);
        __syncthreads();

        // So is the weighted sum of the values: they are a table with a column for each token.
        const Team mixers(s.head_dim);
        const Columns value_table{(const uint32_t*)my_values + size_t(begin) * s.head_dim,
                                  size_t(s.head_dim), count};
        float mixed = 0;
        if (mixers.works())
            mixed = multiply_part<Float32>(weights, value_table, mixers.row, mixers, ahead, false);
        mixed = join_groups(mixers, s.head_dim, mixed, parts);
        float* result = w.mixed + size_t(slot) * (s.head_dim + 2);
        if (mixers.group == 0) result[mixers.row] = mixed;
        if (me == 0) {
            result[s.head_dim] = largest;
            result[s.head_dim + 1] = sum;
        }
        __syncthreads();
    }
}

// Joins the results of the blocks that shared a head. exp(a - b) = exp(a - c) * exp(c - b),
// so one factor per block turns its own largest score into that of the whole head.
__device__ inline void gather_attention(float* input, const TokenWork& w) {
    const AttentionShape s = w.shape;
    const int split = blocks_per_head(s.heads);
    for (int i = threadIdx.x; i < w.dim; i += TOKEN_THREADS) {
        const int h = i / s.head_dim, k = i % s.head_dim;
        float mixed[MAX_SPLIT], largest[MAX_SPLIT], sum[MAX_SPLIT];
        for (int b = 0; b < MAX_SPLIT; ++b) {               // request everything, then use it
            const float* result = w.mixed + size_t((b < split ? b : 0) * s.heads + h) * (s.head_dim + 2);
            mixed[b] = result[k];
            largest[b] = result[s.head_dim];
            sum[b] = result[s.head_dim + 1];
        }
        float top = largest[0], total = 0, weight = 0;
        for (int b = 1; b < MAX_SPLIT; ++b) top = fmaxf(top, largest[b]);
        for (int b = 0; b < MAX_SPLIT; ++b) {
            const float factor = b < split ? expf(largest[b] - top) : 0;
            total += factor * mixed[b];
            weight += factor * sum[b];
        }
        input[i] = total / weight;
    }
    __syncthreads();
}

// How many rows a block should take at a time. More rows need fewer rounds and leave
// fewer blocks idle, but with too many, only few threads share the columns of a row.
// The graphics memory delivers 8 numbers at once, so a multiple of 8 wastes nothing.
inline int rows_per_piece(int rows, int words, int blocks) {
    constexpr int JOINING = 2;          // adding up the parts takes as long as this many reads
    int best = 8, least = 0;
    for (int piece = 8; piece <= TOKEN_THREADS; piece += 8) {
        const int rounds = (rows + piece * blocks - 1) / (piece * blocks);
        const int groups = TOKEN_THREADS / piece;
        const int time = rounds * ((words + groups - 1) / groups + JOINING);
        if (piece == 8 || time < least) {
            best = piece;
            least = time;
        }
    }
    return best;
}

// __launch_bounds__ tells the compiler to use so few registers that a block fits.
template <class Format>
__global__ __launch_bounds__(TOKEN_THREADS) void compute_token(TokenWork w, int token, int goal) {
    __shared__ float input[MAX_WIDTH];
    __shared__ float parts[TOKEN_THREADS], query[MAX_HEAD];
    const int me = threadIdx.x, dim = w.dim, hidden = w.hidden;
    const int kv_dim = w.shape.kv_heads * w.shape.head_dim;
    const size_t cache = size_t(kv_dim) * w.shape.max_tokens;
    uint32_t ahead[AHEAD];
    Columns table{w.words, size_t(w.vocab), dim / Format::PER_WORD};
    const float* scales = w.scales;
    int rows = w.vocab;                 // of the current table
    // While the block waits for the others, it requests weights from the next table.
    // They do not depend on the results of the others.
    auto next_table = [&](int next_rows, int columns, int piece) {
        arrive(w.arrived, goal);
        table.words += table.stride * table.count;
        scales += rows;
        rows = next_rows;
        table.stride = rows;
        table.count = columns / Format::PER_WORD;
        request_first(ahead, table, rows, piece);
        wait_for_all(w.arrived, goal);
    };
    auto multiply = [&](float* y, int piece, bool add) {
        return multiply_rows<Format>(y, input, table, scales, rows, piece, add, ahead, parts);
    };

    if (blockIdx.x == 0)                // the embedding of the token
        for (int i = me; i < dim; i += TOKEN_THREADS)
            w.x[i] = Format::get(table.words[size_t(i / Format::PER_WORD) * w.vocab + token],
                                 i % Format::PER_WORD) * scales[token];
    next_table(dim + 2 * kv_dim, dim, w.pieces.qkv);

    for (int layer = 0; layer < w.layers; ++layer) {
        load_normalized(input, w.x, w.norms + size_t(2 * layer) * dim, dim, w.eps, parts);
        multiply(w.qkv, w.pieces.qkv, false);
        arrive(w.arrived, goal);
        wait_for_all(w.arrived, goal);
        attend(w, w.keys + layer * cache, w.values + layer * cache, query, input, ahead, parts);
        next_table(dim, dim, w.pieces.out);
        gather_attention(input, w);
        multiply(w.x, w.pieces.out, true);
        next_table(2 * hidden, dim, w.pieces.gate_up);

        load_normalized(input, w.x, w.norms + size_t(2 * layer + 1) * dim, dim, w.eps, parts);
        multiply(w.gate_up, w.pieces.gate_up, false);
        next_table(dim, hidden, w.pieces.down);
        for (int i = me; i < hidden; i += TOKEN_THREADS) {
            const float gate = w.gate_up[i], up = w.gate_up[hidden + i];
            input[i] = gate / (1 + expf(-gate)) * up;
        }
        __syncthreads();
        multiply(w.x, w.pieces.down, true);
        if (layer + 1 < w.layers) next_table(dim + 2 * kv_dim, dim, w.pieces.qkv);
    }

    // Scores for the next token. Every block finds the best among its rows, then
    // the first block compares the blocks.
    if (w.tied) {                       // the embedding again, the first table
        table.words = w.words - table.stride * table.count;
        scales = w.scales - rows;
    }
    next_table(w.vocab, dim, w.pieces.scores);
    load_normalized(input, w.x, w.norms + size_t(2 * w.layers) * dim, dim, w.eps, parts);
    __shared__ Best bests[WARP];
    const Best best = join_block(multiply(w.scores, w.pieces.scores, false), Better(), bests);
    if (me == 0) {
        w.best_scores[blockIdx.x] = best.score;
        w.best_tokens[blockIdx.x] = best.row;
    }
    arrive(w.arrived, goal);
    wait_for_all(w.arrived, goal);
    if (blockIdx.x == 0 && me == 0)
        for (int b = 1; b < int(gridDim.x); ++b)
            if (w.best_scores[b] > w.best_scores[0]
                || (w.best_scores[b] == w.best_scores[0] && w.best_tokens[b] < w.best_tokens[0])) {
                w.best_scores[0] = w.best_scores[b];
                w.best_tokens[0] = w.best_tokens[b];
            }
}
