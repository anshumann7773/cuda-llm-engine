// Matrix multiply, where the engine spends nearly all of its time.
//
//     y[t][r] = sum over i of x[t][i] * w[r][i]
//
// x has one row per token, w is a weight table. W is float or uint16_t (bfloat16).
#pragma once
#include <algorithm>

#include "simd.h"

enum class MatMul { plain, simd, tiled };

// Version 1: the formula as written. Floating-point sums depend on their order,
// so the compiler may not use SIMD for this loop.
template <class W>
void matmul_plain(float* y, const float* x, const W* w, int tokens, int rows, int columns) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r)
        for (int t = 0; t < tokens; ++t) {
            float total = 0;
            for (int i = 0; i < columns; ++i)
                total += x[size_t(t) * columns + i] * to_float(w[size_t(r) * columns + i]);
            y[size_t(t) * rows + r] = total;
        }
}

// Multiplies T tokens with R rows at the same time. Every sum stays in its own
// register, and each piece of x and w is loaded once and used several times.
template <int T, int R, class W>
void tile(float* y, const float* x, const W* w, int rows, int columns) {
    Vec sums[T][R] = {};
    int i = 0;
    for (; i + LANES <= columns; i += LANES) {
        Vec weights[R];
        #pragma GCC unroll 8
        for (int r = 0; r < R; ++r) weights[r] = load(w + size_t(r) * columns + i);
        #pragma GCC unroll 8
        for (int t = 0; t < T; ++t) {
            const Vec input = load(x + size_t(t) * columns + i);
            #pragma GCC unroll 8
            for (int r = 0; r < R; ++r) sums[t][r] += input * weights[r];
        }
    }
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < R; ++r) {
            float total = sum(sums[t][r]);
            for (int j = i; j < columns; ++j)       // what is left after the last full vector
                total += x[size_t(t) * columns + j] * to_float(w[size_t(r) * columns + j]);
            y[size_t(t) * rows + r] = total;
        }
}

// Version 2: SIMD, one token and one row at a time.
template <class W>
void matmul_simd(float* y, const float* x, const W* w, int tokens, int rows, int columns) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r)
        for (int t = 0; t < tokens; ++t)
            tile<1, 1>(y + size_t(t) * rows + r, x + size_t(t) * columns,
                       w + size_t(r) * columns, rows, columns);
}

// One token and one row. A CPU can start a new addition long before the last one
// is ready, so four separate sums keep it busy. The row is read from start to
// end, which is the order that memory delivers fastest.
template <class W>
float dot(const float* x, const W* w, int columns) {
    Vec sums[4] = {};
    int i = 0;
    for (; i + 4 * LANES <= columns; i += 4 * LANES)
        #pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) sums[k] += load(x + i + k * LANES) * load(w + i + k * LANES);
    float total = sum(sums[0] + sums[1] + sums[2] + sums[3]);
    for (; i < columns; ++i) total += x[i] * to_float(w[i]);
    return total;
}

// Version 3: tiles of 4 tokens and 4 rows. Tokens that do not fill a tile, such
// as the single new token while writing, use dot().
template <class W>
void matmul_tiled(float* y, const float* x, const W* w, int tokens, int rows, int columns) {
    const int tiled_tokens = tokens / 4 * 4;
    #pragma omp parallel for schedule(static)
    for (int block = 0; block < (rows + 3) / 4; ++block) {
        const int first = block * 4, last = std::min(first + 4, rows);
        for (int t = 0; t < tiled_tokens; t += 4) {
            float* out = y + size_t(t) * rows;
            const float* in = x + size_t(t) * columns;
            if (last - first == 4)
                tile<4, 4>(out + first, in, w + size_t(first) * columns, rows, columns);
            else
                for (int r = first; r < last; ++r)
                    tile<4, 1>(out + r, in, w + size_t(r) * columns, rows, columns);
        }
        for (int r = first; r < last; ++r)
            for (int t = tiled_tokens; t < tokens; ++t)
                y[size_t(t) * rows + r] = dot(x + size_t(t) * columns, w + size_t(r) * columns, columns);
    }
}

template <class W>
void matmul(MatMul kind, float* y, const float* x, const W* w, int tokens, int rows, int columns) {
    switch (kind) {
        case MatMul::plain: return matmul_plain(y, x, w, tokens, rows, columns);
        case MatMul::simd:  return matmul_simd(y, x, w, tokens, rows, columns);
        case MatMul::tiled: return matmul_tiled(y, x, w, tokens, rows, columns);
    }
}
