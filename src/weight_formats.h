// How the fast engine packs weights into 32-bit words: one float, two bfloat16
// or four INT8 numbers per word.
//
// A table is stored by columns, one group of columns after the other. Neighbouring
// GPU threads work on neighbouring rows, so they read neighbouring words.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "simd.h"

__host__ __device__ inline float bits_to_float(uint32_t bits) {
    float x;
    memcpy(&x, &bits, sizeof x);
    return x;
}

struct Float32 {
    static constexpr int PER_WORD = 1;
    __host__ __device__ static float get(uint32_t word, int) { return bits_to_float(word); }
    static uint32_t pack(float x, float) {
        uint32_t bits;
        std::memcpy(&bits, &x, sizeof bits);
        return bits;
    }
};

struct BFloat16 {
    static constexpr int PER_WORD = 2;
    __host__ __device__ static float get(uint32_t word, int k) {
        return bits_to_float(k == 0 ? word << 16 : word & 0xFFFF0000u);
    }
    static uint32_t pack(float x, float) { return Float32::pack(x, 1) >> 16; }
};

// Whole numbers from -127 to 127. Each row has its own scale: weight = number * scale.
struct Int8 {
    static constexpr int PER_WORD = 4;
    __host__ __device__ static float get(uint32_t word, int k) {
        return float(int8_t(word >> (8 * k)));
    }
    static uint32_t pack(float x, float scale) { return uint8_t(int8_t(std::nearbyint(x / scale))); }
};

// All tables of a model in one format.
template <class Format>
struct PackedWeights {
    std::vector<uint32_t> words;
    std::vector<float> scales;          // one per row, 1 for the formats that need none

    // Packs several tables with the same number of columns as if they were one tall
    // table. `starts` are their positions in `numbers`, `rows` their heights.
    void add(const std::vector<uint16_t>& numbers, const std::vector<size_t>& starts,
             const std::vector<int>& rows, int columns) {
        int all_rows = 0;
        for (int r : rows) all_rows += r;
        const size_t first = words.size();
        words.resize(first + size_t(all_rows) * (columns / Format::PER_WORD));
        int row = 0;
        for (size_t table = 0; table < starts.size(); ++table)
            for (int r = 0; r < rows[table]; ++r, ++row) {
                const uint16_t* source = &numbers[starts[table] + size_t(r) * columns];
                float largest = 0;
                for (int i = 0; i < columns; ++i)
                    largest = std::max(largest, std::fabs(to_float(source[i])));
                const bool scaled = Format::PER_WORD == 4 && largest > 0;
                const float scale = scaled ? largest / 127 : 1;
                scales.push_back(scale);
                for (int i = 0; i < columns; ++i)
                    words[first + size_t(i / Format::PER_WORD) * all_rows + row] |=
                        Format::pack(to_float(source[i]), scale)
                        << (32 / Format::PER_WORD * (i % Format::PER_WORD));
            }
    }
};
