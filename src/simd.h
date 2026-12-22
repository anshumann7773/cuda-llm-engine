// A vector of floats as wide as the CPU's registers: 16 numbers with AVX-512,
// 8 with AVX2, 4 on Apple and other ARM chips. GCC and Clang turn + and * on
// these types into single instructions.
#pragma once
#include <cstdint>
#include <cstring>

#if defined(__AVX512F__)
constexpr int LANES = 16;
#elif defined(__AVX2__)
constexpr int LANES = 8;
#else
constexpr int LANES = 4;
#endif

typedef float Vec __attribute__((vector_size(LANES * 4)));
typedef uint32_t VecBits __attribute__((vector_size(LANES * 4)));
typedef uint16_t VecHalf __attribute__((vector_size(LANES * 2)));

// A bfloat16 is the upper half of a float.
inline float to_float(float x) { return x; }
inline float to_float(uint16_t half) {
    const uint32_t bits = uint32_t(half) << 16;
    float x;
    std::memcpy(&x, &bits, sizeof x);
    return x;
}

inline Vec load(const float* p) {
    Vec v;
    std::memcpy(&v, p, sizeof v);
    return v;
}
inline Vec load(const uint16_t* p) {
    VecHalf half;
    std::memcpy(&half, p, sizeof half);
    return (Vec)(__builtin_convertvector(half, VecBits) << 16);
}

inline float sum(Vec v) {
    float total = 0;
    for (int i = 0; i < LANES; ++i) total += v[i];
    return total;
}
