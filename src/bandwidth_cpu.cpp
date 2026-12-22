// Measures how fast this CPU can read memory. No engine can go through its
// weights faster than that.
#include <chrono>
#include <cstdio>
#include <vector>

#include "simd.h"

int main() {
    const long vectors = (1L << 30) / sizeof(Vec);      // 1 GiB, far more than the caches hold
    std::vector<float> data(size_t(vectors) * LANES, 1.0f);
    double best = 0;
    float total = 0;
    for (int run = 0; run < 5; ++run) {
        const auto start = std::chrono::steady_clock::now();
        #pragma omp parallel for reduction(+ : total) schedule(static)
        for (long block = 0; block < vectors / 8; ++block) {
            Vec sums = {};
            for (int i = 0; i < 8; ++i) sums += load(&data[size_t(block * 8 + i) * LANES]);
            total += sum(sums);
        }
        const std::chrono::duration<double> time = std::chrono::steady_clock::now() - start;
        best = std::max(best, vectors * sizeof(Vec) / time.count() / 1e9);
    }
    std::printf("%.1f\n", best);        // GB/s
    return total == 0;                  // uses the sum, so that the loop is not removed
}
