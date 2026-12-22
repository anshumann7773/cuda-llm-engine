// Measures how fast this GPU can read its own memory. No engine can go through
// its weights faster than that.
#include <chrono>
#include <cstdio>

#include "cuda_common.h"
#include "kernels.h"

// Every thread adds up 64 numbers. Threads next to each other read numbers next
// to each other, which is the best case for a GPU.
__global__ void read_all(float* totals, const float* data, int threads) {
    const int index = thread_index();
    if (index >= threads) return;
    float total = 0;
    for (int i = 0; i < 64; ++i) total += data[size_t(i) * threads + index];
    totals[index] = total;
}

int main() {
    const int threads = 1 << 22, repeats = 50;      // 1 GiB, far more than the cache holds
    const GpuArray<float> data(std::vector<float>(size_t(threads) * 64, 1.0f)), totals(size_t{threads});
    double best = 0;
    for (int run = 0; run < 5; ++run) {
        totals.download(1);                         // wait for the GPU
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i)
            read_all<<<blocks_for(threads, THREADS), THREADS>>>(totals.data(), data.data(), threads);
        totals.download(1);
        const std::chrono::duration<double> time = std::chrono::steady_clock::now() - start;
        best = std::max(best, repeats * 256.0 * threads / time.count() / 1e9);
    }
    CHECK(cudaGetLastError());
    std::printf("%.1f\n", best);                    // GB/s
}
