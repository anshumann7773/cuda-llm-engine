// Measures how long the blocks of kernel_token.h need to wait for each other once.
#include <chrono>
#include <cstdio>

#include "cuda_common.h"
#include "kernel_token.h"

__global__ void only_barriers(int* arrived, int count) {
    int goal = 0;
    for (int i = 0; i < count; ++i) {
        arrive(arrived, goal);
        wait_for_all(arrived, goal);
    }
}

int main() {
    int device, processors;
    CHECK(cudaGetDevice(&device));
    CHECK(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device));
    const int count = 10000;
    GpuArray<int> arrived(std::vector<int>{0});
    double best = 1e9;
    for (int run = 0; run < 5; ++run) {
        arrived.upload({0});
        arrived.download(1);                        // wait for the GPU
        const auto start = std::chrono::steady_clock::now();
        only_barriers<<<processors, TOKEN_THREADS>>>(arrived.data(), count);
        arrived.download(1);
        const std::chrono::duration<double> time = std::chrono::steady_clock::now() - start;
        best = std::min(best, time.count() / count * 1e6);
    }
    CHECK(cudaGetLastError());
    std::printf("%.2f\n", best);                    // microseconds
}
