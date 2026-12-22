// Small helpers for the CUDA programs: error checks and arrays in GPU memory.
#pragma once
#include <cuda_runtime.h>

#include <vector>

#include "model_file.h"

// CUDA calls report problems through a return code that is easy to ignore.
// This wrapper stops the program at the first failure and says where it was.
#define CHECK(call)                                                             \
    do {                                                                        \
        const cudaError_t err = (call);                                         \
        if (err != cudaSuccess)                                                 \
            fail(std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": "  \
                 + cudaGetErrorString(err));                                    \
    } while (0)

// An array in GPU memory that is freed automatically.
template <class T>
class GpuArray {
public:
    explicit GpuArray(size_t count) : count_(count) { CHECK(cudaMalloc(&data_, count * sizeof(T))); }
    explicit GpuArray(const std::vector<T>& source) : GpuArray(source.size()) { upload(source); }
    ~GpuArray() { cudaFree(data_); }
    GpuArray(const GpuArray&) = delete;
    GpuArray& operator=(const GpuArray&) = delete;

    T* data() const { return data_; }
    void upload(const std::vector<T>& source) {
        if (source.size() > count_) fail("a GPU array is too small");
        CHECK(cudaMemcpy(data_, source.data(), source.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    // Waits until the GPU has finished all earlier kernels.
    std::vector<T> download(size_t count) const {
        std::vector<T> result(count);
        CHECK(cudaMemcpy(result.data(), data_, count * sizeof(T), cudaMemcpyDeviceToHost));
        return result;
    }

private:
    size_t count_;
    T* data_ = nullptr;
};

// Number of blocks needed to cover `items` items, rounded up.
inline unsigned blocks_for(size_t items, size_t per_block) {
    return unsigned((items + per_block - 1) / per_block);
}
