// Small helpers for the CUDA programs: error checks and arrays in GPU memory.
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <map>
#include <string>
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

// Adds up how long each kind of kernel takes, with --profile 1. An event is a time
// stamp that the GPU itself takes when it has finished everything before it.
class Profiler {
public:
    explicit Profiler(bool on) : on_(on) {}

    void start() { if (on_) record(""); }
    // Everything since the last call belongs to `name`.
    void mark(const char* name) { if (on_) record(name); }

    void print() {
        if (!on_) return;
        std::map<std::string, float> totals;
        float all = 0;
        for (size_t i = 0; i < names_.size(); ++i) {
            CHECK(cudaEventSynchronize(events_[i]));
            if (names_[i].empty()) continue;            // the start of a forward pass
            float ms = 0;
            CHECK(cudaEventElapsedTime(&ms, events_[i - 1], events_[i]));
            totals[names_[i]] += ms;
            all += ms;
        }
        for (const auto& [name, ms] : totals)
            std::fprintf(stderr, "%-24s%9.2f ms %5.1f%%\n", name.c_str(), ms, 100 * ms / all);
        for (cudaEvent_t event : events_) cudaEventDestroy(event);
    }

private:
    void record(const char* name) {
        events_.emplace_back();
        names_.push_back(name);
        CHECK(cudaEventCreate(&events_.back()));
        CHECK(cudaEventRecord(events_.back()));
    }

    const bool on_;
    std::vector<cudaEvent_t> events_;
    std::vector<std::string> names_;
};

// The sine or cosine of the rotation angle for every position and pair of numbers.
inline std::vector<float> angles(const Config& config, int max_tokens, bool sine) {
    const int pairs = config.head_dim() / 2;
    std::vector<float> result;
    for (int position = 0; position < max_tokens; ++position)
        for (int i = 0; i < pairs; ++i) {
            const double angle = position * std::pow(double(config.rope_theta), -double(i) / pairs);
            result.push_back(float(sine ? std::sin(angle) : std::cos(angle)));
        }
    return result;
}

// Number of blocks needed to cover `items` items, rounded up.
inline unsigned blocks_for(size_t items, size_t per_block) {
    return unsigned((items + per_block - 1) / per_block);
}
