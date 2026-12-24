// A tiny stand-in for the CUDA runtime, so the kernels can run on a machine
// without an NVIDIA GPU. A launch becomes a loop over all blocks, and every
// thread of a block becomes a "fiber" that pauses at __syncthreads() until the
// others have arrived there too.
//
// It finds logic mistakes: wrong indices, wrong order, wrong buffer, a missing
// barrier. FAKE_CUDA_REVERSE=1 runs blocks and threads in the opposite order. A
// correct kernel gives the same result; one with a race condition usually does not.
// It says nothing about speed.
//
// PROCESSORS blocks run at the same time, each on its own CPU thread, so blocks can
// also wait for each other. Needs -fopenmp.
#pragma once
#include <sched.h>
#include <setjmp.h>
#include <ucontext.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#define __global__
#define __launch_bounds__(threads)
#define __host__
#define __device__
#define __shared__ static thread_local
#define WAIT_A_MOMENT() sched_yield()

struct alignas(16) float4 {
    float x, y, z, w;
};

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x = 1, unsigned y = 1, unsigned z = 1) : x(x), y(y), z(z) {}
};
inline thread_local dim3 blockIdx, threadIdx, blockDim, gridDim;

namespace fake {
inline const char* wanted = std::getenv("FAKE_CUDA_PROCESSORS");
inline const int PROCESSORS = wanted ? std::atoi(wanted) : 4;
struct Fiber {
    ucontext_t start;                   // only for the first switch to this fiber
    jmp_buf paused;                     // for all later ones
    std::vector<char> stack = std::vector<char>(32 * 1024);
    bool started, done;
};
inline thread_local std::vector<Fiber> fibers;
inline thread_local jmp_buf scheduler;
inline thread_local Fiber* current;
inline std::function<void()> body;

inline void fiber_main() {
    body();
    current->done = true;
    _longjmp(scheduler, 1);
}

// swapcontext() would do the same, but it calls the operating system every time.
// Switching with setjmp and longjmp does not, which makes the tests much faster.
inline void resume(Fiber& fiber) {
    current = &fiber;
    if (_setjmp(scheduler)) return;     // the fiber paused or finished
    if (fiber.started) _longjmp(fiber.paused, 1);
    fiber.started = true;
    setcontext(&fiber.start);
}
inline void pause() {
    if (!_setjmp(current->paused)) _longjmp(scheduler, 1);
}

// Runs all threads of one block, from barrier to barrier.
inline void run_block(unsigned threads, bool reverse) {
    if (fibers.size() < threads) fibers.resize(threads);
    for (unsigned t = 0; t < threads; ++t) {
        Fiber& fiber = fibers[t];
        getcontext(&fiber.start);
        fiber.start.uc_stack.ss_sp = fiber.stack.data();
        fiber.start.uc_stack.ss_size = fiber.stack.size();
        fiber.start.uc_link = nullptr;
        fiber.started = fiber.done = false;
        makecontext(&fiber.start, fiber_main, 0);
    }
    for (bool running = true; running;) {
        running = false;
        for (unsigned k = 0; k < threads; ++k) {
            const unsigned t = reverse ? threads - 1 - k : k;
            if (fibers[t].done) continue;
            threadIdx = dim3(t % blockDim.x, t / blockDim.x, 0);
            resume(fibers[t]);
            running |= !fibers[t].done;
        }
    }
}

template <class Kernel, class... Args>
void launch(dim3 grid, dim3 block, Kernel kernel, Args... args) {
    static const bool reverse = std::getenv("FAKE_CUDA_REVERSE") != nullptr;
    body = [=] { kernel(args...); };
    const unsigned blocks = grid.x * grid.y;
    #pragma omp parallel for schedule(static, 1) num_threads(PROCESSORS)
    for (unsigned k = 0; k < blocks; ++k) {
        const unsigned b = reverse ? blocks - 1 - k : k;
        gridDim = grid;
        blockDim = block;
        blockIdx = dim3(b % grid.x, b / grid.x, 0);
        run_block(block.x * block.y, reverse);
    }
}
}  // namespace fake

inline void __syncthreads() { fake::pause(); }

using std::min;                         // CUDA has its own for GPU code
using std::max;
// Swaps numbers inside a warp. Here all threads of the block have to call it together.
template <class T>
T __shfl_xor_sync(unsigned, T mine, unsigned distance) {
    static thread_local T slots[1024];
    slots[threadIdx.x] = mine;
    __syncthreads();
    mine = slots[threadIdx.x ^ distance];
    __syncthreads();
    return mine;
}

inline void __threadfence() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
inline int atomicAdd(int* p, int x) { return __atomic_fetch_add(p, x, __ATOMIC_SEQ_CST); }

enum cudaDeviceAttr { cudaDevAttrMultiProcessorCount };
enum cudaError_t { cudaSuccess, cudaErrorMemoryAllocation };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
using cudaEvent_t = std::chrono::steady_clock::time_point;

inline const char* cudaGetErrorString(cudaError_t) { return "fake CUDA error"; }
inline cudaError_t cudaGetDevice(int* device) { *device = 0; return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr, int) {
    *value = fake::PROCESSORS;
    return cudaSuccess;
}
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
template <class T> cudaError_t cudaMalloc(T** p, size_t bytes) {
    *p = static_cast<T*>(std::malloc(bytes));
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* to, const void* from, size_t bytes, cudaMemcpyKind) {
    std::memcpy(to, from, bytes);
    return cudaSuccess;
}
inline cudaError_t cudaEventCreate(cudaEvent_t*) { return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t& e) {
    e = std::chrono::steady_clock::now();
    return cudaSuccess;
}
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
    *ms = std::chrono::duration<float, std::milli>(b - a).count();
    return cudaSuccess;
}
