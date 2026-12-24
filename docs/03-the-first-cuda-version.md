# 3. The first CUDA version

The same model again, now on the GPU. Every step of the model is one *kernel*, a function that thousands of GPU threads run at the same time. The kernels are in [kernels.h](../src/kernels.h), and [engine_cuda.cu](../src/engine_cuda.cu) starts them in the right order.

This version is meant to be easy to read. Making it fast comes next.

## Threads and blocks

```
matmul<<<blocks, 256>>>(y, x, w, ...);
```

This starts `blocks` groups of 256 threads. All of them run the same code. Each thread computes its own number from `blockIdx` and `threadIdx`, and that number tells it which result to compute.

There are two kinds of kernels here:

- **One result per thread.** The threads do not need each other. `matmul`, `add` and `apply_rope` work like this.
- **One vector per block.** RMSNorm and softmax need a sum over a whole vector, so 64 threads share the work.

## Adding up together

`rms_norm` is the kernel to know well:

1. Each thread adds up its share of the squares and writes it into *shared memory*. This is small, fast memory that only the threads of one block can see.
2. `__syncthreads()` makes everyone wait until all shares are written.
3. Thread 0 adds the shares and computes the scale.
4. `__syncthreads()` again, so that nobody uses the scale before it is there.
5. All threads scale their numbers.

Without step 2, thread 0 could read a share that is not written yet. This is a *race condition*. The result would be right on some runs and wrong on others.

## Rows or columns?

A GPU thread does not read memory alone. 32 threads move in step, and the GPU fetches memory in pieces of up to 128 bytes. It is ideal when these 32 threads want 32 neighbouring numbers, because one piece then serves all of them.

In `matmul`, thread 0 works on row 0, thread 1 on row 1, and so on. At any moment all of them read the *same column*:

- **Table stored by rows** (as in the file): their numbers are 576 places apart. Every thread needs its own piece of memory and uses 4 bytes of it at a time. The rest is only useful later, if it is still in the GPU's small cache.
- **Table stored by columns:** their numbers are neighbours. One piece serves all 32 threads.

The arithmetic is the same and only the order of the numbers in memory changes. On a Tesla T4, in tokens per second (median of 3 runs):

| Tables stored | Reading a prompt | Writing |
|---|---|---|
| by rows | 274 | 33 |
| by columns | **2,221** | **123** |
| Gain | 8.1× | 3.7× |

*(The numbers in the README come from a later run and differ a little.)*

On a CPU, rows were the right choice, because there one core reads a whole row by itself.

## How far is it from the limit?

As in [part 2](02-the-cpp-engine.md#the-limit-memory), writing a token means reading all weights once. We measured 240.9 GB/s for the T4's memory, and the float32 weights take 538 MB. That allows 448 tokens per second. We reach 123, which is **27%** of the limit.

So memory is not what holds this version back. One token takes 8.1 ms, and the weights alone could be read in 2.2 ms. One suspect is starting 573 small kernels per token. [Part 4](04-the-fast-cuda-version.md) measures it, and finds something else first.

## What stays on the CPU

The scores come back to the CPU after every token, and the CPU picks the largest. Copying them also makes the CPU wait for the GPU, because a kernel launch returns at once, before the work is done.

## How it is checked

- The kernels run on an ordinary CPU, using a small [stand-in for CUDA](../tests/fake_cuda/cuda_runtime.h). The scores have to match PyTorch's.
- The stand-in also runs all threads in the opposite order. A kernel with a race condition then usually gives a different result.
- I removed each `__syncthreads()` in turn to see if the tests notice. They did, except for one, which turned out not to be needed and is gone now.
- On a real GPU, the same tests run on the real program.

## Test yourself

1. What happens if you remove the first `__syncthreads()` in `rms_norm`?
2. Why is storing by columns good for the GPU, but by rows good for the CPU?
3. Why does `softmax` work with one block per row of scores and not with one thread per score?
4. Why would a timer around a kernel launch show almost no time?
5. Writing one token starts about 19 kernels per layer. What could make that a problem for a small model?
