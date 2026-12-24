# 4. The fast CUDA version

[Part 3](03-the-first-cuda-version.md) guessed that starting many small kernels costs most of the time. Measuring showed something else, so this page starts there.

## Measure first

`--profile 1` lets the GPU itself write down when each step ends. For the first version, writing tokens:

| Step | Share of the time |
|---|---|
| matrix multiply | 77% |
| attention | 11% |
| norms | 5% |
| everything else | 7% |

The guess was wrong. The multiplications were slow by themselves.

## Results

Tokens per second on a Tesla T4, median of 3 runs:

| Version | Reading a prompt | Writing |
|---|---|---|
| First version, tables by columns | 2,209 | 122 |
| + faster, joined kernels | 4,441 | 201 |
| + bfloat16 weights | 10,942 | 291 |
| + INT8 weights | 8,099 | 326 |
| **+ one launch per token** | **10,740** | **530** |
| Gain | 4.9× | 4.3× |

Reading 256 tokens takes only about 25 ms, so its speed varies a lot between runs. The last two rows use the same code for reading, and the difference between them is noise. Writing is steadier. The numbers in the README come from a later run and differ a little.

## Step 1: enough threads to keep the memory busy

An answer from memory takes a long time to arrive. The memory is only fully used if thousands of requests are under way at once. The first version had one thread per result, so only 576 to 1,536 threads, and most of them were waiting.

`matmul_few` lets 8 groups of 32 threads share the columns and add up their parts at the end. More groups helped until about 16:

| Groups per block | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| Tokens per second, float32 | 131 | 178 | 213 | 226 | 226 |

*(One run each.)* [Part 7](07-guessing-ahead.md#making-the-check-fast) makes this kernel faster for 2 to 8 tokens.

This step also joins kernels: q, k and v are computed by one multiplication, gate and up by another, and the whole attention is one kernel. A layer needs 9 launches and not 19.

## Step 2: use each loaded number more often

While reading a prompt, many tokens need the same weights. `matmul_tiled` copies pieces of the weights and the inputs into shared memory and multiplies 64 tokens with 64 rows there.

My first version of it gave each thread one result. It then had to load two numbers from shared memory for every multiplication, and that was the bottleneck. Now each thread computes 4 × 4 results, so every loaded number is used 4 times. This is the same trick as the CPU tiles in [part 2](02-the-cpp-engine.md). With INT8 weights, the multiplications of a 256-token prompt went from 50 ms to 17 ms.

## Step 3: smaller weights

- **bfloat16** loses nothing, because the model was published in this format.
- **INT8** stores each weight as a whole number from -127 to 127, and one scale per row. The scale is the largest weight of the row divided by 127.

INT8 does lose accuracy. [check_int8.py](../tools/check_int8.py) measures how much, on 5,584 tokens of documentation and licence text. (Without a text of your own, it reads [part 1](01-how-a-language-model-runs.md). That is short, so the two values are even closer: 17.10 and 17.08.)

| | Original | INT8 |
|---|---|---|
| Perplexity (lower is better) | 16.11 | 16.16 |
| Same first choice as the original | | 96.2% |

## Step 4: one launch per token

Going from float32 to INT8 removes 0.4 GB of reading per token and saved about 1.5 ms. But about 3 ms were left, and reading the INT8 weights takes only 0.6 ms. What remained did not depend on the weights: 273 launches per token, one after the other.

So `compute_token` is a single kernel for the whole token. One block runs on each of the T4's 40 processors and stays until the end. Between the steps, all blocks have to wait for each other. `__syncthreads()` cannot do that, because it only works inside one block. So [kernel_token.h](../src/kernel_token.h) builds a barrier for the whole GPU:

1. Each block makes its results visible (`__threadfence`) and adds 1 to a shared counter (`atomicAdd`).
2. It waits until the counter shows that all blocks have arrived.
3. It uses another `__threadfence`, so that it does not read old numbers from its own cache.

**The danger:** if one block cannot start because the others occupy the GPU, everyone waits forever. That is why there is exactly one block per processor. My first version also needed 128 registers per thread, and a T4 has room for only 64 with 1,024 threads. `__launch_bounds__` makes the compiler stay within the limit.

## How far is it from the limit?

The INT8 weights take 134 MB and the memory reads 241 GB/s, so the limit is about 1,790 tokens per second. This version reached 530, or **30%**.

That is the same share as the first version had, but of a limit that is 4 times higher. One token took 1.9 ms, and reading the weights would take 0.6 ms. [Part 8](08-finding-the-lost-time.md) finds much of the rest and reaches 650. A larger model gets closer to the limit, because it has more weights to read between the barriers: SmolLM2-1.7B reaches 80% ([part 7](07-guessing-ahead.md)).

## How it is checked

- All versions match the reference on a T4 and on the CPU stand-in for CUDA, also with the threads in reverse order.
- The stand-in now runs 4 blocks at the same time, because the barrier needs that. Another test runs 26, so that the attention heads get split ([part 8](08-finding-the-lost-time.md)).
- On the benchmark prompt, all six versions wrote exactly the same 200 tokens.

## Test yourself

1. Why does one thread per result leave the memory idle, although every thread is reading?
2. Why does `matmul_tiled` help with a prompt but not with a single token?
3. Why does INT8 need a scale for each row and not one for the whole table?
4. Why must there be exactly one block per processor in `compute_token`?
5. What could go wrong without the second `__threadfence()` in the barrier?
