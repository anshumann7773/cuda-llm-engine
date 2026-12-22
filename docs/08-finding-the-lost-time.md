# 8. Finding the lost time

[Part 5](05-against-pytorch.md#where-does-the-rest-of-the-time-go) ended with an open question: the INT8 kernel reached only 29% of what the memory allows, and three ideas about the reason were wrong. This part finds the reason and makes writing **24% faster** (525 to 650 tokens per second), with the same answers.

## Step 1: ask a profiler

[cuda-profiler](https://github.com/anshumann7773/cuda-profiler), another project of mine, said: **58% of the time, threads wait for each other at a barrier.** An empty barrier is cheap, so the likely reason was uneven work. For example, a table with 576 rows kept only 18 of the T4's 40 processors busy.

So I divided the rows evenly (`rows_per_piece`). It brought 6% with short texts and nothing with long ones. The profiler was right about the waiting, but this was not the main cause.

## Step 2: put a clock at every step

`clock64()` reads the GPU's clock cycles inside a kernel. With one reading after each step, the kernel shows where a token's time goes. With 256 to 384 tokens of text, after step 1:

| Step | Share of the time |
|---|---|
| Attention, and waiting for it | 37% |
| Reading weights and multiplying | 34% |
| Waiting for the other blocks, everywhere else | 11% |
| Normalizing | 8% |
| Adding up partial results | 8% |
| Everything else | 3% |

The reading steps already ran at about 140 to 240 GB/s of the possible 241, so there was little to gain. **Attention was the surprise.** It reads far less than the weights, but the model has 9 heads and each head was the work of one block. The other 31 processors waited.

## Step 3: fix what the clock shows

**Share each attention head between 4 blocks.** The difficulty is softmax: it needs the largest score of the whole head, and no block knows the scores of the others. Asking for it would cost one more barrier. Instead, each block uses the largest score of its own part, and the results are corrected when they are joined:

```
exp(score - largest of all) = exp(score - my largest) * exp(my largest - largest of all)
```

The second factor is the same for the whole block, so one number per block repairs everything.

**Add up inside a warp.** To get one sum from 1,024 threads, the first version halved the number of parts 10 times, and all threads waited after each round. The 32 threads of a warp can hand each other numbers directly (`__shfl_xor_sync`). Now each warp adds up its own, then each warp's sum goes through shared memory. That takes one `__syncthreads()` instead of 10.

**Request weights while waiting.** The next weights do not depend on the other blocks. So each thread requests its first four words between arriving at the barrier and waiting there. This brings about 4%.

## Results

INT8, 128 new tokens, median of 5 runs, all in one session on a Tesla T4:

| | After 256 tokens of text | After 13 tokens |
|---|---|---|
| Before | 540 | 616 |
| + rows divided evenly | 520 | 646 |
| + attention heads shared, weights requested early | 617 | 649 |
| + adding up inside warps | **676** | **712** |

The benchmark of [part 5](05-against-pytorch.md) gives 650 for the same kernel. Speeds in Colab vary by about 5%.

The profiler, before and after:

| | Before | After |
|---|---|---|
| One token | 2.04 ms | 1.47 ms |
| Waiting at a barrier | 58% | 37% |
| Memory busy | 35% | 44% |

*(13 tokens of text, 60 new ones. The T4 runs slower while it is being profiled.)*

## What is left

Now it reaches 36% of the limit with INT8 and 55% with bfloat16. No single large step is left. The rest is spread over many small ones, during which the memory has little to do: 152 waits for all blocks (0.8 microseconds each, even if everyone arrives together), normalizing, softmax, and the first answer of each new read. A larger model has more to read between them, so SmolLM2-1.7B gets much closer to its limit ([part 7](07-guessing-ahead.md)).

## Test yourself

1. The profiler said "threads wait". Why was that not enough to know what to change?
2. Why can a block use its own largest score in softmax, and what has to be corrected later?
3. What can the threads of a warp do that the threads of a block cannot?
4. Why is it safe to request weights before the other blocks have finished?
5. Why does a larger model get closer to the memory limit?
