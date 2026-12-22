# 5. Against PyTorch, and against the hardware

## The comparison

Same Tesla T4, same model, same prompt of 256 tokens, 128 written tokens, median of 3 runs. Tokens per second:

| | Reading a prompt | Writing |
|---|---|---|
| PyTorch 2.14, float32 | 6,222 | 30 |
| PyTorch 2.14, float16 | 6,517 | 27 |
| PyTorch 2.14, float16, compiled | (same code as above) | 257 |
| This engine, bfloat16 weights | 11,839 | 495 |
| This engine, INT8 weights | 11,338 | 650 |

- **Fair pair:** 16 bits against 16 bits, compiled PyTorch against the kernel with one launch per token. That is **1.9 times** as fast for writing. (It was 1.6 times before the changes of [part 8](08-finding-the-lost-time.md).)
- INT8 makes it 2.5 times, but it changes the weights slightly ([what that costs](04-the-fast-cuda-version.md#step-3-smaller-weights)).
- For reading, it is 1.8 times as fast as PyTorch in float16.

`torch.compile` speeds up PyTorch's writing about 10 times. Without it, Python starts hundreds of small GPU steps for each token, and the GPU mostly waits for Python. Part 4 found the same problem in this engine and solved it with a single launch.

## What this does not show

- **PyTorch runs almost any model, this engine runs one design.** That freedom costs time.
- The model is tiny. With a larger one, more time goes into reading weights, and the difference would probably shrink.
- One user, one text at a time. Servers handle many at once, and programs made for that, such as vLLM or TensorRT-LLM, were not tested.
- PyTorch calculated in float16. This engine only stores the weights in 16 bits and calculates in float32.
- One T4 in Colab. Newer GPUs can behave differently.

## How close to the limit?

Writing a token means reading all weights once. The T4 reads 241 GB/s (`bandwidth_cuda`), which gives a limit for each format:

| | Limit, tokens per second | Reached | Share |
|---|---|---|---|
| float32, first version | 448 | 122 | 27% |
| PyTorch, float16, compiled | 897 | 257 | 29% |
| bfloat16, one launch, first version | 897 | 417 | 47% |
| INT8, one launch, first version | 1,793 | 525 | 29% |
| **bfloat16, one launch, now** | 897 | 495 | **55%** |
| **INT8, one launch, now** | 1,793 | 650 | **36%** |

## Where does the rest of the time go?

*This section is about the first version of the kernel, which wrote 525 tokens per second with INT8 weights.* I had three ideas and tested each one:

1. **Waiting at the barriers.** `barrier_cuda` measures about 1 microsecond for one barrier. 152 of them take about 0.15 ms of the 1.9 ms per token. So this is about 8%, and not the main reason.
2. **Idle processors.** Each block takes 32 rows at a time, so a table with 576 rows keeps only 18 of the 40 processors busy. Smaller pieces should help, but they made it slower:

    | Rows per piece | 32 | 16 | 8 |
    |---|---|---|---|
    | Tokens per second | 537 | 485 | 371 |

3. **Waiting for single numbers.** Each thread could request several weights before using the first one. That did not help either:

    | Words requested at once | 1 | 2 | 4 | 8 | 16 |
    |---|---|---|---|---|---|
    | Tokens per second | 535 | 520 | 501 | 488 | 417 |

*(Medians of 3 runs.)* Ideas 2 and 3 did not go into that version, because the simple one won. [Part 8](08-finding-the-lost-time.md) finds the reason with a profiler and a clock inside the kernel, and uses improved forms of both.

## Repeat it

The [notebook](../notebooks/colab.ipynb) does everything on a free T4. `python tools/draw_chart.py` draws the chart from the files in `results/`.

## Test yourself

1. Why is PyTorch without `torch.compile` so slow at writing, but not at reading?
2. Why is it unfair to compare our INT8 version with PyTorch's float16 version?
3. INT8 has half the bytes of bfloat16. Why is it not twice as fast?
4. Smaller pieces keep more processors busy. What could make them slower anyway?
5. Would you expect a bigger or smaller lead over PyTorch with a model 10 times as large?
