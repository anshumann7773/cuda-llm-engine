# 2. The C++ engine

This is the same model as in [part 1](01-how-a-language-model-runs.md), without NumPy. Almost all the time goes into one operation, so this page is mostly about that one: multiplying by a weight table.

```
for every row r of the table:   y[r] = x[0] * w[r][0] + x[1] * w[r][1] + ...
```

SmolLM2-135M does this 211 times per token: 7 tables in each of 30 layers, and one more for the scores. Together the tables hold 134.5 million weights.

## What each version changes

Tokens per second, median of 3 runs, on a cloud machine with 4 cores of an Intel Xeon at 2.1 GHz. *Reading* is going through a prompt of 256 tokens. *Writing* is producing new tokens.

| Version | Reading | Writing |
|---|---|---|
| NumPy, all cores | 388 | 22 |
| C++ plain, 1 core | 14 | 4.8 |
| + SIMD | 78 | 17 |
| + tiles | 144 | 15 |
| + all 4 cores | 476 | 47 |
| + bfloat16 weights | 397 | 53 |

The machine is shared with others, so single runs vary by about 20%. The two results that go down, writing with tiles and reading with bfloat16, are within that range.

### SIMD: many numbers per instruction

A normal instruction multiplies two numbers. A SIMD instruction multiplies 16 pairs at once (4 on Apple chips). The compiler could do this by itself, but not for a sum: floating-point results depend on the order of adding, and it must not change your result. So [simd.h](../src/simd.h) asks for it directly.

### Tiles: use what is already loaded

While reading a prompt, all tokens are multiplied by the same weights. The simple version fetches the weights again for every token. The tiled version takes 4 tokens and 4 rows at once, so every loaded weight is used 4 times. This made reading 1.8× faster on one core.

It cannot help with writing. There is only one new token, so every weight is used once.

### All cores

Each core takes some of the rows. They write to different places, so they never have to wait for each other within a multiplication.

### bfloat16: half the memory traffic

A bfloat16 is a float with the lower half cut off. The model was published in this format, so nothing is lost. Now 269 MB per token come from memory instead of 538 MB.

## The limit: memory

To write one token, the engine has to go through **all** the weights once. This gives a simple upper limit:

```
tokens per second  <=  memory speed / size of the weights
```

This machine reads 32.4 GB/s, measured by [bandwidth_cpu.cpp](../src/bandwidth_cpu.cpp).

| Weights | Size | Limit | Measured | Share |
|---|---|---|---|---|
| float32 | 538 MB | 60 per second | 47 | 78% |
| bfloat16 | 269 MB | 120 per second | 53 | 44% |

With float32, the engine is close to the limit, so faster arithmetic would hardly help. With bfloat16 the limit doubles but the speed does not. Something other than memory now takes the time. I have not measured what it is.

This is the main idea for the GPU. On paper a Tesla T4 reads 320 GB/s, about ten times as much as this machine. INT8 weights would halve the traffic once more.

## How it is checked

The tests run all 6 combinations of matrix multiply and weight format. Each one reads a text at once, in pieces and token by token. All of them have to match PyTorch's scores.

## Test yourself

1. Why is reading a prompt so much faster per token than writing?
2. Why does the compiler refuse to use SIMD for a sum of floats?
3. Why do tiles help with reading and not with writing?
4. A model has 7 billion weights in bfloat16, and your memory reads 100 GB/s. How many tokens per second can you write at most?
5. The plain C++ version is slower than NumPy. How can that be?
