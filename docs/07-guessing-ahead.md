# 7. Guessing ahead

Writing one token means reading all weights of the model, and the memory sets the limit for that. SmolLM2-1.7B has 1.7 GB of INT8 weights, so the T4 cannot write more than 141 tokens per second with it. This engine reaches 113, which is **80%** of the limit.

*Speculative decoding* gets around the limit. Something fast guesses the next tokens, and the large model checks all of them in one step. It reads its weights once for several tokens.

## Results

SmolLM2-1.7B with INT8 weights writes, Tesla T4, median of 3 runs, 128 tokens per answer:

| Who guesses | Tokens ahead | Open questions | Answers that repeat the question |
|---|---|---|---|
| nobody | | 113 | 111 |
| the text so far | 4 | 108 | 151 |
| the text so far | 7 | 103 | 135 |
| SmolLM2-135M | 2 | **130** | 147 |
| **SmolLM2-135M** | 4 | 124 | **165** |
| SmolLM2-135M | 7 | 100 | 156 |

*Tokens per second.* Open questions are like "Why is the sky blue?". The others ask to change a detail in a given text or program. There are 6 and 4 of them, so other questions can give other numbers.

That is **15% faster** for open questions and **48% faster** when the answer repeats much of the question. All answers were the same as without guesses.

The gain varies between sessions. After the changes of [part 8](08-finding-the-lost-time.md), I measured everything again on a T4 that ran a little slower: 112 tokens per second without guesses, then **10% faster** for open questions (123) and **38% faster** when the answer repeats the question (152).

## How it works

One step in [speculative.h](../src/speculative.h) with 4 guesses:

1. The small model writes 4 tokens: `the cat sat on`.
2. The large model gets its own last token and the 4 guesses together. For each of them it says what should come next.
3. It compares from left to right. If it agrees with `the cat` but wants `slept` after that, 2 guesses were right.
4. The answer grows by `the cat slept`: the right guesses and the large model's own choice. So even a completely wrong guess still gives one token.
5. Both models forget the wrong tokens. That is easy with a KV cache: the length goes back, and the next step writes over the old entries.

The answer cannot change, because every token in it was chosen by the large model. Wrong guesses only cost time.

**Guessing from the text** needs no second model. It looks for the last 2 or 3 tokens earlier in the text and proposes what came after them.

## When does it pay off?

| SmolLM2-135M guesses | 2 ahead | 4 ahead | 7 ahead |
|---|---|---|---|
| Right guesses, open questions | 65% | 49% | 35% |
| Tokens per step | 2.3 | 2.9 | 3.4 |
| Time per step | 17.5 ms | 23.8 ms | 33.8 ms |

One token without guesses takes 8.8 ms. More guesses give more tokens per step, but each step also takes longer. For open questions, 2 guesses are best.

## Making the check fast

The first version was **slower** with guesses than without them: 81 tokens per second for open questions with 4 guesses, and not 116. Checking 5 tokens took about three times as long as writing one, although the same weights are read.

The reason was `matmul_few`. For each weight, it loaded 5 numbers of the input one by one, and these loads took longer than the multiplications. Three changes made it 2 to 3 times faster:

- **Load 4 numbers at once** (`float4`), because neighbouring columns are needed together anyway.
- **Use them for 2 rows** of the table, so half as many loads are needed.
- **Unroll the loop**, so that the next loads start before the first one has arrived.

Milliseconds for a table with 16384 x 2048 INT8 weights. Reading it takes at least 0.139 ms:

| Tokens | 1 | 2 | 3 | 5 | 8 |
|---|---|---|---|---|---|
| Before | 0.150 | 0.440 | 0.475 | 0.517 | 0.568 |
| After | 0.133 | 0.137 | 0.201 | 0.254 | 0.299 |

My first try had a mistake that only the profile showed. I had written the loop so that the compiler could not see that 4 INT8 weights are in the same word, and it loaded them one by one. A single user of the server in part 6 dropped from 355 to 205 tokens per second. Now each word is loaded once, and the server reaches 361 with one user and 3,147 with 128. Only the INT8 version with separate kernels got a bit slower for a single user of the small model, 304 instead of 342 tokens per second. The version with one launch per token has its own kernel and stayed at about 520.

**What is left:** with several tokens, the calculations set the limit, and no longer the memory. In the profile run, the T4 used 63 to 69 of its 70 watts while checking and lowered its clock from 1590 to between 1095 and 1170 MHz.

## Limits

- It always picks the most likely token. With random choices, the check needs a rule that keeps the probabilities right.
- The number of guesses is fixed. It could adapt to how many were right lately.
- It works for one user. With many users, the GPU is busy anyway, and wrong guesses would take time away from others.

## Repeat it

```bash
python tools/download_model.py SmolLM2-1.7B-Instruct        # 3.4 GB
python tools/export_model.py models/SmolLM2-1.7B-Instruct
make cuda && python benchmark_speculative.py
```

## Test yourself

1. Why can checking 3 tokens take much less time than writing 3 tokens?
2. Why does a step always give at least one new token?
3. What has to happen in the KV cache after a wrong guess?
4. Why do more guesses make it slower at some point?
5. Why does it help less if the large model is not limited by memory?
