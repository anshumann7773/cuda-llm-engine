# 6. Many users at once

With one user, the GPU spends most of its time waiting. A step for 64 tokens takes about 6 times as long as a step for one token, and not 64 times. So a server should always compute for many users together.

## Results

128 users ask at the same moment. Their questions and answers have 16 to 256 tokens. Tesla T4, INT8 weights, median of 3 runs:

| Users answered at once | Tokens per second, all together | Time between two tokens of one user |
|---|---|---|
| 1 | 361 | 2.6 ms |
| 4 | 928 | 4.0 ms |
| 16 | 1,993 | 6.3 ms |
| 64 | 2,904 | 14.6 ms |
| **128** | **3,147** | 21.6 ms |

![Tokens per second for all users together](users.svg)

That is **almost 9 times** as much as the same program with one slot. The kernel with one launch per token from part 4 is faster for a single user. Against that one, I estimate about 5 times (650 tokens per second after [part 8](08-finding-the-lost-time.md)). The price is that each user gets their answer more slowly, but 22 ms per token is still much faster than anyone reads.

Every one of the 128 answers was the same as when that user was alone.

On a real server, people do not arrive together. With 64 slots and random arrivals:

| New users per second | First token after (median) | 95% of users within |
|---|---|---|
| 5 | 19 ms | 29 ms |
| 15 | 29 ms | 57 ms |
| 25 | 55 ms | 314 ms |

At 25 users per second, this T4 is close to its limit, and some users have to wait in a queue.

## How it works

**Slots.** Every user who is being answered has a slot, which is a place in the KV cache. Each token carries its slot and its position (`Place` in [kernels_fast.h](../src/kernels_fast.h)). The multiplications do not care whom a token belongs to. Only the attention needs to know, because a user's tokens may only look at that user's cache.

**The scheduler.** Before each step, [scheduler.h](../src/scheduler.h) collects up to 256 tokens:

1. the newest token of every answer that is being written,
2. then tokens of new questions, until the step is full. A long question can be split over several steps, so it does not stop everyone else.

**Continuous batching.** When an answer ends, the next user gets the slot in the very next step. The simple way, *static batching*, waits until the whole group is finished:

| Slots | Static | Continuous |
|---|---|---|
| 4 | 751 | 928 |
| 16 | 1,606 | 1,993 |
| 64 | 2,752 | 2,904 |

With 64 slots there are only two groups here, so little time is lost by waiting. New users benefit more: with 64 slots, half of them have their first token after 1.0 s instead of 3.5 s.

## Making it fast

The first version reached 1,892 tokens per second with 64 slots, and 8 users were hardly better off than one. The profile showed that multiplications took 73 to 85% of the time. So I timed the two kernels for every table size. Milliseconds for one multiplication with a 576 x 1536 table:

| Tokens | `matmul_few` | `matmul_tiled` |
|---|---|---|
| 8 | **0.023** | |
| 16 | **0.023** | 0.152 |
| 64 | **0.047** | 0.163 |
| 128 | **0.092** | 0.173 |

The tiled kernel from part 4 was made for prompts of 256 tokens. With only 9 blocks for a table of 576 rows, most of the T4's 40 processors have nothing to do. For the largest table, with 49,152 rows, it wins from about 48 tokens on. So `multiply()` in [fast_engine.h](../src/fast_engine.h) picks the kernel by the number of tokens and rows.

`matmul_few` is this fast only since [part 7](07-guessing-ahead.md#making-the-check-fast). Before that, 64 slots reached 2,538 tokens per second and 128 slots 2,810.

The attention changed too. In this model, 3 heads share the same keys and values. One block now computes all 3, so it loads the keys once and not 3 times.

## Limits

- It always picks the most likely token, and the users come from a file. A real server also needs a network interface.
- I did not compare it with vLLM or TensorRT-LLM, which are made for this job.
- Room for the longest text is reserved for every slot. vLLM divides the cache into pages, which wastes much less.
- Speeds vary by 5 to 10% between runs. In the session of this page, the single-user kernel reached 522 tokens per second, and 525 in part 5.

## Test yourself

1. Why does a step for 64 users not take 64 times as long as for one?
2. Why does each user get tokens more slowly when more users are answered at once?
3. Why does the attention need the slot of a token, but the matrix multiply does not?
4. What happens to the other users if a very long question is read in one step?
5. When does continuous batching help most: with answers of equal or of very different length?
