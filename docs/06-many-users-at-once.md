# 6. Many users at once

With one user, the GPU spends most of its time waiting. A step for 64 tokens takes about 6 times as long as a step for one token, and not 64 times. So a server should always compute for many users together.

## Results

128 users ask at the same moment. Their questions and answers have 16 to 256 tokens. Tesla T4, INT8 weights, median of 3 runs:

| Users answered at once | Tokens per second, all together | Time between two tokens of one user |
|---|---|---|
| 1 | 351 | 2.7 ms |
| 4 | 699 | 5.4 ms |
| 16 | 1,583 | 8.3 ms |
| 64 | 2,538 | 17.2 ms |
| **128** | **2,810** | 24.8 ms |

![Tokens per second for all users together](users.svg)

That is **8 times** as much as the same program with one slot. The kernel with one launch per token from part 4 is faster for a single user. Against that one, I estimate about 6 times. The price is that each user gets their answer more slowly, but 25 ms per token is still much faster than anyone reads.

Every one of the 128 answers was the same as when that user was alone.

On a real server, people do not arrive together. With 64 slots and random arrivals:

| New users per second | First token after (median) | 95% of users within |
|---|---|---|
| 5 | 21 ms | 35 ms |
| 15 | 33 ms | 73 ms |
| 25 | 93 ms | 713 ms |

At 25 users per second, this T4 is close to its limit, and some users have to wait in a queue.

## How it works

**Slots.** Every user who is being answered has a slot, which is a place in the KV cache. Each token carries its slot and its position (`Place` in [kernels_fast.h](../src/kernels_fast.h)). The multiplications do not care whom a token belongs to. Only the attention needs to know, because a user's tokens may only look at that user's cache.

**The scheduler.** Before each step, [scheduler.h](../src/scheduler.h) collects up to 256 tokens:

1. the newest token of every answer that is being written,
2. then tokens of new questions, until the step is full. A long question can be split over several steps, so it does not stop everyone else.

**Continuous batching.** When an answer ends, the next user gets the slot in the very next step. The simple way, *static batching*, waits until the whole group is finished:

| Slots | Static | Continuous |
|---|---|---|
| 4 | 562 | 699 |
| 16 | 1,288 | 1,583 |
| 64 | 2,359 | 2,538 |

With 64 slots there are only two groups here, so little time is lost by waiting. New users benefit more: with 64 slots, half of them have their first token after 1.1 s instead of 4.1 s.

## Making it fast

The first version reached 1,892 tokens per second with 64 slots, and 8 users were hardly better off than one. The profile showed that multiplications took 73 to 85% of the time. So I timed every kernel for every table size. Milliseconds for one multiplication with a 576 x 1536 table:

| Tokens | `matmul_few` | `matmul_tiled`, 64 rows | `matmul_tiled`, 16 rows |
|---|---|---|---|
| 8 | **0.033** | 0.143 | 0.062 |
| 64 | 0.098 | 0.168 | **0.080** |
| 256 | 0.361 | **0.183** | 0.302 |

No kernel is best everywhere. The tiled kernel from part 4 was made for prompts of 256 tokens. With only 9 blocks for a table of 576 rows, most of the T4's 40 processors had nothing to do. Now `multiply()` in [fast_engine.h](../src/fast_engine.h) picks the kernel by the number of tokens and rows.

The attention changed too. In this model, 3 heads share the same keys and values. One block now computes all 3, so it loads the keys once and not 3 times.

## Limits

- It always picks the most likely token, and the users come from a file. A real server also needs a network interface.
- I did not compare it with vLLM or TensorRT-LLM, which are made for this job.
- Room for the longest text is reserved for every slot. vLLM divides the cache into pages, which wastes much less.
- Speeds vary by 5 to 10% between runs. In the session of this page, the single-user kernel reached 500 tokens per second, and not the 525 of part 5.

## Test yourself

1. Why does a step for 64 users not take 64 times as long as for one?
2. Why does each user get tokens more slowly when more users are answered at once?
3. Why does the attention need the slot of a token, but the matrix multiply does not?
4. What happens to the other users if a very long question is read in one step?
5. When does continuous batching help most: with answers of equal or of very different length?
