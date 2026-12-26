# CUDA LLM engine

A language model engine written from scratch, on the way from readable NumPy to optimised **CUDA**. The goal is to measure and explain what makes it fast, one step at a time.

It runs [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), a family of small open models with the same design as Llama. No PyTorch is needed to run it.

## Status

| Stage | What it adds | State |
|---|---|---|
| 1. Reference | the whole model in NumPy, checked against PyTorch | done |
| 2. C++ | the same engine on the CPU, with its own matrix multiply | done |
| 3. CUDA | every operation as a GPU kernel, KV cache in GPU memory | done |
| 4. Faster CUDA | better kernels, bfloat16 and INT8 weights, one launch per token | done |
| 5. Comparison | against PyTorch on the same GPU, and against the limit of the memory | done |
| 6. Many users | answers up to 128 users at once, new ones join while others are being answered | done |
| 7. Guessing ahead | a small model guesses tokens, a 12 times larger one checks them together | done |
| 8. The lost time | a profiler and a clock inside the kernel show what to fix, 24% faster | done |

## Results

![Writing speed of each version and of PyTorch on a Tesla T4](docs/speed.svg)

On the same Tesla T4, this engine writes **1.9 times as fast as PyTorch's compiled mode** with 16-bit weights, and 2.5 times as fast with INT8 weights. Without compiling, PyTorch writes 27 tokens per second with 16-bit weights. [What this comparison does and does not show](docs/05-against-pytorch.md)

**Many users at once:** with 128 users, the same T4 writes 3,147 tokens per second in total, almost 9 times as many as the same program answering them one by one, and about 5 times as many as the fastest version for one user. Every answer stays the same. [How it works](docs/06-many-users-at-once.md)

![Tokens per second for all users together](docs/users.svg)

**Guessing ahead:** SmolLM2-1.7B writes 113 tokens per second, which is 80% of what the memory allows. When the small model guesses for it, it writes 10 to 15% faster, and 38 to 48% faster if the answer repeats much of the question. The answers stay the same. [How it works](docs/07-guessing-ahead.md)

One user, small model:

| Tokens per second | Reading a prompt | Writing |
|---|---|---|
| NumPy, 4 cores | 388 | 22 |
| C++ plain, 1 core | 14 | 4.8 |
| C++ with SIMD, tiles, bfloat16 weights, 4 cores | 397 | 53 |
| CUDA, weights stored by rows | 273 | 33 |
| CUDA, weights stored by columns | 2,141 | 122 |
| CUDA with faster kernels, bfloat16 weights, one launch per token | 11,839 | 495 |
| **The same with INT8 weights** | **11,338** | **650** |
| PyTorch 2.14, float16 | 6,517 | 27 |
| PyTorch 2.14, float16, compiled for writing | | 257 |

SmolLM2-135M, median of 3 runs. CPU: a cloud machine with 4 cores of an Intel Xeon at 2.1 GHz. GPU: Tesla T4 in Google Colab.

- [What each CPU step brings, and why memory sets the limit](docs/02-the-cpp-engine.md)
- [Why the order of the weights matters so much on a GPU](docs/03-the-first-cuda-version.md#rows-or-columns)
- [Where the rest of the time went, and how I found it](docs/08-finding-the-lost-time.md)
- [How the fast version got 4 times faster](docs/04-the-fast-cuda-version.md), and what INT8 costs: perplexity 16.16 instead of 16.11

## Run it

```bash
pip install -r requirements.txt
python tools/download_model.py                                      # about 270 MB
python generate.py "What is gravity?"                               # NumPy

make cpu                                                            # needs a C++ compiler
python tools/export_model.py models/SmolLM2-135M-Instruct
python generate.py "What is gravity?" --engine cpp                  # C++
python benchmark.py                                                 # about a minute
```

**On a free GPU:** open [notebooks/colab.ipynb](https://colab.research.google.com/github/anshumann7773/cuda-llm-engine/blob/main/notebooks/colab.ipynb) in Colab, choose a T4 runtime, then *Runtime > Run all*. On your own NVIDIA GPU, use `make cuda` and `--engine cuda` or `--engine cuda-fast`.

![The C++ engine answers a question on 4 CPU cores](docs/answer.png)

`python -m pytest` checks everything and needs no download.

## How it is tested

- Each function in `engine/ops.py` is checked against numbers worked out by hand.
- The whole engine is checked against PyTorch's answers for a tiny model with random weights, which is included in `tests/data`.
- Reading a text in one go and token by token has to give the same scores, which tests the KV cache.
- Every version of the C++ and CUDA engines has to match PyTorch's answers too.
- With many users at once, everyone has to get the same answer as when asking alone.
- Wrong guesses may never change an answer, so one test guesses with a model whose weights are scrambled.
- The CUDA kernels also run without a GPU, using a small stand-in for CUDA ([tests/fake_cuda](tests/fake_cuda/cuda_runtime.h)), with their threads in both orders.

## Project layout

```
engine/ops.py        softmax, RMSNorm and RoPE
engine/model.py      attention, feed-forward, KV cache
engine/weights.py    reads the model file without any library
src/engine_cpu.cpp   the model in C++
src/engine_cuda.cu   the model on the GPU
src/kernels.h        the GPU kernels
src/engine_cuda_fast.cu, fast_engine.h, kernels_fast.h, kernel_token.h, weight_formats.h
                     the fast version
src/server_cuda.cu, scheduler.h
                     many users at once
src/speculate_cuda.cu, speculative.h
                     guesses tokens ahead and checks them together
src/bandwidth_*, barrier_cuda.cu
                     measure the memory and the barrier
src/matmul.h         three versions of the matrix multiply
src/simd.h           vectors of floats and bfloat16
src/model_file.h     loads model.bin
src/cli.h            command line and writing loop
generate.py          ask the model a question
benchmark.py         measures every version
benchmark_server.py  measures many users at once
benchmark_speculative.py
                     measures speculative decoding
benchmark_pytorch.py measures PyTorch in the same way
docs/                explanations in simple words, with questions
tests/  tools/  results/  notebooks/
```

I built this project with the help of an AI coding assistant.
