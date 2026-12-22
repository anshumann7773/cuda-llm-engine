# CUDA LLM engine

A language model engine written from scratch, on the way from readable NumPy to optimised **CUDA**. The goal is to measure and explain what makes it fast, one step at a time.

It runs [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), a family of small open models with the same design as Llama. No PyTorch is needed to run it.

## Status

| Stage | What it adds | State |
|---|---|---|
| 1. Reference | the whole model in NumPy, checked against PyTorch | in progress |
| 2. C++ | the same engine on the CPU, with its own matrix multiply | planned |
| 3. CUDA | every operation as a GPU kernel, KV cache in GPU memory | planned |
| 4. Faster CUDA | joined kernels, FP16, INT8 weights, each speedup measured | planned |
| 5. Comparison | against PyTorch on the same GPU, with a roofline for the memory limit | planned |

## Run it

```bash
pip install -r requirements.txt
python -m pytest                       # checks everything, needs no download
python tools/download_model.py         # about 270 MB
python generate.py "What is gravity?"
```

## How it is tested

- Each function in `engine/ops.py` is checked against numbers worked out by hand.
- The whole engine is checked against PyTorch's answers for a tiny model with random weights, which is included in `tests/data`.
- Reading a text in one go and token by token has to give the same scores, which tests the KV cache.

## Project layout

```
engine/ops.py        softmax, RMSNorm and RoPE
engine/model.py      attention, feed-forward, KV cache
engine/weights.py    reads the model file without any library
generate.py          ask the model a question
docs/                explanations in simple words, with questions
tests/  tools/
```
