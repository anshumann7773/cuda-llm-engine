"""Measures the same model in PyTorch, with the same prompt as benchmark.py.

    pip install torch transformers "tokenizers<0.24"
    python benchmark_pytorch.py

Runs Hugging Face's Llama code. The next token stays on the GPU, and every version
runs twice before it is measured. PyTorch has no fast INT8 mode for this in its standard
package, so compare float16 with bfloat16. Writes results/benchmark_pytorch.json.
"""
import argparse
import json
import statistics
import time
import warnings
from pathlib import Path

import torch
import transformers
from transformers import LlamaForCausalLM, StaticCache

from benchmark import COUNT, PROMPT

# name: (number format, compile the model for writing)
VERSIONS = {
    "PyTorch, float32": (torch.float32, False),
    "PyTorch, float16": (torch.float16, False),
    "PyTorch, float16, compiled": (torch.float16, True),
}


def wait(device):
    if device == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def generate(model, step, tokens, count):
    """Returns reading and writing speed in tokens per second, and the tokens."""
    device = tokens.device.type
    size = tokens.shape[1]
    cache = StaticCache(config=model.config, max_cache_len=size + count)
    wait(device)
    start = time.perf_counter()
    scores = model(tokens, past_key_values=cache, logits_to_keep=1).logits
    token = scores[:, -1:].argmax(dim=-1)
    wait(device)
    middle = time.perf_counter()
    written = []
    for _ in range(count):
        written.append(token.clone())
        scores = step(token, past_key_values=cache, logits_to_keep=1).logits
        token = scores[:, -1:].argmax(dim=-1)
    wait(device)
    end = time.perf_counter()
    return size / (middle - start), count / (end - middle), torch.cat(written, dim=1)[0].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="models/SmolLM2-135M-Instruct")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--count", type=int, default=COUNT["cuda"])
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    tokens = torch.tensor([PROMPT], device=device)

    result = {"device": name, "torch": torch.__version__, "runs": args.runs, "tokens_per_second": {}}
    warnings.filterwarnings("ignore", category=FutureWarning)   # about a renamed argument
    transformers.logging.set_verbosity_error()
    transformers.utils.logging.disable_progress_bar()
    print(f"{name}, PyTorch {torch.__version__}")
    print(f"{'':30}{'reading':>10}{'writing':>10}   tokens per second")
    for version, (dtype, compiled) in VERSIONS.items():
        model = LlamaForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
        step = torch.compile(model, mode="reduce-overhead", fullgraph=True) if compiled else model
        for _ in range(2):                                  # warm up, and compile
            generate(model, step, tokens, args.count)
        runs = [generate(model, step, tokens, args.count) for _ in range(args.runs)]
        reading, writing = (round(statistics.median(r[k] for r in runs), 1) for k in (0, 1))
        result["tokens_per_second"][version] = {"reading": reading, "writing": writing}
        print(f"{version:30}{reading:10.1f}{writing:10.1f}   first tokens {runs[0][2][:6]}")
        del model, step
    Path("results").mkdir(exist_ok=True)
    Path("results/benchmark_pytorch.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
