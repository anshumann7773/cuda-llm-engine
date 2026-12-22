"""Ask the model a question:  python generate.py "What is gravity?" """
import argparse
import time
from pathlib import Path

from tokenizers import Tokenizer

from engine.model import Model

CHAT = "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def generate(model, tokens, count):
    """Yields up to `count` new tokens, always the one with the highest score."""
    for _ in range(count):
        token = int(model.forward(tokens)[-1].argmax())
        if token in model.config.eos_ids:
            return
        yield token
        tokens = [token]        # the cache remembers everything before it


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--model", default="models/SmolLM2-135M-Instruct")
    parser.add_argument("--tokens", type=int, default=60)
    args = parser.parse_args()

    if not Path(args.model, "model.safetensors").exists():
        parser.error(f"no model in {args.model}. Run: python tools/download_model.py")
    tokenizer = Tokenizer.from_file(str(Path(args.model, "tokenizer.json")))
    model = Model(args.model)

    prompt = tokenizer.encode(CHAT.format(prompt=args.prompt)).ids
    answer, shown = [], ""
    start = time.perf_counter()
    for token in generate(model, prompt, args.tokens):
        answer.append(token)
        text = tokenizer.decode(answer)
        if not text.endswith("\ufffd"):     # wait for the rest of a split character
            print(text[len(shown):], end="", flush=True)
            shown = text
    seconds = time.perf_counter() - start
    print(f"\n\n{len(answer)} tokens in {seconds:.1f} s, "
          f"{len(answer) / seconds:.1f} tokens per second")


if __name__ == "__main__":
    main()
