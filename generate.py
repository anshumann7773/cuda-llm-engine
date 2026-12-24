"""Ask the model a question:  python generate.py "What is gravity?" """
import argparse
import subprocess
import time
from pathlib import Path

from tokenizers import Tokenizer

from engine.model import Model

ROOT = Path(__file__).resolve().parent
CHAT = "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def generate(model, tokens, count):
    """Yields up to `count` new tokens, always the one with the highest score."""
    for _ in range(count):
        token = int(model.forward(tokens)[-1].argmax())
        if token in model.config.eos_ids:
            return
        yield token
        tokens = [token]        # the cache remembers everything before it


def generate_with(program, model, tokens, count):
    """The same with a compiled engine, which prints one token number per line."""
    command = [program, model, "--prompt", ",".join(map(str, tokens)),
               "--count", str(count)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True) as process:
        for line in process.stdout:
            yield int(line)
        messages = process.stderr.read()
    if process.returncode:
        raise RuntimeError(messages.strip())


def pieces(tokenizer, tokens, answer):
    """Yields the text of the tokens bit by bit and adds the tokens to `answer`."""
    text = shown = ""
    for token in tokens:
        answer.append(token)
        text = tokenizer.decode(answer)
        if not text.endswith("\ufffd"):     # wait for the rest of a split character
            yield text[len(shown):]
            shown = text
    if text != shown:                       # the answer ends in the middle of a character
        yield text[len(shown):]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--engine", choices=["numpy", "cpp", "cuda", "cuda-fast"], default="numpy")
    parser.add_argument("--model", default="models/SmolLM2-135M-Instruct")
    parser.add_argument("--tokens", type=int, default=60)
    args = parser.parse_args()

    folder = Path(args.model)
    if not (folder / "model.safetensors").exists():
        parser.error(f"no model in {folder}. Run: python tools/download_model.py")
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json")).compile()
    prompt = tokenizer.encode(CHAT.format(prompt=args.prompt)).ids

    if args.engine == "numpy":
        model = Model(folder, max_tokens=len(prompt) + max(0, args.tokens))
        tokens = generate(model, prompt, args.tokens)
    else:
        target = "cpu" if args.engine == "cpp" else "cuda"
        name = {"cpp": "engine_cpu", "cuda": "engine_cuda", "cuda-fast": "engine_cuda_fast"}[args.engine]
        program = ROOT / "build" / name
        if not program.exists():
            parser.error(f"this engine is not built. Run: make {target}")
        if not (folder / "model.bin").exists():
            parser.error(f"no model.bin. Run: python tools/export_model.py {folder}")
        tokens = generate_with(program, folder / "model.bin", prompt, args.tokens)

    answer = []
    start = time.perf_counter()
    for piece in pieces(tokenizer, tokens, answer):
        print(piece, end="", flush=True)
    seconds = time.perf_counter() - start
    print(f"\n\n{len(answer)} tokens in {seconds:.1f} s, loading included")


if __name__ == "__main__":
    main()
