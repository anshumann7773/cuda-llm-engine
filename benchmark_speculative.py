"""Measures speculative decoding with a large model. Writes results/benchmark_speculative.json.

    python tools/download_model.py SmolLM2-1.7B-Instruct
    python tools/export_model.py models/SmolLM2-1.7B-Instruct
    make cuda && python benchmark_speculative.py

How many guesses are right depends on the text, so there are two kinds of questions: open
ones, and ones whose answer repeats most of the question.
"""
import argparse
import json
import re
import statistics
import subprocess
from pathlib import Path

from tokenizers import Tokenizer

from benchmark import device_name
from generate import CHAT

ROOT = Path(__file__).resolve().parent
SMALL = "models/SmolLM2-135M-Instruct"
CODE = """def average(numbers):
    total = 0
    for number in numbers:
        total = total + number
    return total / len(numbers)

def largest(numbers):
    result = numbers[0]
    for number in numbers:
        if number > result:
            result = number
    return result"""
TEXT = ("The museum opens at nine in the morning and closes at six in the evening. On Mondays it stays "
        "closed. Tickets cost twelve euros, and children under ten years get in for free. The cafe on the "
        "second floor serves lunch from noon until three.")
QUESTIONS = {
    "open": ["What is gravity?", "Explain how a computer processor works.",
             "Write a short story about a lighthouse keeper.", "Give me five tips for learning a new language.",
             "Why is the sky blue?", "Describe the city of Berlin to a visitor."],
    "repeating": [f"Repeat this code and add a docstring to each function:\n{CODE}",
                  f"Rename the variable number to value in this code:\n{CODE}",
                  f"Correct the spelling in this text and return all of it:\n{TEXT}",
                  f"Repeat this text, but change the price to fifteen euros:\n{TEXT}"],
}
SETTINGS = [("none", 1), ("lookup", 4), ("lookup", 7), ("small model", 2), ("small model", 4), ("small model", 7)]


def write(model, small, prompts, draft, ahead, count):
    """Returns the answers, and (tokens, tokens per second, steps, right guesses, guesses) for each."""
    draft = small / "model.bin" if draft == "small model" else draft
    result = subprocess.run(
        [ROOT / "build/speculate_cuda", model / "model.bin", "--draft", draft, "--ahead", str(ahead), "--count",
         str(count), "--prompt", ";".join(",".join(map(str, p)) for p in prompts)],
        check=True, capture_output=True, text=True)
    pattern = r"answer: (\d+) tokens, ([\d.]+) tokens per second, (\d+) steps, (\d+) of (\d+) guesses"
    return result.stdout.splitlines(), [tuple(map(float, m)) for m in re.findall(pattern, result.stderr)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default="models/SmolLM2-1.7B-Instruct")
    parser.add_argument("--small", type=Path, default=SMALL)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=128)
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json")).compile()
    kinds = [kind for kind, questions in QUESTIONS.items() for _ in questions]
    prompts = [tokenizer.encode(CHAT.format(prompt=q)).ids for questions in QUESTIONS.values() for q in questions]
    result = {"device": device_name("cuda"), "model": args.model.name, "small_model": args.small.name,
              "runs": args.runs, "tokens": args.tokens, "settings": []}
    print(f"{result['device']}, {args.model.name}, INT8\n{'guesses':>12}{'ahead':>6}{'questions':>11}"
          f"{'tokens/s':>10}{'tokens/step':>12}{'right':>7}  same answers")
    alone = None
    for draft, ahead in SETTINGS:
        # All questions are asked several times in one start, because loading takes long.
        answers, numbers = write(args.model, args.small, prompts * args.runs, draft, ahead, args.tokens)
        alone = alone or answers[:len(prompts)]
        row = {"draft": draft, "ahead": ahead}
        for kind in QUESTIONS:
            chosen = [i for i, k in enumerate(kinds) if k == kind]
            speeds = []
            for run in range(args.runs):
                part = [numbers[run * len(prompts) + i] for i in chosen]
                speeds.append(sum(n[0] for n in part) / sum(n[0] / n[1] for n in part))
            tokens, _, steps, right, guessed = map(sum, zip(*part))
            same = sum(answers[i] == alone[i] for i in chosen)
            row[kind] = {"tokens_per_second": round(statistics.median(speeds), 1),
                         "tokens_per_step": round((tokens - len(chosen)) / steps, 2),
                         "right": round(right / guessed, 3) if guessed else None,
                         "same_answers": same, "questions": len(chosen)}
            r = row[kind]
            print(f"{draft:>12}{ahead:>6}{kind:>11}{r['tokens_per_second']:>10}{r['tokens_per_step']:>12}"
                  f"{'-' if r['right'] is None else format(r['right'], '.0%'):>7}  {same} of {len(chosen)}", flush=True)
        result["settings"].append(row)
    (ROOT / "results/benchmark_speculative.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
