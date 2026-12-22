"""How much worse does the model predict text with INT8 weights?

    python tools/check_int8.py [text file] [--model FOLDER]

Prints the perplexity: roughly, between how many words the model hesitates. Lower is
better. Uses the NumPy engine, so it needs no GPU.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine.model import Model

PIECE = 1024        # tokens per piece of text


def predict(model, tokens):
    """Returns the surprise at every token and the model's own first choice."""
    surprise, choice = [], []
    for start in range(0, len(tokens), PIECE):
        piece = tokens[start:start + PIECE]
        model.reset()
        scores = model.forward(piece)[:-1].astype(np.float64)
        scores -= scores.max(axis=-1, keepdims=True)
        correct = scores[np.arange(len(piece) - 1), piece[1:]]
        surprise.append(np.log(np.exp(scores).sum(axis=-1)) - correct)
        choice.append(scores.argmax(axis=-1))
    return np.concatenate(surprise), np.concatenate(choice)


def round_to_int8(weights):
    """The same rounding as Int8 in src/weight_formats.h: one scale per row."""
    if weights.ndim == 1:
        return weights
    scale = np.abs(weights).max(axis=1, keepdims=True) / 127
    scale[scale == 0] = 1
    return np.round(weights / scale) * scale


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text", nargs="?", default=ROOT / "docs" / "01-how-a-language-model-runs.md")
    parser.add_argument("--model", default=ROOT / "models" / "SmolLM2-135M-Instruct")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(Path(args.model, "tokenizer.json"))).compile()
    tokens = tokenizer.encode(Path(args.text).read_text()).ids
    model = Model(args.model, max_tokens=PIECE)
    before, first_choice = predict(model, tokens)
    model.weights = {name: round_to_int8(w) for name, w in model.weights.items()}
    after, new_choice = predict(model, tokens)

    print(f"{len(tokens)} tokens")
    print(f"perplexity with the original weights: {np.exp(before.mean()):.2f}")
    print(f"perplexity with INT8 weights:         {np.exp(after.mean()):.2f}")
    print(f"same first choice:                    {(first_choice == new_choice).mean():.1%}")


if __name__ == "__main__":
    main()
