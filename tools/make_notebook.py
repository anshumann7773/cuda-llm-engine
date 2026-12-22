"""Generates notebooks/colab.ipynb, so the notebook can be reviewed as plain text."""
import json
from pathlib import Path

REPO = "https://github.com/anshumann7773/cuda-llm-engine"

CELLS = [
    ("markdown", f"""# CUDA LLM engine: run it on a free GPU

1. Menu **Runtime > Change runtime type**, choose **T4 GPU**, save.
2. Menu **Runtime > Run all**.

Everything runs top to bottom without input, and stops with an error if a check fails.
Code and explanations: {REPO}"""),
    ("markdown", "## 1. Get the code, build it and download the model"),
    ("code", f"""%%bash
set -e
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || {{ echo "No GPU: choose a T4 GPU runtime first"; exit 1; }}
cd /content
rm -rf cuda-llm-engine
git clone -q --depth 1 {REPO}
cd cuda-llm-engine
git log -1 --format='version %h, %cd'
pip install -q -r requirements.txt
make cpu cuda
python tools/download_model.py
python tools/export_model.py models/SmolLM2-135M-Instruct"""),
    ("markdown", "## 2. Check every engine against PyTorch's answers"),
    ("code", """%%bash
set -e
cd /content/cuda-llm-engine
python -m pytest -q -k "not fake\""""),
    ("markdown", "## 3. Ask a question"),
    ("code", """%%bash
set -e
cd /content/cuda-llm-engine
python generate.py "What is gravity?" --engine cuda --tokens 100"""),
    ("markdown", """## 4. Measure the speed

*Reading* is going through a prompt of 256 tokens, *writing* is producing new ones."""),
    ("code", """%%bash
set -e
cd /content/cuda-llm-engine
python benchmark.py --engine cuda
cat results/benchmark_cuda.json"""),
    ("markdown", """## 5. Answer many users at once

128 users with questions and answers of different lengths. This takes about 10 minutes."""),
    ("code", """%%bash
set -e
cd /content/cuda-llm-engine
python benchmark_server.py"""),
    ("markdown", """## 6. Guess ahead with a larger model

Speculative decoding: SmolLM2-1.7B (a download of 3.4 GB) checks the guesses of the small model. This takes about 10 minutes."""),
    ("code", """%%bash
set -e
cd /content/cuda-llm-engine
python tools/download_model.py SmolLM2-1.7B-Instruct
python tools/export_model.py models/SmolLM2-1.7B-Instruct
python benchmark_speculative.py"""),
    ("markdown", """## 7. Compare with PyTorch

This needs an older `tokenizers` than the engine, so it comes last."""),
    ("code", """%%bash
set -e
cd /content/cuda-llm-engine
pip install -q "tokenizers<0.24"
python benchmark_pytorch.py
cat results/benchmark_pytorch.json"""),
]


def main():
    cells = []
    for number, (kind, text) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"cell-{number}", "metadata": {},
                "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell |= {"execution_count": None, "outputs": []}
        cells.append(cell)
    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    target = Path(__file__).resolve().parent.parent / "notebooks/colab.ipynb"
    target.write_text(json.dumps(notebook, indent=1) + "\n")


if __name__ == "__main__":
    main()
