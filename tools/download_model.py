"""Downloads a model into models/. Without a name: SmolLM2-135M-Instruct, about 270 MB.

    python tools/download_model.py SmolLM2-1.7B-Instruct        (3.4 GB)
"""
import sys

from huggingface_hub import snapshot_download

name = sys.argv[1] if len(sys.argv) > 1 else "SmolLM2-135M-Instruct"
snapshot_download(f"HuggingFaceTB/{name}", local_dir=f"models/{name}",
                  allow_patterns=["config.json", "tokenizer.json", "model.safetensors"])
print(f"Saved in models/{name}")
