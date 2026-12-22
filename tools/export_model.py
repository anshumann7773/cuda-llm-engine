"""Writes a model folder into one simple file, model.bin, that the C++ engine can read.

    python tools/export_model.py models/SmolLM2-135M-Instruct

The file has a 64-byte header and then every weight table as bfloat16, in a fixed
order. src/model_file.h reads it.
"""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine.weights import load_config, load_weights

LAYER_TABLES = ["input_layernorm", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                "self_attn.o_proj", "post_attention_layernorm", "mlp.gate_proj", "mlp.up_proj",
                "mlp.down_proj"]


def to_bfloat16(values):
    """Keeps the upper half of each float32 and makes sure that nothing gets lost."""
    bits = np.ascontiguousarray(values).view(np.uint32)
    if (bits & 0xFFFF).any():
        raise ValueError("these weights do not fit in bfloat16")
    return (bits >> 16).astype(np.uint16)


def export(folder, path=None):
    c = load_config(folder)
    tied = not load_weights(folder, ["lm_head.weight"])
    names = ["model.embed_tokens"]
    names += [f"model.layers.{i}.{table}" for i in range(c.layers) for table in LAYER_TABLES]
    names += ["model.norm"] + ([] if tied else ["lm_head"])

    eos = (list(c.eos_ids) + [-1] * 4)[:4]
    path = Path(path or Path(folder) / "model.bin")
    with open(path, "wb") as file:
        file.write(struct.pack("<4s7i4i2f2i", b"LLM1", c.dim, c.layers, c.heads, c.kv_heads,
                               c.hidden_dim, c.vocab, tied, *eos, c.norm_eps, c.rope_theta, 0, 0))
        for name in names:                      # one at a time, because a large model fills the memory
            table = name + ".weight"
            file.write(to_bfloat16(load_weights(folder, [table])[table]).tobytes())
    return path


if __name__ == "__main__":
    print("Saved", export(sys.argv[1]))
