"""Makes tests/data: a tiny model with random weights, and PyTorch's answers for it.

Only needed to change the test data. Requires: pip install torch transformers
"""
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

FOLDER = Path(__file__).resolve().parent.parent / "tests" / "data"
CONFIG = dict(model_type="llama", hidden_size=48, num_hidden_layers=2, num_attention_heads=6,
              num_key_value_heads=2, intermediate_size=96, vocab_size=128, rms_norm_eps=1e-5,
              rope_theta=100000.0, eos_token_id=2, tie_word_embeddings=True)

torch.manual_seed(0)
settings = {k: v for k, v in CONFIG.items() if k not in ("model_type", "rope_theta")}
model = LlamaForCausalLM(LlamaConfig(
    **settings, attn_implementation="eager",
    rope_parameters={"rope_type": "default", "rope_theta": CONFIG["rope_theta"]}))
# Larger random weights than usual, so that a mistake changes the answers clearly.
with torch.no_grad():
    for name, p in model.named_parameters():
        p.copy_(torch.randn_like(p) * 0.15 + (1 if "norm" in name else 0))
        # Round to what the file can store. Only the weights: converting the whole
        # model would also round the rotation speeds and spoil the answers.
        p.copy_(p.to(torch.bfloat16))
model.eval()

tokens = torch.randint(3, CONFIG["vocab_size"], (1, 24))
with torch.no_grad():
    logits = model(tokens).logits[0]

FOLDER.mkdir(parents=True, exist_ok=True)
(FOLDER / "config.json").write_text(json.dumps(CONFIG, indent=2) + "\n")
save_file({k: v.to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()
           if k != "lm_head.weight"}, FOLDER / "model.safetensors")
np.savez(FOLDER / "expected.npz", tokens=tokens[0].numpy(), logits=logits.numpy())
