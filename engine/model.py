"""The reference engine: a Llama-style language model in plain NumPy.

It is slow and easy to read. The C++ and CUDA versions have to give the same
numbers as this one.
"""
import numpy as np

from engine.ops import apply_rope, rms_norm, softmax
from engine.weights import load_config, load_weights


class Model:
    def __init__(self, folder, max_tokens=2048):
        self.config = c = load_config(folder)
        self.weights = load_weights(folder)
        self.max_tokens = max_tokens

        # The rotation angle for every position and pair of numbers.
        speeds = c.rope_theta ** (-np.arange(0, c.head_dim, 2) / c.head_dim)
        angles = np.outer(np.arange(max_tokens), speeds)
        self.cos = np.cos(angles).astype(np.float32)
        self.sin = np.sin(angles).astype(np.float32)

        # The KV cache keeps the keys and values of all earlier tokens.
        shape = (c.layers, c.kv_heads, max_tokens, c.head_dim)
        self.cached_keys = np.zeros(shape, np.float32)
        self.cached_values = np.zeros(shape, np.float32)
        self.length = 0

    def reset(self):
        self.length = 0

    def forward(self, tokens):
        """Read new tokens. Returns one row of scores for the next token per input token."""
        c, w = self.config, self.weights
        if self.length + len(tokens) > self.max_tokens:
            raise ValueError(f"the text is longer than {self.max_tokens} tokens")

        x = w["model.embed_tokens.weight"][np.asarray(tokens)]
        for layer in range(c.layers):
            name = f"model.layers.{layer}."
            x = x + self._attention(layer, self._norm(x, name + "input_layernorm"))
            x = x + self._feed_forward(name, self._norm(x, name + "post_attention_layernorm"))
        self.length += len(tokens)

        x = self._norm(x, "model.norm")
        # Small models reuse the embedding table to turn vectors back into scores.
        output = w.get("lm_head.weight", w["model.embed_tokens.weight"])
        return x @ output.T

    def _norm(self, x, name):
        return rms_norm(x, self.weights[name + ".weight"], self.config.norm_eps)

    def _attention(self, layer, x):
        c = self.config
        start, end = self.length, self.length + len(x)
        name = f"model.layers.{layer}.self_attn."

        def project(kind, heads):       # (tokens, dim) -> (heads, tokens, head_dim)
            y = x @ self.weights[f"{name}{kind}_proj.weight"].T
            return y.reshape(len(x), heads, c.head_dim).transpose(1, 0, 2)

        cos, sin = self.cos[start:end], self.sin[start:end]
        queries = apply_rope(project("q", c.heads), cos, sin)
        self.cached_keys[layer, :, start:end] = apply_rope(project("k", c.kv_heads), cos, sin)
        self.cached_values[layer, :, start:end] = project("v", c.kv_heads)

        # Several query heads share one key/value head.
        sharing = c.heads // c.kv_heads
        keys = self.cached_keys[layer, :, :end].repeat(sharing, axis=0)
        values = self.cached_values[layer, :, :end].repeat(sharing, axis=0)

        scores = queries @ keys.transpose(0, 2, 1) / np.float32(np.sqrt(c.head_dim))
        # A token may look at itself and at earlier tokens, never at later ones.
        later = np.arange(end)[None, :] > np.arange(start, end)[:, None]
        scores[:, later] = -np.inf
        mixed = softmax(scores) @ values

        mixed = mixed.transpose(1, 0, 2).reshape(len(x), c.dim)
        return mixed @ self.weights[name + "o_proj.weight"].T

    def _feed_forward(self, name, x):
        gate, up, down = (self.weights[f"{name}mlp.{part}_proj.weight"].T
                          for part in ("gate", "up", "down"))
        g = x @ gate
        silu = g / (1 + np.exp(-g))
        return (silu * (x @ up)) @ down
