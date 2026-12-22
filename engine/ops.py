"""The three small functions that the rest of the model is built on.

Each one comes back later as a CUDA kernel, so it is worth knowing them well.
docs/01-how-a-language-model-runs.md explains all three with worked examples.
"""
import numpy as np


def softmax(scores):
    """Turn the last axis of `scores` into probabilities that add up to 1.

    p[i] = exp(scores[i]) / sum over j of exp(scores[j])

    exp(1000) is too big for a float. Subtracting the largest score first
    does not change the result and keeps every exponent at or below 0.
    """
    exps = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exps / exps.sum(axis=-1, keepdims=True)


def rms_norm(x, weight, eps):
    """Scale every vector in `x` to a typical size of 1, then multiply by `weight`.

    y = x / sqrt(mean(x * x) + eps) * weight

    x:      (..., dim)   the mean is taken over the last axis
    weight: (dim,)       learned during training
    """
    mean_square = (x * x).mean(axis=-1, keepdims=True)
    return x / np.sqrt(mean_square + eps) * weight


def apply_rope(x, cos, sin):
    """Rotate pairs of numbers in `x` by an angle that depends on the position.

    x:        (heads, tokens, head_dim)
    cos, sin: (tokens, head_dim / 2)   one angle per token and pair

    Pair i is made of a = x[..., i] and b = x[..., i + head_dim / 2]:

    new a = a * cos - b * sin
    new b = b * cos + a * sin
    """
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)
