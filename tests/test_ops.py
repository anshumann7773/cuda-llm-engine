"""Checks each function in engine/ops.py against small examples with known results."""
import numpy as np

from engine.ops import apply_rope, rms_norm, softmax


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-6)


# ---- softmax ----

def test_softmax_known_values():
    # exp(0) = 1 and exp(ln 3) = 3, so the shares are 1/4 and 3/4.
    close(softmax(np.array([0.0, np.log(3.0)], np.float32)), [0.25, 0.75])


def test_softmax_works_on_the_last_axis():
    result = softmax(np.array([[1, 1, 1, 1], [0, 0, 0, np.log(5.0)]], np.float32))
    close(result, [[0.25, 0.25, 0.25, 0.25], [0.125, 0.125, 0.125, 0.625]])


def test_softmax_survives_huge_scores():
    close(softmax(np.array([1000.0, 1000.0], np.float32)), [0.5, 0.5])


def test_softmax_gives_hidden_tokens_nothing():
    # Attention marks later tokens with minus infinity.
    close(softmax(np.array([2.0, 2.0, -np.inf], np.float32)), [0.5, 0.5, 0.0])


# ---- rms_norm ----

def test_rms_norm_known_values():
    # The mean of 1 and 49 is 25, and its root is 5.
    x = np.array([1.0, 7.0], np.float32)
    close(rms_norm(x, np.ones(2, np.float32), eps=0.0), [0.2, 1.4])


def test_rms_norm_treats_each_token_alone_and_uses_the_weight():
    x = np.array([[1.0, 7.0], [2.0, 2.0]], np.float32)
    weight = np.array([10.0, 100.0], np.float32)
    close(rms_norm(x, weight, eps=0.0), [[2.0, 140.0], [10.0, 100.0]])


def test_rms_norm_eps_prevents_division_by_zero():
    close(rms_norm(np.zeros(4, np.float32), np.ones(4, np.float32), eps=1e-5), np.zeros(4))


# ---- apply_rope ----

def test_rope_known_values():
    # One head, two tokens, head_dim 4. The pairs are (1, 3) and (2, 4).
    # Token 0 is not rotated. Token 1 turns by 90 degrees: (a, b) -> (-b, a).
    x = np.array([[[1, 2, 3, 4], [1, 2, 3, 4]]], np.float32)
    cos = np.array([[1, 1], [0, 0]], np.float32)
    sin = np.array([[0, 0], [1, 1]], np.float32)
    close(apply_rope(x, cos, sin), [[[1, 2, 3, 4], [-3, -4, 1, 2]]])


def test_rope_keeps_the_length_and_the_input():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 5, 8)).astype(np.float32)
    before = x.copy()
    angles = rng.normal(size=(5, 4)).astype(np.float32)
    y = apply_rope(x, np.cos(angles), np.sin(angles))
    close(np.linalg.norm(y, axis=-1), np.linalg.norm(x, axis=-1))
    np.testing.assert_array_equal(x, before)
