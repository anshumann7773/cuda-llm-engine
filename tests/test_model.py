"""Checks the whole engine against PyTorch on a tiny model with random weights."""
from pathlib import Path

import numpy as np
import pytest

from engine.model import Model

DATA = Path(__file__).parent / "data"


@pytest.fixture
def model():
    return Model(DATA, max_tokens=32)


@pytest.fixture
def expected():
    return np.load(DATA / "expected.npz")


def test_same_scores_as_pytorch(model, expected):
    logits = model.forward(expected["tokens"])
    np.testing.assert_allclose(logits, expected["logits"], atol=1e-4)


def test_cache_gives_the_same_scores_token_by_token(model, expected):
    tokens = expected["tokens"]
    rows = [model.forward(tokens[:10])] + [model.forward([t]) for t in tokens[10:]]
    np.testing.assert_allclose(np.concatenate(rows), expected["logits"], atol=1e-4)


def test_too_long_text_is_refused(model):
    with pytest.raises(ValueError, match="longer than 32"):
        model.forward([1] * 33)
