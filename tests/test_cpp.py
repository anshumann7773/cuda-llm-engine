"""Checks the C++ engine against PyTorch's answers, in every version of it."""
import itertools
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tools.export_model import export

ROOT = Path(__file__).resolve().parent.parent
PROGRAM = ROOT / "build" / "engine_cpu"
VERSIONS = list(itertools.product(["plain", "simd", "tiled"], ["f32", "bf16"]))

pytestmark = pytest.mark.skipif(not PROGRAM.exists(), reason="run 'make cpu' first")


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return export(ROOT / "tests" / "data", tmp_path_factory.mktemp("model") / "model.bin")


@pytest.fixture(scope="module")
def expected():
    return np.load(ROOT / "tests" / "data" / "expected.npz")


def run(model, tokens, *options):
    return subprocess.run([PROGRAM, model, "--prompt", ",".join(map(str, tokens)),
                           *map(str, options)], capture_output=True, text=True)


@pytest.mark.parametrize("chunk", [0, 1, 7])       # all at once, one by one, in pieces
@pytest.mark.parametrize("matmul,weights", VERSIONS)
def test_same_scores_as_pytorch(model, expected, tmp_path, matmul, weights, chunk):
    result = run(model, expected["tokens"], "--count", 0, "--scores", tmp_path / "scores",
                 "--matmul", matmul, "--weights", weights, "--chunk", chunk)
    assert result.returncode == 0, result.stderr
    scores = np.fromfile(tmp_path / "scores", np.float32).reshape(expected["logits"].shape)
    np.testing.assert_allclose(scores, expected["logits"], atol=1e-4)


@pytest.mark.parametrize("options,message", [
    (["--matmul", "magic"], "plain, simd or tiled"),
    (["--chunk", "two"], "not a number"),
    (["--prompt", "4294967297"], "too large"),
    (["--count", "2147483647"], "too long"),
    (["--speed", "9"], "unknown option"),
])
def test_wrong_options_are_explained(model, options, message):
    result = run(model, [1, 2], *options)
    assert result.returncode == 1 and message in result.stderr


def test_unknown_token_is_refused(model):
    assert "unknown token" in run(model, [128]).stderr


def test_other_files_are_refused(tmp_path):
    (tmp_path / "wrong").write_bytes(b"x" * 100)
    assert "not made by" in run(tmp_path / "wrong", [1]).stderr
