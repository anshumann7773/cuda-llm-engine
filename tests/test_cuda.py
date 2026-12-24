"""Checks the CUDA engine against PyTorch's answers.

"fake" runs the real kernels on the CPU, so it needs no GPU. Only the launch syntax
kernel<<<blocks, threads>>>(...) is rewritten, because an ordinary compiler does not
know it. See tests/fake_cuda/cuda_runtime.h for what this can and cannot find.
"gpu" is the program made by 'make cuda'.
"""
import functools
import os
import platform
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from engine.model import Model
from tools.export_model import export

ROOT = Path(__file__).resolve().parent.parent


# program: the options for every version of it
VERSIONS = {
    "engine_cuda": ["--layout rows", "--layout columns"],
    "engine_cuda_fast": [f"--weights {w} --launches {k}" for w in ("f32", "bf16", "int8") for k in ("many", "one")],
}
CASES = [(kind, name, options) for kind in ("fake", "gpu")
         for name, versions in VERSIONS.items() for options in versions]


@functools.cache
def build_fake(name):
    folder = Path(tempfile.mkdtemp())
    for source in (f"{name}.cu", "fast_engine.h", "speculative.h"):      # the files that launch kernels
        code = re.sub(r"(\w+(?:<[\w, ]+>)?)<<<(.+?), (\w+)>>>\(", r"fake::launch(\2, \3, \1, ",
                      (ROOT / "src" / source).read_text())
        assert "<<<" not in code
        (folder / source.replace(".cu", ".cpp")).write_text(code)
    # Ubuntu's extra checks (_FORTIFY_SOURCE) do not allow the jumps between threads.
    subprocess.run(["g++", "-O2", "-U_FORTIFY_SOURCE", "-std=c++17", "-fopenmp", f"-I{ROOT}/tests/fake_cuda", f"-I{ROOT}/src",
                    folder / f"{name}.cpp", "-o", folder / name], check=True)
    return folder / name


def find_program(kind, name):
    if kind == "fake":
        if platform.system() != "Linux":
            pytest.skip("the stand-in for CUDA is only tested on Linux")
        return build_fake(name)
    if not (ROOT / "build" / name).exists():
        pytest.skip("needs an NVIDIA GPU and 'make cuda'")
    return ROOT / "build" / name


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return export(ROOT / "tests" / "data", tmp_path_factory.mktemp("model") / "model.bin")


def int8_scores(tokens):
    """The scores of the NumPy engine after rounding its weights to INT8 in the same way."""
    model = Model(ROOT / "tests" / "data", max_tokens=len(tokens))
    for name, w in model.weights.items():
        if w.ndim == 2:
            scale = np.abs(w).max(axis=1, keepdims=True) / 127
            model.weights[name] = np.round(w / scale) * scale
    return model.forward(tokens)


@pytest.mark.parametrize("chunk", [0, 1, 7])       # all at once, one by one, in pieces
@pytest.mark.parametrize("kind,name,options", CASES)
def test_same_scores_as_the_reference(model, tmp_path, kind, name, options, chunk):
    program = find_program(kind, name)
    data = np.load(ROOT / "tests" / "data" / "expected.npz")
    tokens = data["tokens"]
    expected = int8_scores(tokens) if "int8" in options else data["logits"]      # else PyTorch's

    def scores(**env):
        subprocess.run([program, model, "--prompt", ",".join(map(str, tokens)), "--count", "0",
                        "--scores", tmp_path / "scores", "--chunk", str(chunk), *options.split()],
                       check=True, env={**os.environ, **env})
        return np.fromfile(tmp_path / "scores", np.float32).reshape(expected.shape)

    result = scores()
    np.testing.assert_allclose(result, expected, atol=2e-4)
    if kind == "fake":                  # the stand-in can run all threads backwards
        np.testing.assert_array_equal(result, scores(FAKE_CUDA_REVERSE="1"),
                                      "the result depends on the thread order")
    if kind == "fake" and "--launches one" in options:      # enough to split the attention heads
        np.testing.assert_allclose(scores(FAKE_CUDA_PROCESSORS="26"), expected, atol=2e-4)
