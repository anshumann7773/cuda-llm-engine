"""Checks the CUDA engine against PyTorch's answers.

"fake" runs the real kernels on the CPU, so it needs no GPU. Only the launch syntax
kernel<<<blocks, threads>>>(...) is rewritten, because an ordinary compiler does not
know it. See tests/fake_cuda/cuda_runtime.h for what this can and cannot find.
"gpu" is the program made by 'make cuda'.
"""
import os
import platform
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tools.export_model import export

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module", params=["fake", "gpu"])
def program(request, tmp_path_factory):
    if request.param == "gpu":
        if not (ROOT / "build" / "engine_cuda").exists():
            pytest.skip("needs an NVIDIA GPU and 'make cuda'")
        return ROOT / "build" / "engine_cuda"
    if platform.system() != "Linux":
        pytest.skip("the stand-in for CUDA is only tested on Linux")
    folder = tmp_path_factory.mktemp("fake")
    code, launches = re.subn(r"(\w+)<<<(.+?), (\w+)>>>\(", r"fake::launch(\2, \3, \1, ",
                             (ROOT / "src" / "engine_cuda.cu").read_text())
    assert launches == code.count("fake::launch(") > 0 and "<<<" not in code
    (folder / "engine.cpp").write_text(code)
    subprocess.run(["g++", "-O2", "-std=c++17", f"-I{ROOT}/tests/fake_cuda", f"-I{ROOT}/src",
                    folder / "engine.cpp", "-o", folder / "engine"], check=True)
    return folder / "engine"


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return export(ROOT / "tests" / "data", tmp_path_factory.mktemp("model") / "model.bin")


def scores(program, model, tokens, path, layout, chunk, **env):
    subprocess.run([program, model, "--prompt", ",".join(map(str, tokens)), "--count", "0",
                    "--scores", path, "--layout", layout, "--chunk", str(chunk)],
                   check=True, env={**os.environ, **env})
    return np.fromfile(path, np.float32).reshape(len(tokens), -1)


@pytest.mark.parametrize("chunk", [0, 1, 7])       # all at once, one by one, in pieces
@pytest.mark.parametrize("layout", ["rows", "columns"])
def test_same_scores_as_pytorch(program, model, tmp_path, layout, chunk):
    expected = np.load(ROOT / "tests" / "data" / "expected.npz")
    result = scores(program, model, expected["tokens"], tmp_path / "a", layout, chunk)
    np.testing.assert_allclose(result, expected["logits"], atol=1e-4)

    if program.name == "engine":        # the stand-in can run all threads backwards
        reverse = scores(program, model, expected["tokens"], tmp_path / "b", layout, chunk,
                         FAKE_CUDA_REVERSE="1")
        np.testing.assert_array_equal(result, reverse, "the result depends on the thread order")
