"""Guesses may only change the speed, never the answer."""
import subprocess

import numpy as np
import pytest

from test_cuda import ROOT, find_program, model      # noqa: F401 (model is a fixture)
from test_server import answer_alone

COUNT = 24


@pytest.fixture(scope="module")
def prompts():
    tokens = [int(t) for t in np.load(ROOT / "tests" / "data" / "expected.npz")["tokens"]]
    texts = [tokens, tokens[:1], tokens[5:12] * 3]
    return texts, [answer_alone(t, COUNT) for t in texts]


@pytest.fixture(scope="module")
def bad_model(model, tmp_path_factory):      # noqa: F811
    """The same model with its weights in the wrong places. Nearly all its guesses are wrong."""
    data = np.frombuffer(model.read_bytes(), np.uint16).copy()
    data[32:] = np.roll(data[32:], 1)        # the first 32 numbers are the header
    path = tmp_path_factory.mktemp("bad") / "model.bin"
    path.write_bytes(data.tobytes())
    return path


@pytest.mark.parametrize("draft", ["none", "lookup", "same model"])
@pytest.mark.parametrize("kind", ["fake", "gpu"])
def test_the_shortest_text(model, kind, draft):      # noqa: F811
    program = find_program(kind, "speculate_cuda")
    result = subprocess.run([program, model, "--prompt", "5", "--count", "1", "--weights", "f32", "--ignore-eos", "1",
                             "--draft", model if draft == "same model" else draft], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert [int(result.stdout)] == answer_alone([5], 1)


@pytest.mark.parametrize("ahead", [1, 5])
@pytest.mark.parametrize("draft", ["none", "lookup", "same model", "bad model"])
@pytest.mark.parametrize("kind", ["fake", "gpu"])
def test_guesses_do_not_change_the_answer(model, bad_model, prompts, kind, draft, ahead):      # noqa: F811
    program = find_program(kind, "speculate_cuda")
    texts, expected = prompts
    draft_option = {"same model": model, "bad model": bad_model}.get(draft, draft)
    result = subprocess.run(
        [program, model, "--prompt", ";".join(",".join(map(str, t)) for t in texts), "--count", str(COUNT),
         "--weights", "f32", "--ignore-eos", "1", "--draft", draft_option, "--ahead", str(ahead)],
        check=True, capture_output=True, text=True)
    assert [[int(t) for t in line.split(",")] for line in result.stdout.splitlines()] == expected
    if draft == "same model":                # nearly every guess is right, so far fewer steps are needed
        steps = [int(line.split(" steps")[0].split()[-1]) for line in result.stderr.splitlines()]
        assert max(steps) < COUNT / (ahead + 1) * 1.5
