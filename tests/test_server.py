"""Everyone has to get the same answer as if they were the only user."""
import os
import random
import subprocess

import pytest

from engine.model import Model
from test_cuda import ROOT, find_program, model      # noqa: F401 (model is a fixture)


def answer_alone(prompt, count):
    reference = Model(ROOT / "tests" / "data", max_tokens=len(prompt) + count)
    answer = [int(reference.forward(prompt)[-1].argmax())]
    while len(answer) < count:
        answer.append(int(reference.forward(answer[-1:])[-1].argmax()))
    return answer


@pytest.fixture(scope="module")
def users(tmp_path_factory):
    """12 users with prompts and answers of different lengths. Some arrive later."""
    choose = random.Random(1)
    vocab = Model(ROOT / "tests" / "data", max_tokens=1).config.vocab
    requests = [([choose.randrange(vocab) for _ in range(choose.randint(1, 15))], choose.randint(1, 12))
                for _ in range(12)]
    path = tmp_path_factory.mktemp("users") / "requests"
    path.write_text("".join(f"{0.002 * (i // 4)} {count} {','.join(map(str, prompt))}\n"
                            for i, (prompt, count) in enumerate(requests)))
    return path, [answer_alone(*r) for r in requests]


# slots, budget: one user at a time, prompts cut into pieces, more slots than users
@pytest.mark.parametrize("batching", ["continuous", "static"])
@pytest.mark.parametrize("slots,budget", [(1, 256), (3, 5), (5, 70), (16, 256)])
@pytest.mark.parametrize("kind", ["fake", "gpu"])
def test_same_answers_as_alone(model, users, kind, slots, budget, batching):      # noqa: F811
    program = find_program(kind, "server_cuda")
    path, expected = users
    for env in ({}, {"FAKE_CUDA_REVERSE": "1"}) if kind == "fake" else ({},):
        output = subprocess.run(
            [program, model, "--requests", path, "--slots", str(slots), "--budget", str(budget),
             "--batching", batching, "--weights", "f32", "--ignore-eos", "1"],
            check=True, capture_output=True, text=True, env={**os.environ, **env}).stdout
        assert [[int(t) for t in line.split(",")] for line in output.splitlines()] == expected


@pytest.mark.parametrize("kind", ["fake", "gpu"])
@pytest.mark.parametrize("line,message", [
    ("0 5 1,2,x,4", "not readable"),
    ("0 5 1,2,999", "unknown token"),
    ("0 0 1,2", "count above 0"),
    ("0 2147483647 1,2", "too long"),
])
def test_wrong_requests_are_explained(model, tmp_path, kind, line, message):      # noqa: F811
    program = find_program(kind, "server_cuda")
    (tmp_path / "requests").write_text(line + "\n")
    result = subprocess.run([program, model, "--requests", tmp_path / "requests"], capture_output=True, text=True)
    assert result.returncode == 1 and message in result.stderr
