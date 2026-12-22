"""Measures how many users the CUDA engine can answer at once. Writes results/benchmark_server.json.

    make cuda && python benchmark_server.py

Part 1: 128 users arrive at the same moment, and the number of slots changes.
Part 2: users arrive one after the other at random moments, as on a real server.
"""
import argparse
import json
import random
import re
import statistics
import subprocess
import tempfile
from pathlib import Path

from benchmark import device_name

USERS = 128
SLOTS = {"continuous": [1, 4, 16, 64, 128], "static": [4, 16, 64]}
PER_SECOND = [5, 15, 25]                        # new users per second in part 2


def write_users(path, per_second=None):
    """Random questions of 16 to 256 tokens and answers of 16 to 256 tokens."""
    choose, arrival, lines = random.Random(1), 0.0, []
    for _ in range(USERS):
        prompt = [choose.randrange(5, 40000) for _ in range(choose.randint(16, 256))]
        lines.append(f"{arrival:.4f} {choose.randint(16, 256)} {','.join(map(str, prompt))}\n")
        if per_second:
            arrival += choose.expovariate(per_second)
    path.write_text("".join(lines))


def serve(model, users, slots, batching):
    result = subprocess.run(
        ["build/server_cuda", model, "--requests", users, "--slots", str(slots), "--batching", batching,
         "--ignore-eos", "1"], check=True, capture_output=True, text=True)
    find = lambda pattern: [float(x) for x in re.search(pattern, result.stderr).groups()]
    first, first_95 = find(r"first token after: median ([\d.]+) ms, 95% within ([\d.]+)")
    gap, gap_95 = find(r"between tokens: median ([\d.]+) ms, 95% within ([\d.]+)")
    return {"tokens_per_second": find(r"together: ([\d.]+)")[0], "first_token_ms": first,
            "first_token_ms_95": first_95, "gap_ms": gap, "gap_ms_95": gap_95}, result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="models/SmolLM2-135M-Instruct")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    model, users = Path(args.model, "model.bin"), Path(tempfile.mkdtemp(), "users")

    def measure(slots, batching):
        runs = [serve(model, users, slots, batching) for _ in range(args.runs)]
        middle = {key: statistics.median(run[key] for run, _ in runs) for key in runs[0][0]}
        return middle, runs[0][1].splitlines()      # the answers

    result = {"device": device_name("cuda"), "runs": args.runs, "users": USERS, "all_at_once": {}, "arriving": {}}
    write_users(users)
    print(f"{result['device']}, {USERS} users at the same moment\n{'slots':>6}{'tokens/s':>10}{'ms between tokens':>19}")
    alone = None
    for batching, sizes in SLOTS.items():
        result["all_at_once"][batching] = {}
        print(batching)
        for slots in sizes:
            speed, answers = measure(slots, batching)
            alone = alone or answers
            same = sum(a == b for a, b in zip(answers, alone))
            result["all_at_once"][batching][slots] = {**speed, "same_answers_as_alone": same}
            print(f"{slots:6}{speed['tokens_per_second']:10.0f}{speed['gap_ms']:19.2f}   {same} of {USERS} answers as alone",
                  flush=True)

    print("users arriving one by one, 64 slots\n  per second   first token after, median and 95%   between tokens, median and 95%")
    for per_second in PER_SECOND:
        write_users(users, per_second)
        speed, _ = measure(64, "continuous")
        result["arriving"][per_second] = speed
        print(f"{per_second:12}{speed['first_token_ms']:20.1f}{speed['first_token_ms_95']:10.1f} ms"
              f"{speed['gap_ms']:19.2f}{speed['gap_ms_95']:10.2f} ms", flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/benchmark_server.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
