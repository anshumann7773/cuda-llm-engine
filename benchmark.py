"""Measures every version of the engine and writes results/benchmark_cpu.json.

    make cpu && python tools/export_model.py models/SmolLM2-135M-Instruct
    python benchmark.py
"""
import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import time
from pathlib import Path

PROMPT = [5 + 37 * i for i in range(256)]       # any 256 tokens do, only the speed matters
COUNT = 24

# name, matrix multiply, weights, use all cores
VERSIONS = [
    ("C++ plain", "plain", "f32", False),
    ("+ SIMD", "simd", "f32", False),
    ("+ tiles", "tiled", "f32", False),
    ("+ all cores", "tiled", "f32", True),
    ("+ bfloat16 weights", "tiled", "bf16", True),
]


def cpu_name():
    if platform.system() == "Darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return re.search(r"model name\s*: (.*)", Path("/proc/cpuinfo").read_text())[1]


def run_cpp(model, matmul, weights, threads):
    result = subprocess.run(
        ["build/engine_cpu", model, "--prompt", ",".join(map(str, PROMPT)), "--count", str(COUNT),
         "--ignore-eos", "1", "--matmul", matmul, "--weights", weights],
        env={**os.environ, "OMP_NUM_THREADS": str(threads)}, check=True, capture_output=True, text=True)
    return [float(x) for x in re.findall(r"([\d.]+) tokens per second", result.stderr)]


def run_numpy(folder):
    from engine.model import Model
    model = Model(folder, max_tokens=len(PROMPT) + COUNT)
    start = time.perf_counter()
    token = int(model.forward(PROMPT)[-1].argmax())
    middle = time.perf_counter()
    for _ in range(COUNT):
        token = int(model.forward([token])[-1].argmax())
    return len(PROMPT) / (middle - start), COUNT / (time.perf_counter() - middle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/SmolLM2-135M-Instruct")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    binary, cores = Path(args.model, "model.bin"), os.cpu_count()

    jobs = {"NumPy": lambda: run_numpy(args.model)}
    for name, matmul, weights, parallel in VERSIONS:
        jobs[name] = lambda m=matmul, w=weights, t=cores if parallel else 1: run_cpp(binary, m, w, t)

    # Go through all versions, then start over. A slow moment of the computer
    # then hits every version and not just one.
    speeds = {name: [] for name in jobs}
    bandwidth = []
    for _ in range(args.runs):
        for name, job in jobs.items():
            speeds[name].append(job())
        bandwidth.append(float(subprocess.check_output(["build/bandwidth_cpu"], text=True)))

    result = {"cpu": cpu_name(), "cores": cores, "runs": args.runs,
              "memory_gb_per_s": statistics.median(bandwidth),
              "model_gb_bf16": round(binary.stat().st_size / 1e9, 3), "tokens_per_second": {}}
    print(f"{result['cpu']}, {cores} cores, memory {result['memory_gb_per_s']:.1f} GB/s")
    print(f"{'':20}{'reading':>10}{'writing':>10}   tokens per second")
    for name, runs in speeds.items():
        reading, writing = (round(statistics.median(column), 1) for column in zip(*runs))
        result["tokens_per_second"][name] = {"reading": reading, "writing": writing}
        print(f"{name:20}{reading:10.1f}{writing:10.1f}")
    Path("results").mkdir(exist_ok=True)
    Path("results/benchmark_cpu.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
