"""Measures every version of an engine and writes results/benchmark_<engine>.json.

    python tools/export_model.py models/SmolLM2-135M-Instruct
    make cpu && python benchmark.py
    make cuda && python benchmark.py --engine cuda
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

# engine: {version: (options of the program, use all CPU cores)}
VERSIONS = {
    "cpu": {
        "C++ plain": ("--matmul plain --weights f32", False),
        "+ SIMD": ("--matmul simd --weights f32", False),
        "+ tiles": ("--matmul tiled --weights f32", False),
        "+ all cores": ("--matmul tiled --weights f32", True),
        "+ bfloat16 weights": ("--matmul tiled --weights bf16", True),
    },
    "cuda": {
        "CUDA, tables by rows": ("--layout rows", True),
        "CUDA, tables by columns": ("--layout columns", True),
    },
}
COUNT = {"cpu": 24, "cuda": 128}                # tokens to write


def device_name(engine):
    if engine == "cuda":
        command = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    elif platform.system() == "Darwin":
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
    else:
        return re.search(r"model name\s*: (.*)", Path("/proc/cpuinfo").read_text())[1]
    return subprocess.check_output(command, text=True).strip()


def run_program(engine, model, options, all_cores):
    threads = os.cpu_count() if all_cores else 1
    result = subprocess.run(
        [f"build/engine_{engine}", model, "--prompt", ",".join(map(str, PROMPT)),
         "--count", str(COUNT[engine]), "--ignore-eos", "1", *options.split()],
        env={**os.environ, "OMP_NUM_THREADS": str(threads)}, check=True, capture_output=True, text=True)
    return [float(x) for x in re.findall(r"([\d.]+) tokens per second", result.stderr)]


def run_numpy(folder, count):
    from engine.model import Model
    model = Model(folder, max_tokens=len(PROMPT) + count)
    start = time.perf_counter()
    token = int(model.forward(PROMPT)[-1].argmax())
    middle = time.perf_counter()
    for _ in range(count):
        token = int(model.forward([token])[-1].argmax())
    return len(PROMPT) / (middle - start), count / (time.perf_counter() - middle)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", choices=list(VERSIONS), default="cpu")
    parser.add_argument("--model", default="models/SmolLM2-135M-Instruct")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    engine, binary = args.engine, Path(args.model, "model.bin")

    jobs = {name: lambda o=options, a=all_cores: run_program(engine, binary, o, a)
            for name, (options, all_cores) in VERSIONS[engine].items()}
    if engine == "cpu":
        jobs = {"NumPy": lambda: run_numpy(args.model, COUNT["cpu"]), **jobs}

    # Go through all versions, then start over. A slow moment of the computer
    # then hits every version and not just one.
    speeds = {name: [] for name in jobs}
    bandwidth = []
    for _ in range(args.runs):
        for name, job in jobs.items():
            speeds[name].append(job())
        bandwidth.append(float(subprocess.check_output([f"build/bandwidth_{engine}"], text=True)))

    result = {"device": device_name(engine), "cpu_cores": os.cpu_count(), "runs": args.runs,
              "memory_gb_per_s": statistics.median(bandwidth),
              "model_gb_bf16": round(binary.stat().st_size / 1e9, 3), "tokens_per_second": {}}
    print(f"{result['device']}, memory {result['memory_gb_per_s']:.1f} GB/s")
    print(f"{'':26}{'reading':>10}{'writing':>10}   tokens per second")
    for name, runs in speeds.items():
        reading, writing = (round(statistics.median(column), 1) for column in zip(*runs))
        result["tokens_per_second"][name] = {"reading": reading, "writing": writing}
        print(f"{name:26}{reading:10.1f}{writing:10.1f}")
    Path("results").mkdir(exist_ok=True)
    Path(f"results/benchmark_{engine}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
