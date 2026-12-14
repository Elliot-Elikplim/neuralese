"""Tensor operations in Neuralese against NumPy on the same machine.

python bench/tensors/run.py [--processes 5] [--runs 7]

Each operation runs in several fresh processes for each side, alternating between the sides, and each process times
several runs after one run that is not counted. The table shows the median of all runs and, in brackets, the lowest
and highest of the per-process medians, which is how much the result moves from one run of the benchmark to the
next. Matrix products also show GFLOP/s (2 n^3 floating-point operations per n x n product) from the median.
Both sides use every CPU for matrix products (Neuralese's worker threads, NumPy's OpenBLAS threads); the other
operations run on one thread on both sides.
"""

import argparse
import os
import platform
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from neuralese.compiler import build  # noqa: E402

CASES = [
    ("matmul_f32", 256),
    ("matmul_f32", 1024),
    ("matmul_f32", 2048),
    ("matmul_f64", 256),
    ("matmul_f64", 1024),
    ("matmul_f64", 2048),
    ("matmul_i64", 256),
    ("batched_f32", 0),
    ("add_f32", 10_000_000),
    ("mul_add_f32", 10_000_000),
    ("exp_f32", 10_000_000),
    ("sum_f32", 10_000_000),
    ("sum_axis_f32", 10_000_000),
    ("transpose_copy_f32", 16_000_000),
]


def times(cmd, op, n, runs):
    out = subprocess.run([*cmd, op, str(n), str(runs)], capture_output=True, text=True, check=True).stdout
    return [float(x) for x in out.split()[:runs]]


def describe(per_process):
    every = [t for ts in per_process for t in ts]
    meds = [statistics.median(ts) for ts in per_process]
    return statistics.median(every), min(meds), max(meds)


def flops(op, n):
    if op.startswith("matmul"):
        return 2 * n**3
    if op == "batched_f32":
        return 64 * 2 * 128**3
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=5)
    ap.add_argument("--runs", type=int, default=7)
    a = ap.parse_args()
    path = os.path.join(HERE, "bench.nls")
    sides = {
        "Neuralese": [build(open(path, encoding="utf-8").read(), path=path)],
        "NumPy": [sys.executable, os.path.join(HERE, "bench.py")],
    }
    import numpy

    print(f"{platform.processor() or platform.machine()}, {os.cpu_count()} CPUs, NumPy {numpy.__version__}")
    print(f"{'operation':22s} {'size':>9s}  " + "  ".join(f"{s + ' ms':>30s}" for s in sides))
    for op, n in CASES:
        got = {s: [] for s in sides}
        for _ in range(a.processes):
            for s, cmd in sides.items():
                got[s].append(times(cmd, op, n, a.runs))
        cells = []
        for s in sides:
            med, lo, hi = describe(got[s])
            f = flops(op, n)
            rate = f" {f / med / 1e6:5.0f} GF/s" if f else " " * 11
            cells.append(f"{med:8.2f} [{lo:7.2f}-{hi:7.2f}]{rate}")
        size = f"{n}x{n}" if op.startswith("matmul") else "64x128^2" if op == "batched_f32" else f"{n:,}"
        print(f"{op:22s} {size:>9s}  " + "  ".join(cells))


if __name__ == "__main__":
    main()
