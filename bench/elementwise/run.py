"""Elementwise expressions on the GPU, each one generated kernel, timed on two model widths.

python bench/elementwise/run.py [--rows M] [--reps N] [--cpu]

bench/elementwise/elementwise.nls evaluates four expressions on [M, w] f32 tensors for w = 1,024 and 4,096, a model
width and its feed-forward width, with M = 32,768 rows by default. Each
expression is one kernel (docs/decisions/0017-gpu-elementwise.md); the table gives milliseconds per evaluation (best
of 5 rounds) and the memory bandwidth that implies, counting each operand read once and the result written once,
which is all a fused kernel moves. Elementwise work is limited by memory, so that figure against the GPU's peak is
the measure; the same chain run one operation at a time would move about three times as much per operation. --cpu
also times the CPU, one operation at a time, for comparison. On a machine without a GPU it says so and records
nothing; numbers belong in docs/performance.md only from a real GPU, with its name.
"""

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from neuralese.compiler import build  # noqa: E402

# bytes moved per element of the result, in f32: operands read once, the result written once
TRAFFIC = {
    "residual": lambda m, w: 3 * m * w * 4,
    "swiglu": lambda m, w: 3 * m * w * 4,
    "rmsnorm-apply": lambda m, w: 2 * m * w * 4 + (m + w) * 4,
    "relu6-chain": lambda m, w: 3 * m * w * 4,
}


def one(exe, m, w, reps, *extra):
    r = subprocess.run([exe, str(m), str(w), str(reps), *extra], capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        raise SystemExit(f"[{m}, {w}]: the program failed\n{r.stderr}")
    out = {}
    for line in r.stdout.splitlines():
        name, *vals = line.split()
        out[name] = vals
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=32768)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    path = os.path.join(HERE, "elementwise.nls")
    exe = build(open(path, encoding="utf-8").read(), path=path, compiler="auto")
    first = one(exe, 4, 4, 1)
    if "no-gpu" in first:
        print("No GPU here (" + " ".join(first["no-gpu"]) + "), so nothing was measured.")
        return 2
    head = "| expression | shape | GPU ms | GB/s |"
    rule = "|---|---|---|---|"
    if args.cpu:
        head += " CPU ms | GPU speed-up |"
        rule += "---|---|"
    print(head)
    print(rule)
    for w in (1024, 4096):
        gpu = one(exe, args.rows, w, args.reps)
        cpu = one(exe, args.rows, w, max(1, args.reps // 10), "cpu") if args.cpu else {}
        for name, (ms, total) in gpu.items():
            t = float(ms)
            row = f"| {name} | {args.rows} x {w} | {t:.3f} | {TRAFFIC[name](args.rows, w) / t / 1e6:.0f} |"
            if args.cpu:
                c = float(cpu[name][0])
                if abs(float(cpu[name][1]) - float(total)) > 1e-3 * max(1.0, abs(float(total))):
                    raise SystemExit(f"{name}: the GPU and the CPU disagree ({total} and {cpu[name][1]})")
                row += f" {c:.3f} | {c / t:.1f}x |"
            print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
