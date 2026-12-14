"""std.gpu's own matrix product against cuBLAS, on general shapes, square sizes and a transformer layer.

python bench/gemm/run.py [--shapes general|square|llm|all] [--reps N]

Each shape runs bench/gemm/gemm.nls twice on the same GPU: once with cuBLAS (as t.matmul uses it when it is found)
and once with NLS_CUBLAS=off, which runs std.gpu's kernels (docs/decisions/0016-own-gemm.md). Both time t.matmul
itself, so both pay the same allocation of c. The table gives milliseconds per product (best of 5 rounds), TFLOP/s,
ours as a percentage of cuBLAS, and how far apart the two results' sums are. On a machine without a GPU it says so
and records nothing; numbers belong in docs/performance.md only from a real GPU, with its name.

The llm shapes are one layer of a 7B-parameter transformer (model width 4,096, feed-forward 11,008, vocabulary
32,000) on 4,096 tokens. They are f32 here; bf16 and FP8 products have their own tensor-core kernels.
"""

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from neuralese.compiler import build  # noqa: E402

# name, batch, m, k, n
LLM = [
    ("qkv projection", 1, 4096, 4096, 12288),
    ("attention out", 1, 4096, 4096, 4096),
    ("FFN up (gate and up)", 1, 4096, 4096, 22016),
    ("FFN down", 1, 4096, 11008, 4096),
    ("vocabulary head", 1, 4096, 4096, 32000),
]
SQUARE = [(f"{s} cubed", 1, s, s, s) for s in (512, 1024, 2048, 4096, 8192)]
# The kinds of products general programs run, so tuning is judged on all of them and not one model's shapes.
GENERAL = [
    ("square, ragged", 1, 1000, 1000, 1000),
    ("square, odd", 1, 2047, 2049, 2051),
    ("tall and skinny", 1, 65536, 1024, 64),
    ("short and wide", 1, 64, 1024, 65536),
    ("small k", 1, 8192, 16, 8192),
    ("large k", 1, 512, 65536, 512),
    ("matrix-vector", 1, 8192, 8192, 1),
    ("vector-matrix", 1, 1, 8192, 8192),
    ("batched small", 4096, 32, 32, 32),
    ("batched medium", 64, 256, 256, 256),
    ("linear layer", 1, 4096, 4096, 11008),
    ("attention scores", 32, 2048, 128, 2048),
]
SETS = {"general": GENERAL, "square": SQUARE, "llm": LLM}


def one(exe, shape, reps, **env):
    _, batch, m, k, n = shape
    r = subprocess.run(
        [exe, str(batch), str(m), str(k), str(n), str(reps)],
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        timeout=1800,
    )
    if r.returncode != 0:
        raise SystemExit(f"{shape[0]}: the program failed\n{r.stderr}")
    return dict(line.split(None, 1) for line in r.stdout.splitlines())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shapes", choices=[*SETS, "all"], default="general")
    p.add_argument("--reps", type=int, default=10)
    args = p.parse_args()
    path = os.path.join(HERE, "gemm.nls")
    exe = build(open(path, encoding="utf-8").read(), path=path, compiler="auto")
    shapes = [s for v in SETS.values() for s in v] if args.shapes == "all" else SETS[args.shapes]
    first = one(exe, shapes[0], 1)
    if "no-gpu" in first:
        print("No GPU here (" + first["no-gpu"] + "), so nothing was measured.")
        return 2
    print(
        "| product | batch x m x k x n | cuBLAS ms | ours ms | cuBLAS TFLOP/s | ours TFLOP/s | ours / cuBLAS | sums apart |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for shape in shapes:
        name, batch, m, k, n = shape
        lib = one(exe, shape, args.reps)
        own = one(exe, shape, args.reps, NLS_CUBLAS="off")
        if lib["library"] != "cuBLAS":
            raise SystemExit(
                "cuBLAS was not found, so there is nothing to compare with (gpu.libraries() says where it looks)"
            )
        flop = 2.0 * batch * m * k * n
        tl, to = float(lib["ms"]), float(own["ms"])
        apart = abs(float(lib["sum"]) - float(own["sum"])) / max(1.0, float(lib["sumsq"]) ** 0.5)
        print(
            f"| {name} | {batch} x {m} x {k} x {n} | {tl:.3f} | {to:.3f} | {flop / tl / 1e9:.1f} | "
            f"{flop / to / 1e9:.1f} | {100 * tl / to:.0f}% | {apart:.1e} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
