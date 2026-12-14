"""Timings: the same Neuralese program run by the NLZ reference interpreter and as native C, next to hand-written NumPy.
MEASURED on whatever machine runs it; the numbers in README.md say which machine.

  python bench/kernels/bench.py
"""

import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests"))  # kernel_native, the Python runner for kernel programs
sys.path.insert(0, os.environ.get("NLZ_PATH", os.path.join(HERE, "..", "..", "..", "nlz")))
import nlz  # noqa: E402

from kernel_native import build  # noqa: E402
from neuralese.kernels import compile_source  # noqa: E402

EX = os.path.join(HERE, "..", "..", "examples", "kernels")


def best(f, reps=5):
    f()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return min(ts)


def mlp_numpy(X, Y, W1, W2, lr, steps):
    n = X.shape[0]
    for _ in range(int(steps)):
        hp = X @ W1
        h = np.maximum(hp, 0)
        z = h @ W2
        e = np.exp(z - z.max(-1, keepdims=True))
        p = e / e.sum(-1, keepdims=True)
        dz = (p - Y) / n
        gW2 = h.T @ dz
        dhp = (dz @ W2.T) * (hp > 0)
        gW1 = X.T @ dhp
        W1, W2 = W1 - gW1 * lr, W2 - gW2 * lr
    return W1, W2


def gated_rnn_numpy(x, Wz, Wh):
    z = 1 / (1 + np.exp(-(x @ Wz)))
    c = x @ Wh
    h = np.empty_like(c)
    s = np.zeros(c.shape[1], dtype=np.float32)
    for t in range(c.shape[0]):
        s = (1 - z[t]) * s + z[t] * c[t]
        h[t] = s
    return h


def main():
    rng = np.random.default_rng(0)
    f32 = lambda *s: (rng.normal(size=s) * 0.2).astype(np.float32)  # noqa: E731
    rows = []

    # 1. a small network training itself (many small operations: interpreter overhead dominates)
    src = open(os.path.join(EX, "mlp_train.nls")).read()
    for n, d, hdim, k, steps in [(32, 4, 16, 3, 200), (256, 64, 128, 10, 50)]:
        s = src.replace(
            "X: [32, 4], Y: [32, 3], W1: [4, 16], W2: [16, 3]",
            f"X: [{n}, {d}], Y: [{n}, {k}], W1: [{d}, {hdim}], W2: [{hdim}, {k}]",
        )
        p = compile_source(s)
        ins = dict(
            X=f32(n, d) * 5,
            Y=np.eye(k, dtype=np.float32)[rng.integers(0, k, n)],
            W1=f32(d, hdim),
            W2=f32(hdim, k),
            lr=np.float32(0.1),
            steps=np.float32(steps),
        )
        nat = build(p)
        rows.append(
            {
                "program": f"mlp_train {n}x{d}->{hdim}->{k}, {steps} steps",
                "nlz_interpreter_s": best(lambda: nlz.run(p, **ins), 3),
                "numpy_s": best(lambda: mlp_numpy(**ins)),
                "native_c_s": best(lambda: nat(**ins)),
            }
        )

    # 2. a gated linear recurrence (minGRU): a long sequential scan, where Python loops are slow
    src = open(os.path.join(EX, "gated_rnn.nls")).read()
    for T in (64, 2048):
        s = src.replace("x: [64, 32]", f"x: [{T}, 32]")
        p = compile_source(s)
        ins = dict(x=f32(T, 32) * 5, Wz=f32(32, 16), Wh=f32(32, 16))
        nat = build(p)
        rows.append(
            {
                "program": f"gated_rnn T={T}, width 32 -> 16",
                "nlz_interpreter_s": best(lambda: nlz.run(p, **ins), 3),
                "numpy_s": best(lambda: gated_rnn_numpy(**ins)),
                "native_c_s": best(lambda: nat(**ins)),
            }
        )

    # 3. one big matrix product (NumPy calls a tuned BLAS; the C backend's loop is plain)
    p = compile_source("main(a: [512, 512], b: [512, 512]) -> y { y = a @ b }")
    a, b = f32(512, 512), f32(512, 512)
    nat = build(p)
    rows.append(
        {
            "program": "matmul 512x512x512",
            "nlz_interpreter_s": best(lambda: nlz.run(p, a=a, b=b)),
            "numpy_s": best(lambda: a @ b),
            "native_c_s": best(lambda: nat(a=a, b=b)),
        }
    )

    print(
        f"{'program':44s} {'NLZ interp':>12s} {'NumPy':>10s} {'native C':>10s} {'C vs interp':>12s} {'C vs NumPy':>11s}"
    )
    for r in rows:
        print(
            f"{r['program']:44s} {r['nlz_interpreter_s'] * 1e3:10.2f}ms {r['numpy_s'] * 1e3:8.2f}ms "
            f"{r['native_c_s'] * 1e3:8.2f}ms {r['nlz_interpreter_s'] / r['native_c_s']:11.1f}x "
            f"{r['numpy_s'] / r['native_c_s']:10.2f}x"
        )
    out = {
        "machine": f"{platform.processor() or platform.machine()}, {os.cpu_count()} threads, {platform.system()}",
        "numpy": np.__version__,
        "rows": rows,
    }
    json.dump(out, open(os.path.join(HERE, "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
