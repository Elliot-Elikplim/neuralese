"""NumPy side of the tensor benchmark: the same operations and sizes as bench.nls.
Arguments: the operation, its size, and how many timed runs. Prints the time of each run in milliseconds, after one
run that is not counted."""

import sys
import time

import numpy as np


def once(op, n, a, b, c, d, i):
    if op == "matmul_f32":
        return (a @ b)[0, 0]
    if op == "matmul_f64":
        return (c @ d)[0, 0]
    if op == "matmul_i64":
        return float((i @ i)[0, 0])
    if op == "batched_f32":
        return (a.reshape(64, 128, 128) @ b.reshape(64, 128, 128))[0, 0, 0]
    if op == "add_f32":
        return (a + b)[0]
    if op == "mul_add_f32":
        return (a * np.float32(2.0) + b)[0]
    if op == "exp_f32":
        return np.exp(a)[0]
    if op == "sum_f32":
        return float(a.sum())
    if op == "sum_axis_f32":
        return a.reshape(n // 1000, 1000).sum(1)[0]
    if op == "transpose_copy_f32":
        return np.ascontiguousarray(a.reshape(4000, n // 4000).T)[0, 0]
    raise SystemExit(f"unknown operation {op}")


def main():
    op, n, runs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    rng = np.random.default_rng(1)
    shape = (n, n) if op.startswith("matmul") else (64 * 128, 128) if op == "batched_f32" else (n,)
    a = b = c = d = i = None
    if op == "matmul_f64":
        c, d = rng.standard_normal(shape), rng.standard_normal(shape)
    elif op == "matmul_i64":
        i = (rng.standard_normal(shape) * 100).astype(np.int64)
    else:
        a, b = rng.standard_normal(shape, dtype=np.float32), rng.standard_normal(shape, dtype=np.float32)
    check = once(op, n, a, b, c, d, i)
    out = []
    for _ in range(runs):
        t0 = time.perf_counter_ns()
        check += once(op, n, a, b, c, d, i)
        out.append((time.perf_counter_ns() - t0) / 1e6)
    print(" ".join(f"{t:.6f}" for t in out))
    print(check)


if __name__ == "__main__":
    main()
