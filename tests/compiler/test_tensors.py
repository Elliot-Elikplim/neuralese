"""Tensor<D> in programs: the tests still in Python. The rest are cases in tests/cases/compiler/tensors.nlt, where
the NumPy and ml_dtypes results they are compared with are stored (decision 0026).

The matrix product test makes its inputs in the program and compares every product with NumPy's at test time: its
outputs are too large to store as a case.
"""

# nltest: one process per test
import ast
import os

import pytest

from support import main, run

# -- against NumPy -----------------------------------------------------------------------------------------------------
np = pytest.importorskip("numpy")


# -- matrix products ----------------------------------------------------------------------------------------------
# (left shape, right shape, how the program makes each side from a random tensor): sizes around the kernels' tiles
# (6 x 16, 14 x 32) and the K slice (384), views with any strides, batches that broadcast, 1-D sides, and products
# big enough to be split across the worker threads.
MATMUL = [
    ("[1, 1]", "[1, 1]", "x", "y"),
    ("[5, 3]", "[3, 2]", "x", "y"),
    ("[13, 17]", "[17, 31]", "x", "y"),
    ("[14, 384]", "[384, 32]", "x", "y"),
    ("[15, 385]", "[385, 33]", "x", "y"),
    ("[37, 800]", "[800, 65]", "x", "y"),
    ("[300, 200]", "[200, 250]", "x", "y"),
    ("[40, 30]", "[50, 40]", "x.t()", "y.t()"),
    ("[9, 40]", "[32, 50]", "x.slice(1, 5, 35)", "y.slice(1, 3, 47).slice(0, 2, 32)"),
    ("[6, 8, 10]", "[10, 7]", "x.permute([1, 0, 2])", "y"),
    ("[2, 1, 5, 7]", "[3, 7, 4]", "x", "y"),
    ("[256, 20, 30]", "[256, 30, 40]", "x", "y"),
    ("[7]", "[7, 3]", "x", "y"),
    ("[4, 7]", "[7]", "x", "y"),
    ("[3, 4, 7]", "[7]", "x", "y"),
    ("[9]", "[9]", "x", "y"),
    ("[0, 5]", "[5, 3]", "x", "y"),
    ("[3, 0]", "[0, 4]", "x", "y"),
    ("[1, 5]", "[5, 3]", "x.expand([4, 5])", "y"),
]


def matmul_program(d, cases):
    lines = []
    for k, (sa, sb, ea, eb) in enumerate(cases):
        mk = "Tensor.randn({s}, {seed}).{d}()" if d[0] == "f" else "(Tensor.randn({s}, {seed}) * 1000.0).{d}()"
        lines.append(f"let x{k} = {mk.format(s=sa, seed=2 * k + 1, d=d)}")
        lines.append(f"let y{k} = {mk.format(s=sb, seed=2 * k + 2, d=d)}")
        lines.append(f"let a{k} = x{k}{ea[1:]}\nlet b{k} = y{k}{eb[1:]}")
        for v in (f"a{k}", f"b{k}", f"(a{k} @ b{k})"):
            lines.append(f"print({v}.shape())\nprint({v}.to_list())")
    return main("\n".join(lines))


def matmul_parse(out, n):
    lines = out.splitlines()
    vals = [ast.literal_eval(s.replace("nan", "None")) for s in lines]
    got = []
    for k in range(n):
        sh = vals[6 * k : 6 * k + 6 : 2]
        flat = vals[6 * k + 1 : 6 * k + 6 : 2]
        got.append([np.array(f, dtype=np.float64).reshape(s) for s, f in zip(sh, flat)])
    return got


@pytest.mark.parametrize("d", ["f32", "f64", "i64", "i32"])
def test_matmul_matches_numpy(d):
    src = matmul_program(d, MATMUL)
    runs = {}
    for name, env in [
        ("default", {}),
        ("one thread", {"NLS_TENSOR_THREADS": "1"}),
        ("avx2", {"NLS_TENSOR_SIMD": "avx2"}),
        ("portable", {"NLS_TENSOR_SIMD": "portable"}),
    ]:
        e = dict(os.environ, **env)
        out, err, code = run(src, env=e)
        assert code == 0, err
        runs[name] = out
    out, err, code = run(src, sanitize=True)
    assert code == 0 and "ERROR" not in err and "runtime error" not in err, err
    if d[0] == "i":  # integer sums are exact: every kernel and thread count gives the same output
        assert len(set(runs.values()) | {out}) == 1
    for name, text in runs.items():
        for (a, b, c), case in zip(matmul_parse(text, len(MATMUL)), MATMUL):
            want = np.matmul(a, b)
            assert c.shape == want.shape, (name, case)
            if d[0] == "i":
                assert np.array_equal(c, want), (name, case)
            else:
                # f32 sums in another order than NumPy's: bound the error by the sum of |a| |b|
                scale = np.matmul(np.abs(a), np.abs(b)) + 1e-30
                tol = 2e-6 if d == "f32" else 1e-14
                assert np.all(np.abs(c - want) <= tol * scale), (name, case)


# -- raw bytes ---------------------------------------------------------------------------------------------------------
