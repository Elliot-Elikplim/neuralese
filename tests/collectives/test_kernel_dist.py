"""Kernel-language collectives (docs/reference/kernels.md): all_to_all, all_reduce_sum and sum_values in kernel
programs, run through std.dist (runtime/nls_kc_dist.c) at 1, 2, 4 and 8 ranks and checked against NumPy.

Each rank runs a small Python script that builds the kernel, makes its input from its rank, and saves its outputs; the
test rebuilds every rank's input and works out what each rank should get. all_to_all follows PyTorch's
all_to_all_single with equal splits, as PyTorch has it: the split axis is cut into one block per rank, block j goes to
rank j, and block j of the result is what rank j sent.
"""

import json
import os
import sys

import numpy as np
import pytest
from test_dist import start

from kernel_native import NativeError, build
from neuralese.kernels import NeuraleseError, compile_source
from neuralese.kernels.codegen_c import CompileError

RANK = """
import json, sys
import numpy as np
from neuralese.kernels import compile_source
from kernel_native import NativeError, build, dist

spec = json.load(open(sys.argv[1]))
d = dist()
try:
    p = build(compile_source(spec["src"]))
    ins = {}
    for k, (name, shape) in enumerate(spec["inputs"]):
        ins[name] = np.random.default_rng(1000 * d.rank + k).normal(size=shape).astype(np.float32)
    outs = p(**ins)
    np.savez(sys.argv[2] + "/%d.npz" % d.rank, **outs)
    print("ok", d.rank, d.world)
except NativeError as e:
    print("error", d.rank, e)
"""


def inputs(rank, spec):
    return {
        name: np.random.default_rng(1000 * rank + k).normal(size=shape).astype(np.float32)
        for k, (name, shape) in enumerate(spec)
    }


def run(tmp_path, n, src, spec):
    script = tmp_path / "rank.py"
    script.write_text(RANK)
    js = tmp_path / "spec.json"
    js.write_text(json.dumps({"src": src, "inputs": spec}))
    env = {r: {"PYTHONPATH": os.pathsep.join(sys.path)} for r in range(n)}
    res = start(sys.executable, n, [str(script), str(js), str(tmp_path)], env=env, timeout=300)
    lines = []
    for r, (out, err, code) in enumerate(res):
        assert code == 0, f"rank {r} ended with {code}:\n{out}\n{err}"
        lines.append(out.strip())
    return lines


def a2a(xs, axis):
    """What each rank gets from all_to_all along axis, given every rank's input."""
    n = len(xs)
    return [np.concatenate([np.split(x, n, axis=axis)[r] for x in xs], axis=axis) for r in range(n)]


def leftovers():
    return [f for f in os.listdir("/dev/shm") if f.startswith("nls-dist-t")]


SRC = """
main(x: [8, 8, 3], v: [5, 2]) -> (a0, a1, a2, s, t) {
    a0 = all_to_all(x)
    a1 = all_to_all(exp(x), axis=1)
    a2 = all_to_all(x, axis=-2)
    s = all_reduce_sum(v * 2)
    t = sum_values(v) + 1
}
"""
SPEC = [["x", [8, 8, 3]], ["v", [5, 2]]]


@pytest.mark.parametrize("n", [2, 4, 8])
def test_against_numpy(tmp_path, n):
    before = set(leftovers())
    lines = run(tmp_path, n, SRC, SPEC)
    assert sorted(lines) == sorted(f"ok {r} {n}" for r in range(n))
    ins = [inputs(r, SPEC) for r in range(n)]
    xs, vs = [i["x"] for i in ins], [i["v"] for i in ins]
    want = {
        "a0": a2a(xs, 0),
        "a1": a2a([np.exp(x) for x in xs], 1),
        "a2": a2a(xs, 1),
        "s": [sum(v * 2 for v in vs)] * n,
        "t": [sum(vs) + 1] * n,
    }
    for r in range(n):
        got = np.load(tmp_path / f"{r}.npz")
        for k, w in want.items():
            np.testing.assert_allclose(got[k], w[r], rtol=1e-5, atol=1e-5, err_msg=f"{k} on rank {r}")
    assert set(leftovers()) == before


def test_bad_split(tmp_path):
    # 4 ranks cannot split an axis of 6: every rank reports it, and none hangs.
    lines = run(tmp_path, 4, "main(x: [6, 2]) -> (y) { y = all_to_all(x) }", [["x", [6, 2]]])
    for line in lines:
        assert line.startswith("error ") and "does not divide by the number of ranks" in line, line


def test_one_rank_is_the_identity():
    # Without NLS_WORLD a program is a group of one: all_to_all and all_reduce_sum give back their input.
    p = build(
        compile_source(
            "main(x: [6, 4]) -> (a, b, c) { a = all_to_all(x, axis=1)\n b = all_reduce_sum(x)\n c = sum_values(x * 3) }"
        )
    )
    x = np.random.default_rng(0).normal(size=(6, 4)).astype(np.float32)
    o = p(x=x)
    np.testing.assert_array_equal(o["a"], x)
    np.testing.assert_array_equal(o["b"], x)
    np.testing.assert_allclose(o["c"], x * 3, rtol=1e-6)


def test_ops_in_nlz():
    prog = compile_source("main(x: [4, 2]) -> (y, z) { y = all_to_all(x, axis=1)\n z = sum_values(all_reduce_sum(x)) }")
    assert prog["body"] == [
        ["y", "all_to_all", "x", {"axis": 1}],
        ["_2", "all_reduce_sum", "x"],
        ["z", "sum_values", "_2"],
    ]


@pytest.mark.parametrize(
    "src, msg",
    [
        ("main(x: [4]) -> (y) { y = all_reduce_sum(2) }", "needs a tensor, not a number"),
        ("main(x: [4]) -> (y) { y = all_to_all(sum(x)) }", "a single number has none"),
        ("main(x: [4]) -> (y) { y = all_to_all(x, axis=1) }", "axis"),
    ],
)
def test_compile_errors(src, msg):
    with pytest.raises((CompileError, NeuraleseError, NativeError)) as e:
        build(compile_source(src))
    assert msg in str(e.value)
