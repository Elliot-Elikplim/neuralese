"""bf16 products in plans (std.kplan): a product of two bf16 values whose result only bf16 reads runs on tensor
cores, through gpu.matmul_bf16, and the same way on the CPU. Here on the CPU, against NumPy and against the same
plan with NLS_KPLAN_BF16=0 (the f32 product, then bf16): the same bits. The stand-in for the driver
(tests/gpu/fake_cuda.c) takes std.gpu's matrix products only in blocks of 16 x 16 threads, and the tensor-core ones
use 128, so the GPU side is checked on a real GPU."""

import os
import subprocess
import sys

import numpy as np
import pytest
from test_dist import start

from neuralese.compiler import build
from selfhost import samec

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
RUN_PLAN = os.path.join(ROOT, "tests", "kplan", "run_plan.nls")

PROGRAM = """main(x: [4, 40], w: [40, 24], v: [24, 24]) -> (y, z) {
    y = bf16(bf16(x) @ bf16(w))
    acc = y
    loop 3 carry (acc) {
        acc = bf16(bf16(acc) @ transpose(bf16(v))) * 0.5
    }
    z = acc
}
"""


def bf16(a):
    """a rounded to bfloat16, to nearest even, kept in float32."""
    u = np.asarray(a, np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


@pytest.fixture(scope="module")
def run_plan():
    samec.nlsc()
    with open(RUN_PLAN) as f:
        return build(f.read(), path=RUN_PLAN, compiler="auto")


def plan(tmp_path):
    (tmp_path / "k.nls").write_text(PROGRAM)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    res = subprocess.run(
        [sys.executable, "-m", "neuralese", "plan", "k.nls", "-o", "k.json"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    # Multiples of 1/8 and 1/16: the f32 sums are exact, so only the bf16 roundings shape the result.
    x = ((np.arange(160).reshape(4, 40) * 7 % 11) - 5).astype(np.float32) * np.float32(0.125)
    w = ((np.arange(960).reshape(40, 24) * 5 % 13) - 6).astype(np.float32) * np.float32(0.0625)
    v = ((np.arange(576).reshape(24, 24) * 3 % 7) - 3).astype(np.float32) * np.float32(0.0625)
    for name, a in (("x", x), ("w", w), ("v", v)):
        np.save(tmp_path / f"{name}.npy", a)
    return x, w, v


def run(run_plan, tmp_path, dev, out, env):
    args = [tmp_path / "k.json", dev, tmp_path / out] + [f"{n}={tmp_path / (n + '.npy')}" for n in "xwv"]
    [(o, err, code)] = start(run_plan, 1, args=list(map(str, args)), env={0: env})
    assert code == 0, o + err
    return err


def test_bf16_products_on_the_cpu(run_plan, tmp_path):
    x, w, v = plan(tmp_path)
    run(run_plan, tmp_path, "cpu", "on", {"NLS_KPLAN_BF16": "1"})
    run(run_plan, tmp_path, "cpu", "off", {"NLS_KPLAN_BF16": "0"})
    y = bf16(bf16(x).astype(np.float64) @ bf16(w).astype(np.float64))
    acc = y
    for _ in range(3):
        acc = bf16(acc.astype(np.float64) @ bf16(v).T.astype(np.float64)) * np.float32(0.5)
    for name, want in (("y", y), ("z", acc)):
        got = np.load(tmp_path / "on" / f"{name}.npy")
        np.testing.assert_array_equal(got, np.load(tmp_path / "off" / f"{name}.npy"))
        np.testing.assert_array_equal(got, want)
