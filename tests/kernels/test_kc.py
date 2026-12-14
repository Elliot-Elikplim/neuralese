"""The tensor kernel language through the self-hosted compiler (compiler/klang.nls, compiler/kc.nls): the C it
writes, run from NumPy, against NumPy itself. test_native.py compares with the NLZ reference interpreter when it is
installed; these run everywhere."""

import json
import os
import subprocess

import pytest

np = pytest.importorskip("numpy")
from kernel_native import build  # noqa: E402
from neuralese.kernels import compile_source  # noqa: E402
from neuralese.kernels.codegen_c import CompileError, compile_c  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
rng = np.random.default_rng(1)

SOFTMAX = """
word softmax(x) -> y {
    e = exp(x - maxr(x, axis=-1, keep=true))
    y = e / sum(e, axis=-1, keep=true)
}
main(x: [4, 6], w: [6, 3], n: []) -> (p, h, acc) {
    p = softmax(x @ w)
    h = scan(0.5, transpose(p), axis=-1)
    acc = 0
    loop n carry (acc) { acc = acc + i }
}
"""


def reference(x, w, n):
    z = x @ w
    e = np.exp(z - z.max(-1, keepdims=True))
    p = e / e.sum(-1, keepdims=True)
    h = np.zeros_like(p.T)
    acc = np.zeros(p.T.shape[0], dtype=np.float32)
    for t in range(p.T.shape[1]):
        acc = 0.5 * acc + p.T[:, t]
        h[:, t] = acc
    return p, h, float(sum(range(int(n))))


@pytest.mark.parametrize("fuse", [True, False])
def test_kernel_matches_numpy(fuse):
    x = rng.normal(size=(4, 6)).astype(np.float32)
    w = rng.normal(size=(6, 3)).astype(np.float32)
    c = compile_c(compile_source(SOFTMAX), fuse=fuse)
    assert c.inputs == [("x", (4, 6)), ("w", (6, 3)), ("n", ())]
    assert c.outputs == [("p", (4, 3)), ("h", (3, 4)), ("acc", ())]
    assert (c.stats["fused"] > 0) == fuse
    got = build(compile_source(SOFTMAX), fuse=fuse)(x=x, w=w, n=np.float32(5))
    p, h, acc = reference(x, w, 5)
    np.testing.assert_allclose(got["p"], p, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(got["h"], h, rtol=1e-5, atol=1e-6)
    assert float(got["acc"]) == acc


def test_large_products_use_the_packed_kernel():
    src = "main(a: [2, 64, 128], b: [128, 256]) -> y { y = a @ b }"
    c = compile_c(compile_source(src))
    assert "nls_sgemm(64, 256, 128," in c.source
    a = rng.normal(size=(2, 64, 128)).astype(np.float32)
    b = rng.normal(size=(128, 256)).astype(np.float32)
    np.testing.assert_allclose(build(compile_source(src))(a=a, b=b)["y"], a @ b, rtol=1e-4, atol=1e-4)


def test_input_shapes_can_come_from_the_caller():
    c = compile_c(compile_source("main(x) -> y { y = sum(x, axis=0) }"), {"x": [3, 2]})
    assert c.outputs == [("y", (2,))]


@pytest.mark.parametrize(
    "src, msg",
    [
        ("main(x: [2, 3], y: [4, 3]) -> z { z = x + y }", r"shapes \(2, 3\), \(4, 3\) do not broadcast"),
        ("main(x: [2, 3]) -> z { z = sum(x, axis=2) }", "axis 2 out of range for 2 axes"),
        ("main(x: [2, 3]) -> z { z = reshape(x, shape=[4, 2]) }", r"cannot reshape \(2, 3\) to \[4, 2\]"),
        ("main(x) -> z { z = x }", "input 'x' needs a shape"),
    ],
)
def test_compile_errors(src, msg):
    with pytest.raises(CompileError, match=msg):
        compile_c(compile_source(src))


def test_nlsc_kc_takes_source_or_nlz(tmp_path):
    from neuralese.compiler.resolve import STD
    from neuralese.compiler.selfhost import nlsc

    src = tmp_path / "k.nls"
    src.write_text("main(x: [3]) -> y { y = exp(x) * 2 }")
    nlz = tmp_path / "k.json"
    nlz.write_text(json.dumps(compile_source(src.read_text())))
    env = {**os.environ, "NEURALESE_STD": STD}
    outs = [
        subprocess.run([nlsc(), "kc", str(f)], capture_output=True, text=True, env=env, cwd=ROOT) for f in (src, nlz)
    ]
    assert outs[0].returncode == 0 and outs[0].stdout == outs[1].stdout
    assert "v3[i1] = (expf(v1[i1]) * 2.0f);" in outs[0].stdout
    bad = tmp_path / "bad.nls"
    bad.write_text("main(x) -> y {\n  y = x $ 2\n}")
    r = subprocess.run([nlsc(), "kc", str(bad)], capture_output=True, text=True, env=env, cwd=ROOT)
    assert r.returncode == 1 and r.stdout == "error\tsyntax\t2\t9\tunexpected character '$'\n"
