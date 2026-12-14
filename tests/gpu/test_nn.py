"""std.nn's forward kernels against NumPy ports of the PyTorch definitions (decision 0014).

The kernels run on the CPU path here (tensors on the CPU run a kernel on the CPU), so no GPU is needed. Inputs are
f32; the references are worked out in float64 from the same f32 values, and each check states its tolerance.
"""

import ast
import os
import subprocess

import numpy as np
import pytest

from neuralese.compiler import build
from selfhost import samec

RNG = np.random.default_rng(13)


def values(shape, lo=-2.0, hi=2.0):
    """Random f32 values with six decimals, so that the program's literals and the reference read the same numbers."""
    x = np.round(RNG.uniform(lo, hi, size=shape), 6)
    return x.astype(np.float32)


def lit(name, x):
    body = ", ".join(f"{v:.6f}" for v in x.ravel().tolist())
    shape = ", ".join(str(d) for d in x.shape)
    return f"    let {name}: Tensor<f32> = Tensor.from([{body}]).f32().reshape([{shape}])\n"


B, T, H, HD, C, D = 2, 9, 3, 8, 5, 6

X = values((4, 37))
W = values((37,), 0.5, 1.5)
S = values((2, 3, T, T), -6.0, 6.0)
Q, K, V = values((B, H, T, HD)), values((B, H, T, HD)), values((B, H, T, HD))
G, U = values((3, 11), -6.0, 6.0), values((3, 11))
HH, WG, WU, WD = values((4, D)), values((D, 10)), values((D, 10)), values((10, D))
XR = values((B, T, H, HD))

PROGRAM = (
    "import std.nn\n\nfn main() {\n"
    + lit("x", X)
    + lit("w", W)
    + lit("s", S)
    + lit("q", Q)
    + lit("k", K)
    + lit("v", V)
    + lit("g", G)
    + lit("u", U)
    + lit("hh", HH)
    + lit("wg", WG)
    + lit("wu", WU)
    + lit("wd", WD)
    + lit("xr", XR)
    + "    print(nn.rms_norm(x, w, 0.00001).to_list())\n"
    + "    print(nn.softmax(x).to_list())\n"
    + "    print(nn.causal_softmax(s, 0.35).to_list())\n"
    + "    print(nn.causal_attention(q, k, v).to_list())\n"
    + "    print(nn.silu_mul(g, u).to_list())\n"
    + "    print(nn.swiglu(hh, wg, wu, wd).to_list())\n"
    + f"    let tabs = nn.rope_tables({T}, {HD}, 10000.0)\n"
    + "    print(tabs[0].to_list())\n    print(tabs[1].to_list())\n"
    + "    print(nn.apply_rope(xr, tabs[0], tabs[1]).to_list())\n"
    + "    print(nn.transpose_last(k).to_list())\n"
    + "}\n"
)


@pytest.fixture(scope="module")
def out():
    samec.nlsc()
    exe = build(PROGRAM, compiler="auto")
    r = subprocess.run([exe], capture_output=True, text=True, timeout=300, env=os.environ)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    names = ["rms", "softmax", "causal", "attn", "silu_mul", "swiglu", "cos", "sin", "rope", "kt"]
    assert len(lines) == len(names)
    return {n: np.array(ast.literal_eval(line), dtype=np.float64) for n, line in zip(names, lines)}


def f64(*xs):
    return [x.astype(np.float64) for x in xs]


# -- the references, as PyTorch computes them -----------------------------------------------------------------------------


def rms_norm(x, w, eps=1e-5):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def causal_softmax(s, scale):
    n = s.shape[-1]
    masked = np.where(np.tril(np.ones((n, n), dtype=bool)), s * scale, -np.inf)
    return softmax(masked)


def silu(x):
    return x / (1.0 + np.exp(-x))


def rope_tables(seq, hd, base):
    inv = 1.0 / (base ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
    f = np.outer(np.arange(seq, dtype=np.float64), inv)
    return np.cos(f).astype(np.float32), np.sin(f).astype(np.float32)


def apply_rope(x, c, s):  # x [B, T, H, hd]; c, s [T, hd / 2]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c, s = c[None, :, None, :], s[None, :, None, :]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)


def close(got, want, rtol, atol):
    got = got.reshape(want.shape)
    np.testing.assert_allclose(got, want, rtol=rtol, atol=atol)


# -- the checks ---------------------------------------------------------------------------------------------------------


def test_rms_norm(out):
    close(out["rms"], rms_norm(*f64(X, W)), 2e-6, 1e-6)


def test_softmax(out):
    close(out["softmax"], softmax(*f64(X)), 2e-6, 1e-7)
    assert np.allclose(out["softmax"].reshape(X.shape).sum(axis=-1), 1.0, atol=1e-6)


def test_causal_softmax(out):
    want = causal_softmax(*f64(S), 0.35)
    close(out["causal"], want, 2e-6, 1e-7)
    assert (
        out["causal"].reshape(want.shape)[np.broadcast_to(np.triu(np.ones((T, T), bool), 1), want.shape)] == 0
    ).all()


def test_causal_attention(out):
    q, k, v = f64(Q, K, V)
    p = causal_softmax(q @ k.swapaxes(-1, -2), 1.0 / np.sqrt(HD))
    close(out["attn"], p @ v, 1e-5, 1e-6)


def test_transpose_last(out):
    assert np.array_equal(out["kt"], K.swapaxes(-1, -2).reshape(-1))  # moved, not worked out: the same bits


def test_silu_mul(out):
    g, u = f64(G, U)
    close(out["silu_mul"], silu(g) * u, 2e-6, 1e-7)


def test_swiglu(out):
    h, wg, wu, wd = f64(HH, WG, WU, WD)
    close(out["swiglu"], (silu(h @ wg) * (h @ wu)) @ wd, 1e-5, 1e-5)


def test_rope_tables_match_pytorch_exactly(out):
    c, s = rope_tables(T, HD, 10000.0)
    close(out["cos"], c.astype(np.float64), 0, 0)
    close(out["sin"], s.astype(np.float64), 0, 0)


def test_apply_rope(out):
    c, s = rope_tables(T, HD, 10000.0)
    close(out["rope"], apply_rope(*f64(XR, c, s)), 1e-6, 1e-6)


def test_shape_errors():
    src = (
        "import std.nn\n\nfn main() {\n    let x: Tensor<f32> = Tensor.zeros([2, 3])\n"
        "    let w: Tensor<f32> = Tensor.zeros([4])\n    let y = nn.rms_norm(x, w, 0.00001)\n}\n"
    )
    exe = build(src, compiler="auto")
    r = subprocess.run([exe], capture_output=True, text=True, timeout=60)
    assert r.returncode == 101
    assert "rms_norm: the weight has 4 elements and the rows 3" in r.stderr


def test_negative_controls(out):
    # The tolerances above are tight enough to tell the definitions from near misses.
    def fails(got, want, rtol, atol):
        with pytest.raises(AssertionError):
            close(got, want, rtol, atol)

    fails(out["rms"], rms_norm(*f64(X, W), eps=1e-6), 2e-6, 1e-6)  # another eps
    fails(out["causal"], softmax(f64(S)[0] * 0.35), 2e-6, 1e-7)  # no causal mask
    c, s = rope_tables(T, HD, 10000.0)
    x = f64(XR)[0]
    inter = np.stack(
        [
            x[..., 0::2] * c[None, :, None] - x[..., 1::2] * s[None, :, None],
            x[..., 0::2] * s[None, :, None] + x[..., 1::2] * c[None, :, None],
        ],
        axis=-1,
    ).reshape(x.shape)
    fails(out["rope"], inter, 1e-6, 1e-6)  # interleaved pairs, not halves
