"""Shared arrays, barrier(), @device functions, exp/log and the bit casts in kernels, and kernels on the CPU
(docs/decisions/0014-kernel-features.md).

The PTX is read as text, since there is no GPU here; tests/gpu/test_device.py runs kernels on a real one. The CPU
path runs for real: tensors on the CPU run a kernel on the CPU, with one thread per GPU thread when it has barriers.
"""

import math
import struct
import subprocess

import pytest
from test_gpu import ptx

from neuralese.compiler import build

FEATURES = """
@device
fn sq(x: f32) -> f32 { return x * x }

@device
fn twice(x: f32) -> f32 { return sq(x) + sq(x) }

@kernel
fn k(x: Tensor<f32>, y: Tensor<f32>) {
    let tile: Shared<f32> = shared(4)
    let t = thread_id(0)
    let i = global_id(0)
    if i < len(x) { tile[t] = twice(x[i]) }
    barrier()
    if i < len(y) { y[i] = exp(tile[(t + 1) % 4]) + log(f32_from_bits(f32_bits(tile[t]))) }
}
"""


def run(src):
    exe = build(src, compiler="auto")
    r = subprocess.run([exe], capture_output=True, text=True, timeout=120)
    return r.stdout, r.stderr, r.returncode


# -- PTX --------------------------------------------------------------------------------------------------------------


def test_ptx_of_the_features(tmp_path):
    p = ptx(FEATURES + "fn main() {}\n", tmp_path)
    assert ".func (.param .f32 $ret) nlsd_sq(" in p
    assert "call.uni" in p and "nlsd_twice" in p
    assert ".shared .align 8 .b8 nls_sh" in p and "[16];" in p  # four f32
    assert "st.shared.f32" in p and "ld.shared.f32" in p
    assert "bar.sync 0;" in p
    assert "nlsd_std_Dgpu_Dexp__f32" in p and "nlsd_std_Dgpu_Dlog__f32" in p
    assert "mov.b32" in p
    # Products and sums stay separate, as on the CPU path: only std.gpu's matmul kernels ask for fma, by name.
    mine = "".join(p[i : p.index("\n}\n", i)] for i in range(len(p)) if p.startswith(".visible .entry nlsk_k", i))
    assert mine and "fma" not in mine and "fma" not in p[: p.index(".visible .entry")]
    # Device functions come before the kernels that call them.
    assert p.index(".func (.param .f32 $ret) nlsd_sq(") < p.index(".entry")


# -- the CPU path -----------------------------------------------------------------------------------------------------


def test_cpu_run_of_the_features():
    src = (
        FEATURES
        + """
fn main() {
    let x: Tensor<f32> = Tensor.arange(1, 9).f32() * 0.25
    let y: Tensor<f32> = Tensor.zeros([8])
    k.launch(2, 4, x, y)
    print(y.to_list())
}
"""
    )
    out, err, code = run(src)
    assert code == 0, err
    got = [float(v) for v in out.strip()[1:-1].split(", ")]

    def f32(v):
        return struct.unpack("f", struct.pack("f", v))[0]

    want = []
    for b in range(2):
        tw = [f32(2 * f32(((b * 4 + t + 1) * 0.25) ** 2)) for t in range(4)]
        for t in range(4):
            want.append(f32(f32(math.exp(tw[(t + 1) % 4])) + f32(math.log(tw[t]))))
    for g, w in zip(got, want):
        assert g == pytest.approx(w, rel=3e-7)


EXPLOG = """
@kernel
fn ef(x: Tensor<DT>, e: Tensor<DT>, l: Tensor<DT>) {
    let i = global_id(0)
    if i < len(x) {
        e[i] = exp(x[i])
        l[i] = log(x[i])
    }
}
fn main() {
    let x: Tensor<DT> = Tensor.from(XS).DT()
    let e: Tensor<DT> = Tensor.zeros([x.numel()]).DT()
    let l: Tensor<DT> = Tensor.zeros([x.numel()]).DT()
    ef.launch((x.numel() + 255) / 256, 256, x, e, l)
    print(x.f64().to_list())
    print(e.f64().to_list())
    print(l.f64().to_list())
}
"""


@pytest.mark.parametrize("dt, bound", [("f32", 1.05), ("f64", 1.6)])
def test_exp_log_accuracy(dt, bound):
    # std.gpu's exp and log, in ulps of the result against the platform's maths library (in float64, rounded to f32
    # for f32). The measured worst cases over wider sweeps are in decision 0014: f32 1.01 and 0.74 ulps, f64 1.09
    # and 0.76 ulps against 40-digit references; f64's bound here adds libm's own half ulp.
    import numpy as np

    rng = np.random.default_rng(1)
    np_t = np.float32 if dt == "f32" else np.float64
    hi = 88.0 if dt == "f32" else 709.0
    xs = np.concatenate([rng.uniform(-hi, hi, 1500), rng.uniform(-1, 1, 500), np.exp(rng.uniform(-80, 80, 1000))])
    xs = xs.astype(np_t)
    body = "[" + ", ".join(repr(float(v)) if "e" not in repr(float(v)) else f"{v:.17f}" for v in xs) + "]"
    out, err, code = run(EXPLOG.replace("DT", dt).replace("XS", body))
    assert code == 0, err
    names = {"inf": math.inf, "nan": math.nan}
    x, e, l = (np.array(eval(line, names), dtype=np.float64) for line in out.splitlines())

    def ulps(got, want):
        w = want.astype(np_t)
        fin = np.isfinite(w) & (w != 0)
        return np.max(np.abs(got[fin] - want[fin]) / np.spacing(np.abs(w[fin]).astype(np_t)).astype(np.float64))

    with np.errstate(all="ignore"):
        assert ulps(e, np.exp(x)) <= bound
        pos = x > 0
        assert ulps(l[pos], np.log(x[pos])) <= bound
    assert np.isnan(l[x < 0]).all()


# -- tanh, sin, cos and pow (decision 0021) ---------------------------------------------------------------------------

# Inputs go in, and results come out, as bit patterns, so every value (subnormals, huge ones, NaN, -0) is exact.
MATHS = """
@kernel
fn mf(b: Tensor<i64>, c: Tensor<i64>, t: Tensor<i64>, s: Tensor<i64>, o: Tensor<i64>, p: Tensor<i64>) {
    let i = global_id(0)
    if i < len(b) {
        let x = FROM(b[i])
        let y = FROM(c[i])
        t[i] = BITS(tanh(x))
        s[i] = BITS(sin(x))
        o[i] = BITS(cos(x))
        p[i] = BITS(pow(x, y))
    }
}
fn main() {
    let b: Tensor<i64> = Tensor.from(XS)
    let c: Tensor<i64> = Tensor.from(YS)
    let t: Tensor<i64> = Tensor.zeros([b.numel()])
    let s: Tensor<i64> = Tensor.zeros([b.numel()])
    let o: Tensor<i64> = Tensor.zeros([b.numel()])
    let p: Tensor<i64> = Tensor.zeros([b.numel()])
    mf.launch((b.numel() + 255) / 256, 256, b, c, t, s, o, p)
    print(t.to_list())
    print(s.to_list())
    print(o.to_list())
    print(p.to_list())
}
"""


def run_maths(dt, xs, ys):
    """tanh(x), sin(x), cos(x) and pow(x, y) through std.gpu's device functions (the CPU path of kernels)."""
    import numpy as np

    np_t, code, ints = (np.float32, "i", np.int32) if dt == "f32" else (np.float64, "q", np.int64)
    bits = lambda v: "[" + ", ".join(str(int(b)) for b in np.asarray(v, np_t).view(ints)) + "]"  # noqa: E731
    conv = "f32_from_bits(i32(V))" if dt == "f32" else "f64_from_bits(V)"
    back = "int(f32_bits(V))" if dt == "f32" else "f64_bits(V)"
    src = MATHS.replace("FROM(b[i])", conv.replace("V", "b[i]")).replace("FROM(c[i])", conv.replace("V", "c[i]"))
    src = src.replace("XS", bits(xs)).replace("YS", bits(ys))
    for f in ["tanh(x)", "sin(x)", "cos(x)", "pow(x, y)"]:
        src = src.replace("BITS(" + f + ")", back.replace("V", f))
    out, err, rc = run(src)
    assert rc == 0, err
    return [np.array(eval(line), dtype=np.int64).astype(ints).view(np_t) for line in out.splitlines()]


def maths_inputs(dt):
    import numpy as np

    rng = np.random.default_rng(7)
    np_t = np.float32 if dt == "f32" else np.float64
    big = 3.0e38 if dt == "f32" else 1.0e308
    sign = lambda n: rng.choice([-1.0, 1.0], n)  # noqa: E731
    xs = np.concatenate(
        [
            rng.uniform(-1, 1, 600),
            rng.uniform(-12, 12, 600),
            rng.uniform(-2e5, 2e5, 300),  # f32's own reduction below 102,900, f64's above
            sign(300) * np.exp(rng.uniform(-40, np.log(big), 300)),  # down to 4e-18, up to the largest
            [np.pi / 2, np.pi, 1e22, -0.625, 0.625, 22.0, 9.5, 1647099.0, 1647100.0, 102899.9, 102900.0],
        ]
    )
    if dt == "f64":
        xs = np.concatenate([xs, [6381956970095103 * 2.0**797, 5e-310]])  # a hard case for the reduction; subnormal
    # pow's x: positive over a wide range, with negative x for integer y
    ys = rng.uniform(-30, 30, len(xs))
    ys[::5] = np.round(ys[::5])
    return xs.astype(np_t), ys.astype(np_t)


def ulps_of(np_t, got, want):
    """The largest error, in ulps of the exact result's type, of got against want (a wider float), over finite results."""
    import numpy as np

    w = want.astype(np_t)
    fin = np.isfinite(w) & (w != 0) & np.isfinite(got)
    sp = np.spacing(np.abs(w[fin])).astype(want.dtype)
    return float(np.max(np.abs(got[fin].astype(want.dtype) - want[fin]) / sp))


@pytest.mark.parametrize("dt", ["f32", "f64"])
def test_tanh_sin_cos_pow_accuracy(dt):
    # The worst cases measured are in decision 0021: f32 tanh 1.31 ulps and sin and cos 0.79 over every f32 input,
    # pow 0.5; f64 tanh 1.30, sin and cos 0.77, pow 1.17, sampled. The bounds leave a little room for other samples.
    import numpy as np

    np_t = np.float32 if dt == "f32" else np.float64
    wide = np.float64 if dt == "f32" else np.longdouble  # x86-64's 80-bit long double: 11 more bits than f64
    extra = 0.0 if dt == "f32" or np.finfo(np.longdouble).nmant >= 63 else 0.5  # elsewhere, libm's own half ulp
    xs, ys = maths_inputs(dt)
    px = np.exp(np.random.default_rng(8).uniform(-20, 20, len(xs))).astype(np_t)
    px[::5] = -px[::5]  # negative x, with y an integer at the same places
    t, s, c, p = run_maths(dt, xs, ys)
    x, y, pxw = xs.astype(wide), ys.astype(wide), px.astype(wide)
    with np.errstate(all="ignore"):
        assert ulps_of(np_t, t, np.tanh(x)) <= (1.35 if dt == "f32" else 1.35) + extra
        assert ulps_of(np_t, s, np.sin(x)) <= 0.8 + extra
        assert ulps_of(np_t, c, np.cos(x)) <= 0.8 + extra
        _, _, _, p = run_maths(dt, px, ys)
        assert ulps_of(np_t, p, np.power(pxw, y)) <= (0.51 if dt == "f32" else 1.2) + extra
    assert np.isnan(p[(px < 0) & (ys != np.floor(ys))]).all()


@pytest.mark.parametrize("dt", ["f32", "f64"])
def test_tanh_sin_cos_pow_special_values(dt):
    # C's rules, as the CPU's tensor operations follow them: bit for bit (NaN with NaN, signed zeros) with NumPy in a
    # wider type wherever the result is exact in dt (0, inf, NaN, 1, 8, 0.0625 ...), within the bounds above elsewhere.
    import itertools

    import numpy as np

    np_t = np.float32 if dt == "f32" else np.float64
    sp = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 3.0, -3.0, 0.25, 10.0, np.inf, -np.inf, np.nan]
    pairs = np.array(list(itertools.product(sp, sp)), dtype=np_t)
    xs, ys = pairs[:, 0], pairs[:, 1]
    t, s, c, p = run_maths(dt, xs, ys)
    wide = np.float64 if dt == "f32" else np.longdouble
    x, y = xs.astype(wide), ys.astype(wide)
    with np.errstate(all="ignore"):
        for got, ww in [(p, np.power(x, y)), (t, np.tanh(x)), (s, np.sin(x)), (c, np.cos(x))]:
            w = ww.astype(np_t)
            exact = np.isnan(ww) | (w.astype(wide) == ww)
            same = (got.view(np.uint8) == w.view(np.uint8)).reshape(len(xs), -1).all(1) | (np.isnan(got) & np.isnan(w))
            assert same[exact].all(), (xs[~same], ys[~same], got[~same], w[~same])
            assert ulps_of(np_t, got[~exact], ww[~exact]) <= 1.35


def test_pow_integer_powers_exact():
    # Integer y from 2 to 64 goes through repeated squaring in double-double, so a result that fits in a double is
    # exactly that double, and every other one is the double nearest the exact power (Python's int to float).
    import numpy as np

    xs, ys = np.array([(a, b) for a in range(-30, 31) for b in range(2, 21)], dtype=np.float64).T
    _, _, _, p = run_maths("f64", xs, ys)
    want = np.array([float(int(a) ** int(b)) for a, b in zip(xs, ys)])
    assert (p == want).all(), (xs[p != want], ys[p != want])


def test_ptx_of_the_maths(tmp_path):
    src = (
        "@kernel\nfn k(x: Tensor<f32>, y: Tensor<f64>) {\n    let i = global_id(0)\n"
        "    x[i] = tanh(x[i]) + sin(x[i]) + cos(x[i]) + pow(x[i], 1.5)\n"
        "    y[i] = tanh(y[i]) + sin(y[i]) + cos(y[i]) + pow(y[i], y[i])\n}\nfn main() {}\n"
    )
    p = ptx(src, tmp_path)
    for f in ["tanh", "sin", "cos", "pow"]:
        for t in ["f32", "f64"]:
            assert f"nlsd_std_Dgpu_D{f}__{t}" in p
    assert "nlsd_std_Dgpu_Drem__pio2__f64" in p  # huge arguments
    mine = "".join(p[i : p.index("\n}\n", i)] for i in range(len(p)) if p.startswith(".visible .entry nlsk_k", i))
    assert mine and "fma" not in mine
