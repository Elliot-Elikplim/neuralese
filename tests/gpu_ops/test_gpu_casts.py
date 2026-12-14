"""Conversions between element types on GPU tensors (docs/decisions/0041-gpu-conversions.md).

x.f32(), x.bf16() and the others between f32, f64, i32, i64, f16, bf16, f8e4m3 and f8e5m2 run as one kernel on a GPU
tensor. There is no GPU here: NLS_FUSE_CPU=1 sends CPU tensors through the same kernels, run on the CPU path, and
their results are compared with the CPU's own conversions bit for bit, over random values, every special value and
the halfway cases where rounding twice would go wrong. The fake driver checks the launch on a GPU tensor, and the
PTX is read as text.
"""

import os
import subprocess

import ml_dtypes
import numpy as np
import pytest
from gpu_ops_support import fake  # noqa: F401  (fake is a fixture: the stand-in driver, built once)
from gpu_ops_support import run as run_fake

from neuralese.compiler import build

TYPES = ["f32", "f64", "i32", "i64", "f16", "bf16", "f8e4m3", "f8e5m2"]
NARROW = {
    "f16": np.float16,
    "bf16": ml_dtypes.bfloat16,
    "f8e4m3": ml_dtypes.float8_e4m3fn,
    "f8e5m2": ml_dtypes.float8_e5m2,
}


def run(src, **env):
    exe = build(src, compiler="auto")
    r = subprocess.run([exe], capture_output=True, text=True, timeout=600, env={**os.environ, **env})
    return r.stdout, r.stderr, r.returncode


def both(src):
    plain = run(src)
    fused = run(src, NLS_FUSE_CPU="1")
    assert plain[2] == 0, plain[1]
    assert fused[2] == 0, fused[1]
    return plain[0], fused[0]


KERNELS = """
@kernel
fn from32(b: Tensor<i32>, y: Tensor<f32>) {
    let i = global_id(0)
    if i < len(b) { y[i] = f32_from_bits(b[i]) }
}

@kernel
fn from64(b: Tensor<i64>, y: Tensor<f64>) {
    let i = global_id(0)
    if i < len(b) { y[i] = f64_from_bits(b[i]) }
}

@kernel
fn bits32(y: Tensor<f32>, b: Tensor<i32>) {
    let i = global_id(0)
    if i < len(y) { b[i] = f32_bits(y[i]) }
}

@kernel
fn bits64(y: Tensor<f64>, b: Tensor<i64>) {
    let i = global_id(0)
    if i < len(y) { b[i] = f64_bits(y[i]) }
}

fn blocks(n: int) -> int { return (n + 255) / 256 }

fn f32_of(b: Tensor<i64>) -> Tensor<f32> {
    let b32: Tensor<i32> = b.i32()
    let y: Tensor<f32> = Tensor.zeros([b.numel()])
    from32.launch(blocks(b.numel()), 256, b32, y)
    return y
}

fn f64_of(b: Tensor<i64>) -> Tensor<f64> {
    let y: Tensor<f64> = Tensor.zeros([b.numel()])
    from64.launch(blocks(b.numel()), 256, b, y)
    return y
}

fn show32(y: Tensor<f32>) {
    let b: Tensor<i32> = Tensor.zeros([y.numel()])
    bits32.launch(blocks(y.numel()), 256, y, b)
    print(b.to_list())
}

fn show64(y: Tensor<f64>) {
    let b: Tensor<i64> = Tensor.zeros([y.numel()])
    bits64.launch(blocks(y.numel()), 256, y, b)
    print(b.to_list())
}
"""

# `.to("cpu")` marks the program as one that uses the GPU, which is when conversions get kernels.
GPU = '    let gpu_mark: Tensor<f32> = Tensor.zeros([1]).to("cpu")\n'


def show(t, x):
    """A statement printing tensor x of type t losslessly: narrow values as the bits of their f32 (dec is exact)."""
    if t in NARROW or t == "f32":
        return f"    show32(({x}).f32())\n" if t != "f32" else f"    show32({x})\n"
    if t == "f64":
        return f"    show64({x})\n"
    return f"    print(({x}).to_list())\n"


def lit(vals):
    return "Tensor.from([" + ", ".join(str(int(v)) for v in vals) + "])"


def f32_bits(vals):
    return np.asarray(vals, dtype=np.float32).view(np.int32).astype(np.int64)


def f64_bits(vals):
    return np.asarray(vals, dtype=np.float64).view(np.int64)


def ties(t, lo, hi, n, rng):
    """f64 values halfway between neighbours of narrow type t, and one f64 unit to either side, with magnitudes in
    [2^lo, 2^hi): where rounding to f32 first, to nearest, then to t would go wrong."""
    e = rng.uniform(lo, hi, n)
    v = (np.exp2(e) * rng.choice([-1, 1], n)).astype(NARROW[t]).astype(np.float64)
    up = np.nextafter(v.astype(NARROW[t]), np.array(np.inf, dtype=NARROW[t])).astype(np.float64)
    mid = (v + up) / 2
    out = np.concatenate([mid, np.nextafter(mid, np.inf), np.nextafter(mid, -np.inf)])
    return out[np.isfinite(out)]


RANGES = {"f16": (-26, 16), "bf16": (-134, 127), "f8e4m3": (-10, 9), "f8e5m2": (-17, 16)}


def sources(rng):
    """For each source type: the statement making `all` (every kind of value) and `fit` (values every integer type
    takes), both CPU tensors of that type."""
    specials64 = [
        0.0,
        -0.0,
        np.inf,
        -np.inf,
        np.nan,
        -np.nan,
        1.0,
        -1.0,
        0.5,
        1e-300,
        -1e-300,
        5e-324,
        1e300,
        3.4028235677973366e38,
        3.4028235677973366e38 * 1.0000001,
        65504.0,
        65520.0,
        65519.99,
        448.0,
        464.0,
        463.99,
        480.0,
        57344.0,
        61440.0,
        61439.0,
        2.0**-24,
        2.0**-25,
        2.0**-25 * 1.0000001,
        2.0**-149,
        2.0**-150,
        2.0**-133,
        2.0**-134,
        2.0**-134 * 1.000001,
        2.0**-9,
        2.0**-10,
        2.0**-10 * 1.0001,
        2.0**-16,
        2.0**-17,
        2.0**-17 * 1.0001,
    ]
    tie64 = np.concatenate([ties(t, *RANGES[t], 300, rng) for t in NARROW])
    rand64 = np.exp2(rng.uniform(-150, 130, 1500)) * rng.choice([-1, 1], 1500) * rng.uniform(1, 2, 1500)
    all64 = np.concatenate([np.array(specials64), tie64, rand64])
    fit64 = np.concatenate(
        [
            [0.0, -0.0, 2147483647.9, -2147483648.9, 2147483647.0, -2147483648.0, 0.99, -0.99],
            rng.uniform(-2.1e9, 2.1e9, 300),
            rng.uniform(-100, 100, 300),
        ]
    )
    with np.errstate(over="ignore"):
        all32 = np.concatenate(
            [all64.astype(np.float32), rng.integers(-(2**31), 2**31, 3000).astype(np.int32).view(np.float32)]
        )
    fit32 = np.concatenate([[2147483520.0, -2147483520.0, 0.75, -0.75], fit64[8:].astype(np.float32)])
    fit32 = fit32[np.abs(fit32) < 2147483648.0]
    ints = [
        0,
        1,
        -1,
        2047,
        2049,
        2051,
        4097,
        4099,
        2**24 + 1,
        2**31 - 1,
        -(2**31),
        255,
        257,
        259,
        271,
        272,
        273,
        464,
        465,
        479,
        480,
        481,
        61439,
        61440,
        61441,
        65519,
        65520,
        65521,
        2**53 + 1,
    ]
    ints64 = ints + [
        2**63 - 1,
        -(2**63),
        2**62 + 2**54,
        2**62 + 2**54 + 1,
        3 * 2**52 + 2**49,
        -(3 * 2**60 + 2**56),
        2**55 + 2**47 * 3,
        2**40 + 2**32,
    ]
    i32s = np.concatenate(
        [
            [v for v in ints if -(2**31) <= v < 2**31],
            rng.integers(-(2**31), 2**31, 1000),
            rng.integers(-5000, 5000, 500),
        ]
    )
    shifts = rng.integers(0, 62, 1000)
    i64s = np.concatenate(
        [ints64, [int(v) >> int(s) for v, s in zip(rng.integers(-(2**63), 2**63 - 1, 1000, dtype=np.int64), shifts)]]
    )
    src = {
        "f32": (f"f32_of({lit(f32_bits(all32))})", f"f32_of({lit(f32_bits(fit32))})"),
        "f64": (f"f64_of({lit(f64_bits(all64))})", f"f64_of({lit(f64_bits(fit64))})"),
        "i32": (f"{lit(i32s)}.i32()", f"{lit(i32s)}.i32()"),
        "i64": (f"{lit(i64s)}", f"{lit(i64s[np.abs(i64s.astype(np.float64)) < 2.0**31])}"),
    }
    for t, ty in NARROW.items():
        codes = rng.integers(0, 2 ** (8 * np.dtype(ty).itemsize), 3000 if np.dtype(ty).itemsize == 2 else 256)
        if np.dtype(ty).itemsize == 1:
            codes = np.arange(256)
        vals = codes.astype(np.uint16 if np.dtype(ty).itemsize == 2 else np.uint8).view(ty).astype(np.float32)
        fit = vals[np.isfinite(vals) & (np.abs(vals) < 2.0**31)]
        src[t] = (f"f32_of({lit(f32_bits(vals))}).{t}()", f"f32_of({lit(f32_bits(fit))}).{t}()")
    return src


@pytest.mark.parametrize("s", TYPES)
def test_conversions_match_the_cpu_bit_for_bit(s):
    src = sources(np.random.default_rng(TYPES.index(s) + 7))[s]
    body = f"    let all: Tensor<{s}> = {src[0]}\n    let fit: Tensor<{s}> = {src[1]}\n"
    for t in TYPES:
        if t == s:
            continue
        x = "fit" if t in ("i32", "i64") else "all"
        body += show(t, f"{x}.{t}()")
        body += show(t, f"{x}.reshape([1, {x}.numel()]).{t}().reshape([{x}.numel()])")
    plain, fused = both(KERNELS + "fn main() {\n" + GPU + body + "}\n")
    assert plain.count("\n") == 2 * (len(TYPES) - 1)
    for a, b in zip(plain.splitlines(), fused.splitlines()):
        assert a == b


# Rounding an f64 to f32 first, to nearest, and then to bf16 would make 1 + 2^-8 + 2^-30 into 1 (a tie at f32, then
# ties to even); once, it is 1 + 2^-7. Likewise 272 + 10^-7 into f8e4m3 is 288, not 256, and 2^62 + 2^54 + 1 into
# bf16 is 2^62 + 2^55, though its nearest f64 is a tie. The kernel's f32 rounding to odd keeps them.
DOUBLE_ROUNDING = """
fn main() {
    let gpu_mark: Tensor<f32> = Tensor.zeros([1]).to("cpu")
    let x: Tensor<f64> = Tensor.from([1.0 + 0.00390625 + 0.000000000931322574615478515625, -(272.0 + 0.0000001)])
    print(x.bf16().f32().to_list())
    print(x.f8e4m3().f32().to_list())
    let i: Tensor<i64> = Tensor.from([4611686018427387904 + 18014398509481984 + 1])
    print(i.bf16().f32().to_list())
}
"""


def test_no_double_rounding():
    plain, fused = both(DOUBLE_ROUNDING)
    assert plain == fused
    assert plain.splitlines()[0] == "[1.0078125, -272.0]"
    assert plain.splitlines()[1] == "[1.0, -288.0]"
    assert plain.splitlines()[2] == f"[{float(2**62 + 2**55)}]"


FAILS = """
fn main() {
    let gpu_mark: Tensor<f32> = Tensor.zeros([1]).to("cpu")
    let x: Tensor<SRC> = VALUES
    let y = x.DST()
    print(y.to_list())
}
"""


@pytest.mark.parametrize(
    "src, values, dst",
    [
        ("f32", "Tensor.from([1.0, -2147483648.0])", "i32"),  # the CPU's bound for an f32 leaves out -2^31 itself
        ("f32", "Tensor.from([1.0, 2147483648.0])", "i32"),
        ("f64", "Tensor.from([1.0, -2147483649.0])", "i32"),
        ("f64", "(Tensor.from([0.0]) / Tensor.from([0.0])).f64()", "i64"),
        ("f32", "Tensor.from([9223372036854775808.0])", "i64"),
        ("f64", "(Tensor.from([1.0]) / Tensor.from([0.0])).f64()", "i32"),
        ("i64", "Tensor.from([2147483648])", "i32"),
        ("i64", "Tensor.from([-2147483649])", "i32"),
        ("bf16", "Tensor.from([3.0e9]).bf16()", "i32"),
        ("f16", "(Tensor.from([0.0]) / Tensor.from([0.0])).f16()", "i64"),
    ],
)
def test_values_that_do_not_fit_stop_as_on_the_cpu(src, values, dst):
    prog = FAILS.replace("SRC", src).replace("VALUES", values)
    prog = prog.replace("DST", dst)
    plain = run(prog)
    fused = run(prog, NLS_FUSE_CPU="1")
    assert plain[2] == fused[2] == 101, (plain, fused)
    assert f"a value does not fit in {dst} (or is not a number)" in plain[1]
    assert plain[1] == fused[1]


def test_values_at_the_bounds_that_fit():
    prog = """
fn main() {
    let gpu_mark: Tensor<f32> = Tensor.zeros([1]).to("cpu")
    let x: Tensor<f64> = Tensor.from([-2147483648.9, 2147483647.9, -0.5])
    print(x.i32().to_list())
    let y: Tensor<f32> = Tensor.from([-9223372036854775808.0, 2147483520.0]).f32()
    print(y.i64().to_list())
    print(y.slice(0, 1, 2).i32().to_list())
}
"""
    plain, fused = both(prog)
    assert plain == fused
    assert plain.splitlines() == ["[-2147483648, 2147483647, 0]", "[-9223372036854775808, 2147483520]", "[2147483520]"]


GPU_PROG = """
fn main() {
    let x: Tensor<f32> = (Tensor.arange(1000).f32() * 0.37).sin().to("cuda")
    let b = x.bf16()
    let h = b.f16()
    let d = h.f64()
    let i = (d * 100.0).i64()
    let same = d.f64()
    print(b.device(), h.device(), d.device(), i.device(), same.device())
    print(b.shape(), i.shape())
}
"""


def test_launches_on_a_gpu(fake):  # noqa: F811
    out, err, code = run_fake(GPU_PROG, fake, FAKE_CUDA_LOG="1")
    assert code == 0, err
    assert out.splitlines() == ["cuda:0 cuda:0 cuda:0 cuda:0 cuda:0", "[1000] [1000]"]
    launches = [
        line.removesuffix(" stream 0")
        for line in err.splitlines()
        if line.startswith(("launch nlsk_fuse", "launch nlsk_cast"))
    ]
    # bf16, f16 and f64 a thread per element; then d * 100.0, four elements a thread; then i64. d.f64() is d itself
    grids = [line.split(" grid ")[1] for line in launches]
    assert grids == ["4 1 1 block 256 1 1"] * 3 + ["1 1 1 block 256 1 1", "4 1 1 block 256 1 1"], err
