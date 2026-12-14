"""std.gpu's own matrix product (docs/decisions/0016-own-gemm.md) on a machine without a GPU.

The kernels run on the CPU path (decision 0014), which is compiled from the same checked kernel code as the PTX, with
the same rounding: every element of c is the fma of its k products in order. So the results are checked bit for bit
against that sum worked out here, on shapes that leave ragged tiles on every side, with batches on one side or both,
and with grids too small for the shape, so blocks loop. The fake driver checks what the runtime launches for
`t.matmul` when cuBLAS is off, and the PTX is checked for the shared tiles, the barriers and fma.rn. Speed needs a
GPU: bench/gemm/run.py measures it against cuBLAS there.
"""

import ast
import fractions
import math

import numpy as np
import pytest
import test_gpu

fake = test_gpu.fake  # the stand-in driver and cuBLAS, built once per session
fake_blas = test_gpu.fake_blas
run = test_gpu.run
ptx = test_gpu.ptx
type_error = test_gpu.type_error


def f32_round(q):
    """The f32 nearest to the rational q, ties to even."""
    x = np.float32(float(q))
    best = None
    for c in (np.nextafter(x, np.float32(-np.inf)), x, np.nextafter(x, np.float32(np.inf))):
        if not np.isfinite(c):
            continue
        d = abs(fractions.Fraction(float(c)) - q)
        key = (d, int(np.frombuffer(c.tobytes(), np.uint32)[0]) & 1)
        if best is None or key < best[0]:
            best = (key, c)
    return best[1]


def _fma(x, y, z):
    """x * y + z rounded once: math.fma from Python 3.13, else exactly with fractions (float() rounds to nearest)."""
    if hasattr(math, "fma"):
        return math.fma(x, y, z)
    return float(fractions.Fraction(x) * fractions.Fraction(y) + fractions.Fraction(z))


def fma_sum(a, b, dt):
    """c[i, j] = fma(a[i, l], b[l, j], c[i, j]) for l in order, from 0, rounded as dt."""
    m, k = a.shape
    n = b.shape[1]
    c = np.zeros((m, n), dtype=np.float64)
    for i in range(m):
        for j in range(n):
            acc = 0.0
            for l in range(k):
                if dt == "f64":
                    acc = _fma(float(a[i, l]), float(b[l, j]), acc)
                else:
                    q = fractions.Fraction(float(a[i, l])) * fractions.Fraction(float(b[l, j]))
                    acc = float(f32_round(q + fractions.Fraction(acc)))
            c[i, j] = acc
    return c


# The kernels: the element type and the kernel's name in std.gpu, with the side of the tiles it works in.
KERNELS = {
    "f64": ("f64", "matmul_f64", 64),
    "f32": ("f32", "matmul_f32", 64),
    "f32_t128": ("f32", "matmul_f32_t128", 128),
}


def program(kern, m, n, k, ba, bb, grid=None):
    """Launch one of std.gpu's kernels on CPU tensors: a is [ba, m, k] (ba 0 for no batch axis), b is [bb, k, n]."""
    dt, name, tile = KERNELS[kern]
    batch = max(ba, bb, 1)
    sa = m * k if ba else 0
    sb = k * n if bb else 0
    if grid is None:
        grid = [(n + tile - 1) // tile, (m + tile - 1) // tile, batch]
    return f"""
import std.gpu as gpu
fn main() {{
    let a: Tensor<{dt}> = (Tensor.arange({max(ba, 1) * m * k}).{dt}() * 0.37 + 0.1).sin()
    let b: Tensor<{dt}> = (Tensor.arange({max(bb, 1) * k * n}).{dt}() * 0.53 - 0.2).cos() * 3.0
    let c: Tensor<{dt}> = Tensor.zeros([{batch * m * n}])
    gpu.{name}.launch({grid}, [16, 16, 1], a, b, c, {m}, {n}, {k}, {sa}, {sb}, {batch})
    print(a.to_list())
    print(b.to_list())
    print(c.to_list())
}}
"""


CASES = [
    # kernel, m, n, k, batches of a and b
    ("f64", 1, 1, 1, 0, 0),
    ("f64", 70, 65, 33, 0, 0),  # ragged in m, n and k
    ("f64", 64, 64, 16, 0, 0),  # exactly one tile
    ("f64", 5, 130, 17, 3, 3),
    ("f64", 9, 7, 40, 2, 0),  # b shared by every batch
    ("f64", 9, 7, 40, 0, 2),  # a shared by every batch
    ("f32", 37, 41, 29, 0, 0),
    ("f32", 3, 66, 18, 2, 2),
    ("f32_t128", 37, 41, 29, 0, 0),  # one ragged tile, k ragged against the step of 8
    ("f32_t128", 130, 70, 9, 2, 2),  # past one tile in m
    ("f32_t128", 6, 129, 16, 0, 2),  # past one tile in n, k two whole steps, a shared by every batch
]


@pytest.mark.parametrize("kern, m, n, k, ba, bb", CASES)
def test_kernel_is_the_fma_sum(fake, kern, m, n, k, ba, bb):
    dt = KERNELS[kern][0]
    out, err, code = run(program(kern, m, n, k, ba, bb), fake)
    assert code == 0, err
    a, b, c = (np.array(ast.literal_eval(s), dtype=np.float64) for s in out.splitlines())
    batch = max(ba, bb, 1)
    a = a.reshape(max(ba, 1), m, k)
    b = b.reshape(max(bb, 1), k, n)
    c = c.reshape(batch, m, n)
    for z in range(batch):
        want = fma_sum(a[z if ba else 0], b[z if bb else 0], dt)
        assert np.array_equal(c[z], want), (z, np.abs(c[z] - want).max())


def test_short_grid_loops_over_tiles_and_batches(fake):
    # One block for a 3 x 2 grid of tiles and 3 batches: it loops over all of them.
    out, err, code = run(program("f64", 150, 100, 20, 3, 3, grid=[1, 1, 1]), fake)
    assert code == 0, err
    a, b, c = (np.array(ast.literal_eval(s), dtype=np.float64) for s in out.splitlines())
    a, b, c = a.reshape(3, 150, 20), b.reshape(3, 20, 100), c.reshape(3, 150, 100)
    for z in range(3):
        assert np.allclose(c[z], a[z] @ b[z], rtol=1e-12, atol=1e-12)


def test_edges_stay_clean(fake):
    # Past the edges the tiles hold 0, so an infinity in a row of a reaches only that row of c.
    src = """
import std.gpu as gpu
fn main() {
    let a: Tensor<f32> = Tensor.ones([3 * 5])
    a.set(7, 1.0 / 0.0)
    let b: Tensor<f32> = Tensor.ones([5 * 2])
    let c: Tensor<f32> = Tensor.zeros([3 * 2])
    gpu.matmul_f32.launch([1, 1, 1], [16, 16, 1], a, b, c, 3, 2, 5, 0, 0, 1)
    print(c.to_list())
}
"""
    out, err, code = run(src, fake)
    assert code == 0, err
    assert out.strip() == "[5.0, 5.0, inf, inf, 5.0, 5.0]"


@pytest.mark.parametrize("dt", ["f32", "f64"])
def test_runtime_launch_without_cublas(fake, fake_blas, dt):
    # t.matmul with cuBLAS off: 16 x 16 threads, one block per 64 x 64 tile, batches along z.
    src = f"""
fn main() {{
    let a: Tensor<{dt}> = Tensor.arange(130 * 3).{dt}().reshape([130, 3]) - 50.0
    let b: Tensor<{dt}> = Tensor.arange(3 * 70).{dt}().reshape([3, 70]) * 0.25
    print(a.to("cuda").matmul(b.to("cuda")).to("cpu").equal(a.matmul(b)))
    let ba: Tensor<{dt}> = Tensor.arange(2 * 3 * 4).{dt}().reshape([2, 3, 4])
    let bb: Tensor<{dt}> = Tensor.arange(2 * 4 * 5).{dt}().reshape([2, 4, 5]) - 7.0
    print(ba.to("cuda").matmul(bb.to("cuda")).to("cpu").equal(ba.matmul(bb)))
}}
"""
    out, err, code = run(src, fake, NLS_CUDA_LIBS=fake_blas, NLS_CUBLAS="off", FAKE_CUDA_LOG="1")
    assert code == 0, err
    assert out.splitlines() == ["true", "true"]
    assert "cublas" not in err
    assert f"launch nlsk_std_Dgpu_Dmatmul__{dt} grid 2 3 1 block 16 16 1" in err
    assert f"launch nlsk_std_Dgpu_Dmatmul__{dt} grid 1 1 2 block 16 16 1" in err


def test_short_grid_loops_with_big_tiles(fake):
    # The 128 x 128 kernel with one block for a 2 x 2 grid of tiles and 2 batches.
    out, err, code = run(program("f32_t128", 140, 150, 12, 2, 2, grid=[1, 1, 1]), fake)
    assert code == 0, err
    a, b, c = (np.array(ast.literal_eval(s), dtype=np.float64) for s in out.splitlines())
    a, b, c = a.reshape(2, 140, 12), b.reshape(2, 12, 150), c.reshape(2, 140, 150)
    for z in range(2):
        assert np.allclose(c[z], a[z] @ b[z], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "batch, n, launch",
    [
        (51, 128, "nlsk_std_Dgpu_Dmatmul__f32 grid 2 2 51"),
        (52, 128, "nlsk_std_Dgpu_Dmatmul__f32__t128 grid 1 1 52"),
        (52, 64, "nlsk_std_Dgpu_Dmatmul__f32 grid 1 2 52"),
    ],
)
def test_runtime_picks_big_tiles_when_they_fill_the_gpu(fake, fake_blas, batch, n, launch):
    # The fake GPU has 26 multiprocessors: 52 tiles of 128 x 128 (two for each) take the big kernel, 51 do not, and
    # neither does a product 64 wide, where a 128-wide tile would work out twice the columns it needs.
    src = f"""
fn main() {{
    let a: Tensor<f32> = (Tensor.arange({batch} * 128 * 2).f32() * 0.001).reshape([{batch}, 128, 2])
    let b: Tensor<f32> = (Tensor.arange({batch} * 2 * {n}).f32() * 0.002 - 7.0).reshape([{batch}, 2, {n}])
    print(a.to("cuda").matmul(b.to("cuda")).to("cpu").allclose(a.matmul(b), 1e-5, 1e-5))
}}
"""
    out, err, code = run(src, fake, NLS_CUDA_LIBS=fake_blas, NLS_CUBLAS="off", FAKE_CUDA_LOG="1")
    assert code == 0, err
    assert out == "true\n"
    assert f"launch {launch} block 16 16 1" in err


def test_ptx_has_tiles_barriers_and_fma(tmp_path):
    text = ptx("import std.gpu\nfn main() { }\n", tmp_path)
    for dt, size in (("f32", 4), ("f64", 8)):
        start = text.index(f".visible .entry nlsk_std_Dgpu_Dmatmul__{dt}(")
        body = text[start : text.index("\n}", start)]
        assert f"_ta[{1040 * size}];" in body and f"_tb[{1024 * size}];" in body  # the two shared tiles
        assert body.count("bar.sync 0") == 2
        assert body.count(f"fma.rn.{dt}") == 16


def test_fma_in_a_kernel(fake, tmp_path):
    src = """
@kernel
fn k(x: Tensor<f32>, y: Tensor<f64>) {
    x[0] = fma(x[0], x[1], x[2])
    y[0] = fma(y[0], 3, 1.0)
}

fn main() {
    let x: Tensor<f32> = Tensor.zeros([3])
    x.set(0, 8388609.0 / 8388608.0)
    x.set(1, 8388607.0 / 8388608.0)
    x.set(2, -1.0)
    let y: Tensor<f64> = Tensor.ones([1])
    k.launch(1, 1, x, y)
    print(x.to_list()[0] * 70368744177664.0, y.to_list()[0])
}
"""
    # (1 + 2^-23)(1 - 2^-23) - 1 = -2^-46: fma keeps it; the product rounded first would be 1, giving 0.
    out, err, code = run(src, fake)
    assert code == 0, err
    assert out.split() == ["-1.0", "4.0"]
    text = ptx(src, tmp_path)
    assert "fma.rn.f32" in text and "fma.rn.f64" in text


@pytest.mark.parametrize(
    "call, msg",
    [
        ("fma(x[0], x[1])", r"fma\(\) takes three values"),
        ("f32(fma(len(x), len(x), 1))", r"fma\(\) needs floats, found int"),
        ("fma(x[0], 2.0, f64(1.0))", r"cannot use fma\(\) on f32 and float"),
    ],
)
def test_fma_errors(call, msg):
    src = f"""
@kernel
fn k(x: Tensor<f32>) {{
    x[0] = {call}
}}

fn main() {{ }}
"""
    type_error(src, msg)
