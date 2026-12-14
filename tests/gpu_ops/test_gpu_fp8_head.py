"""std.nn's FP8 vocabulary head (docs/decisions/0033-fp8-head.md): tensorwise quantization and the scaled FP8 product.

There is no GPU here. The kernels run on the CPU path (decision 0014), which emulates FP8 tensor cores with exact
products added in f32. Quantization is compared bit for bit with fp8.py's recipe worked out in NumPy and ml_dtypes;
the product exactly on values whose sums and scales are exact, and within a bound on random values. The fake driver
checks the launches and the message on a GPU without FP8 tensor cores.
"""

import ast

import ml_dtypes
import numpy as np
import pytest
from gpu_ops_support import fake, run  # noqa: F401  (fake is a fixture: the stand-in driver, built once)

E4M3 = ml_dtypes.float8_e4m3fn


def quantized(x):
    """fp8.py's quantize_tensor in NumPy: scale = max(amax, 1e-12) / 448, q = clamp(x / scale, -448, 448) in e4m3."""
    x = np.asarray(x, dtype=np.float32)
    amax = np.float32(np.max(np.abs(x))) if x.size else np.float32(0)
    scale = np.maximum(amax, np.float32(1e-12)) / np.float32(448)
    q = np.clip(x / scale, np.float32(-448), np.float32(448)).astype(E4M3)
    return q.astype(np.float64), float(scale)


@pytest.mark.parametrize("n, mult", [(1000, 3.0), (70000, 0.01), (5, 0.0)])
def test_quantize_matches_fp8_py(fake, n, mult):  # noqa: F811
    # 70000 elements take two parts of the amax; all zeros take the 1e-12 floor
    src = f"""
import std.nn
fn main() {{
    let x = (Tensor.rand([{n}], 11) * 2.0 - 1.0) * {mult}
    let f = nn.quantize_e4m3(x)
    print(x.to_list())
    print(f.q.f32().to_list())
    print(f.scale.to_list())
    print(f.q.shape())
}}
"""
    out, err, code = run(src, fake)
    assert code == 0, err
    lines = out.splitlines()
    x = np.array(ast.literal_eval(lines[0]), dtype=np.float32)
    q, scale = quantized(x)
    assert np.array_equal(np.array(ast.literal_eval(lines[1])), q)
    assert ast.literal_eval(lines[2]) == [scale]
    assert lines[3] == f"[{n}]"


def product_program(a, b):
    m, k = a.shape
    n = b.shape[0]
    fa = ", ".join(repr(float(v)) for v in a.ravel())
    fb = ", ".join(repr(float(v)) for v in b.ravel())
    return f"""
import std.nn
fn main() {{
    let a: Tensor<f32> = Tensor.from([{fa}])
    let b: Tensor<f32> = Tensor.from([{fb}])
    let fa = nn.quantize_e4m3(a.reshape([{m}, {k}]))
    let fb = nn.quantize_e4m3(b.reshape([{n}, {k}]))
    let c = nn.fp8_matmul_t(fa, fb)
    print(c.shape())
    print(c.f32().to_list())
    print(fa.q.f32().to_list())
    print(fb.q.f32().to_list())
    print(fa.scale.to_list())
    print(fb.scale.to_list())
}}
"""


def product(fake, a, b):  # noqa: F811
    out, err, code = run(product_program(a, b), fake)
    assert code == 0, err
    lines = out.splitlines()
    m, n = a.shape[0], b.shape[0]
    assert lines[0] == f"[{m}, {n}]"
    c, qa, qb = (np.array(ast.literal_eval(s), dtype=np.float64) for s in lines[1:4])
    sa, sb = ast.literal_eval(lines[4])[0], ast.literal_eval(lines[5])[0]
    return c.reshape(m, n), qa.reshape(a.shape), qb.reshape(b.shape), sa, sb


@pytest.mark.parametrize("m, n, k", [(5, 9, 3), (70, 66, 40), (64, 128, 96)])
def test_product_is_exact_where_every_step_is(fake, m, n, k):  # noqa: F811
    # Whole numbers up to 5 and one 7, so each scale is 7 / 448 = 1/64 and every quantized value (a multiple of 64 up
    # to 448), product, sum and rescaling is exact: c is the exact product rounded once to bf16
    rng = np.random.default_rng(m + n + k)
    a = rng.integers(-5, 6, size=(m, k)).astype(np.float32)
    b = rng.integers(-5, 6, size=(n, k)).astype(np.float32)
    a[0, 0] = b[0, 0] = 7
    c, _, _, sa, sb = product(fake, a, b)
    assert sa == sb == 1 / 64
    want = (a.astype(np.float64) @ b.T.astype(np.float64)).astype(np.float32).astype(ml_dtypes.bfloat16)
    assert np.array_equal(c, want.astype(np.float64))


def test_product_within_the_bound_on_random_values(fake):  # noqa: F811
    # The quantized operands' products are exact in f32 and their sum is within k f32 roundings; scaling adds one more
    # and c is rounded once to bf16: within half a bf16 unit of the exact product of the quantized values, plus that
    rng = np.random.default_rng(5)
    m, n, k = 33, 70, 100
    a = rng.standard_normal((m, k)).astype(np.float32)
    b = (rng.standard_normal((n, k)) * 0.02).astype(np.float32)
    c, qa, qb, sa, sb = product(fake, a, b)
    exact = (qa @ qb.T) * sa * sb
    rounded = exact.astype(np.float32).astype(ml_dtypes.bfloat16)
    ulp = np.abs(np.spacing(np.abs(rounded)).astype(np.float64))
    slack = ulp + (np.abs(qa) @ np.abs(qb).T) * sa * sb * (k + 2) * 2.0**-23
    assert np.all(np.abs(c - exact) <= slack), np.abs(c - exact).max()
    assert np.mean(c == rounded.astype(np.float64)) > 0.9
    # and it is fp8.py's lossy product: within a few percent of the f32 one
    assert np.abs(c - a.astype(np.float64) @ b.T.astype(np.float64)).max() < 0.05 * np.abs(a @ b.T).max()


def test_shapes_are_checked(fake):  # noqa: F811
    src = """
import std.nn
fn main() {
    let a = nn.quantize_e4m3(Tensor.ones([3, 4]))
    let b = nn.quantize_e4m3(Tensor.ones([5, 6]))
    let c = nn.fp8_matmul_t(a, b)
}
"""
    out, err, code = run(src, fake)
    assert code == 101
    assert "fp8_matmul_t: cannot multiply [3, 4] by the transpose of [5, 6]" in err, err


GPU = """
import std.nn
fn main() {
    let x = (Tensor.rand([130 * 64], 3) - 0.5).reshape([130, 64]).to("cuda")
    let w = (Tensor.rand([200 * 64], 4) - 0.5).reshape([200, 64]).to("cuda")
    let c = nn.fp8_matmul_t(nn.quantize_e4m3(x), nn.quantize_e4m3(w))
    print(c.shape())
    print(c.device())
}
"""


def test_launches_on_a_gpu(fake):  # noqa: F811
    out, err, code = run(GPU, fake, FAKE_CUDA_LOG="1", FAKE_CUDA_CC="89")
    assert code == 0, err
    assert out.splitlines() == ["[130, 200]", "cuda:0"]
    launches = [line.removesuffix(" stream 0") for line in err.splitlines() if line.startswith("launch ")]
    assert launches == [
        "launch nlsk_std_Dnn_Dabsmax__part__f32 grid 1 1 1 block 256 1 1",
        "launch nlsk_std_Dnn_Dfp8__scale__f32 grid 1 1 1 block 256 1 1",
        "launch nlsk_std_Dnn_Dquantize__e4m3__f32 grid 33 1 1 block 256 1 1",
        "launch nlsk_std_Dnn_Dabsmax__part__f32 grid 1 1 1 block 256 1 1",
        "launch nlsk_std_Dnn_Dfp8__scale__f32 grid 1 1 1 block 256 1 1",
        "launch nlsk_std_Dnn_Dquantize__e4m3__f32 grid 50 1 1 block 256 1 1",
        "launch nlsk_std_Dnn_Dmm__fp8t__bf16 grid 4 3 1 block 128 1 1",
    ], err


def test_gpus_without_fp8_tensor_cores_are_told(fake):  # noqa: F811
    out, err, code = run(GPU, fake, FAKE_CUDA_CC="86")
    assert code == 101
    assert "uses tensor cores, which need a GPU of compute capability 8.9 or later; GPU 0 is 8.6" in err, err
