"""t.matmul on GPU tensors of f16, bf16, f8e4m3 and f8e5m2, with tensor cores (docs/decisions/0031-gpu-narrow-matmul.md).

There is no GPU here. std.gpu's kernels run on the CPU path (decision 0014), which emulates the fragments and mma with
f32 sums, so they are checked against the CPU's own a.matmul(b): exactly on small whole numbers (every sum is exact in
f32, whatever the order, and both sides round it to the type once), and within a bound on random values. The fake
driver checks what the runtime launches for t.matmul, the capability checks and the messages. Speed needs a GPU.
"""

import ast

import ml_dtypes
import numpy as np
import pytest
from gpu_ops_support import fake, run  # noqa: F401  (fake is a fixture: the stand-in driver, built once)

TYPES = ["f16", "bf16", "f8e4m3", "f8e5m2"]
NP = {
    "f16": np.float16,
    "bf16": ml_dtypes.bfloat16,
    "f8e4m3": ml_dtypes.float8_e4m3fn,
    "f8e5m2": ml_dtypes.float8_e5m2,
}


WHOLE = """
fn whole(n: int, step: float) -> Tensor<f32> { return ((Tensor.arange(n).f32() * step).sin() * 5.5).i32().f32() }
"""


def kernel_program(dt, m, n, k, ba, bb, grid, whole=True):
    """std.gpu's kernel launched on CPU tensors; prints whether c equals the CPU's matmul, or c itself."""
    batch = max(ba, bb, 1)
    sa = m * k if ba else 0
    sb = k * n if bb else 0
    if whole:  # small whole numbers, -5..5: exact in every type
        a = f"whole({max(ba, 1) * m * k}, 0.37)"
        b = f"whole({max(bb, 1) * k * n}, 0.53)"
    else:
        a = f"Tensor.rand([{max(ba, 1) * m * k}], 3) * 2.0 - 1.0"
        b = f"Tensor.rand([{max(bb, 1) * k * n}], 4) * 2.0 - 1.0"
    shape_a = f"[{ba}, {m}, {k}]" if ba else f"[{m}, {k}]"
    shape_b = f"[{bb}, {k}, {n}]" if bb else f"[{k}, {n}]"
    shape_c = f"[{batch}, {m}, {n}]" if (ba or bb) else f"[{m}, {n}]"
    return (
        WHOLE
        + f"""
import std.gpu as gpu
fn main() {{
    let a: Tensor<f32> = {a}
    let b: Tensor<f32> = {b}
    let c = Tensor.zeros([{batch * m * n}]).{dt}()
    gpu.matmul_{dt}.launch({grid}, 128, a.{dt}(), b.{dt}(), c, {m}, {n}, {k}, {sa}, {sb}, {batch})
    let want = a.{dt}().reshape({shape_a}).matmul(b.{dt}().reshape({shape_b}))
    print(c.reshape({shape_c}).f32().equal(want.f32()))
    print(a.{dt}().f32().to_list())
    print(b.{dt}().f32().to_list())
    print(c.f32().to_list())
}}
"""
    )


CASES = [
    # m, n, k, batches of a and b, grid
    (5, 9, 3, 0, 0, [1, 1, 1]),  # one ragged tile, k shorter than a step
    (70, 66, 40, 0, 0, [2, 2, 1]),  # ragged in m, n and k
    (9, 7, 33, 2, 2, [1, 1, 2]),
    (9, 7, 33, 0, 2, [1, 1, 1]),  # a shared by every batch, and a short grid loops over the batches
]


@pytest.mark.parametrize("dt", TYPES)
@pytest.mark.parametrize("m, n, k, ba, bb, grid", CASES)
def test_kernel_is_exact_on_small_whole_numbers(fake, dt, m, n, k, ba, bb, grid):  # noqa: F811
    out, err, code = run(kernel_program(dt, m, n, k, ba, bb, grid), fake)
    assert code == 0, err
    assert out.splitlines()[0] == "true"


@pytest.mark.parametrize("dt", TYPES)
def test_kernel_within_the_bound_on_random_values(fake, dt):  # noqa: F811
    # The products of two values of the type are exact in f32 and so is their sum up to f32's rounding; c is then
    # rounded once to the type. So c is within half a unit in the last place of the type, plus a little for f32,
    # of the exact sum worked out here.
    m, n, k = 20, 17, 70
    out, err, code = run(kernel_program(dt, m, n, k, 0, 0, [1, 1, 1], whole=False), fake)
    assert code == 0, err
    lines = out.splitlines()
    a, b, c = (np.array(ast.literal_eval(s), dtype=np.float64) for s in lines[1:4])
    exact = a.reshape(m, k) @ b.reshape(k, n)
    got = c.reshape(m, n)
    t = NP[dt]
    rounded = exact.astype(np.float32).astype(t).astype(np.float64)
    ulp = np.abs(np.spacing(np.abs(rounded).astype(t)).astype(np.float64))
    slack = ulp + np.abs(exact) * k * 2.0**-23
    assert np.all(np.abs(got - exact) <= slack), np.abs(got - exact).max()
    assert np.mean(got == rounded) > 0.9  # nearly every element is the exact sum rounded


GPU = (
    WHOLE
    + """
fn main() {
    let a = whole(130 * 40, 0.37).reshape([130, 40]).DT()
    let b = whole(40 * 70, 0.53).reshape([40, 70]).DT()
    print(a.to("cuda").matmul(b.to("cuda")).to("cpu").f32().equal(a.matmul(b).f32()))
    let ba = whole(2 * 3 * 4, 0.71).reshape([2, 3, 4]).DT()
    let bb = whole(4 * 5, 0.29).reshape([4, 5]).DT()
    print(ba.to("cuda").matmul(bb.to("cuda")).to("cpu").f32().equal(ba.matmul(bb).f32()))
    let v = whole(4, 1.3).DT()
    print(v.to("cuda").matmul(bb.to("cuda")).to("cpu").f32().equal(v.matmul(bb).f32()))
    print(a.to("cuda").matmul(b.to("cuda")).dtype())
}
"""
)


@pytest.mark.parametrize("dt", TYPES)
def test_matmul_on_gpu_tensors(fake, dt):  # noqa: F811
    # 128 threads a block, one block per 64 x 64 tile of c, batches along z; b shared by both batches
    out, err, code = run(GPU.replace("DT", dt), fake, FAKE_CUDA_LOG="1", FAKE_CUDA_CC="90")
    assert code == 0, err
    assert out.splitlines() == ["true", "true", "true", dt]
    assert f"launch nlsk_std_Dgpu_Dmatmul__{dt} grid 2 3 1 block 128 1 1" in err
    assert f"launch nlsk_std_Dgpu_Dmatmul__{dt} grid 1 1 2 block 128 1 1" in err


@pytest.mark.parametrize(
    "dt, cc, need",
    [("bf16", "75", "8.0"), ("f16", "70", "8.0"), ("f8e4m3", "86", "8.9"), ("f8e5m2", "80", "8.9")],
)
def test_older_gpus_are_told_what_to_do(fake, dt, cc, need):  # noqa: F811
    out, err, code = run(GPU.replace("DT", dt), fake, FAKE_CUDA_CC=cc)
    assert code == 101
    have = f"{cc[0]}.{cc[1]}"
    assert (
        f"panic at line 7: a matrix product of {dt} tensors on the GPU uses tensor cores, which need compute "
        f"capability {need} or later; cuda:0 is {have} (multiply .f32() copies there instead)"
    ) in err, err


def test_f32_matmul_still_runs_on_older_gpus(fake):  # noqa: F811
    # The tensor-core kernels are in std.gpu, which every GPU program has; they have a module of their own, so the
    # rest of the program is not held to their compute capability
    src = """
fn main() {
    let a: Tensor<f32> = Tensor.ones([3, 4]).to("cuda")
    print(a.matmul(a.reshape([4, 3])).to("cpu").to_list())
}
"""
    out, err, code = run(src, fake, FAKE_CUDA_CC="52", NLS_CUBLAS="off")
    assert code == 0, err
    assert out.strip() == "[" + ", ".join(["4.0"] * 9) + "]"


def test_other_types_are_refused(fake):  # noqa: F811
    src = 'fn main() {\n    let a = Tensor.ones([2, 2]).i8().to("cuda")\n    let c = a.matmul(a)\n}\n'
    out, err, code = run(src, fake, FAKE_CUDA_CC="90")
    assert code == 101
    assert (
        "a matrix product on the GPU takes f32 or f64 tensors, or f16, bf16, f8e4m3 or f8e5m2 on tensor cores, not i8"
        in err
    ), err
