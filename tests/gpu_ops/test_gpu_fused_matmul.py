"""std.nn's fused tensor-core products for transformer layers (docs/decisions/0032-fused-matmul.md).

There is no GPU here. The kernels run on the CPU path (decision 0014), which emulates the fragments and mma exactly,
so each fused product is compared bit for bit with its unfused form built from the same pieces: rms_norm, rounding to
bf16, std.gpu's matmul_bf16 kernel (the same tiles, so the same sums in the same order) and silu_mul_bf16. The fake
driver checks what is launched for GPU tensors and the message on an older GPU. Speed needs a GPU.
"""

import pytest
from gpu_ops_support import fake, run  # noqa: F401  (fake is a fixture: the stand-in driver, built once)

HELPERS = """
import std.gpu as gpu
import std.nn

fn rnd(n: int, seed: int) -> Tensor<f32> { return Tensor.rand([n], seed) * 2.0 - 1.0 }

fn whole(n: int, step: float) -> Tensor<f32> { return ((Tensor.arange(n).f32() * step).sin() * 5.5).i32().f32() }

fn count(s: [int]) -> int {
    var n = 1
    for v in s { n *= v }
    return n
}

# a @ b with std.gpu's bf16 kernel launched on CPU tensors, with t.matmul's shapes.
fn mm(a: Tensor<bf16>, b: Tensor<bf16>) -> Tensor<bf16> {
    let sa = a.shape()
    let sb = b.shape()
    let m = sa[sa.len() - 2]
    let k = sa[sa.len() - 1]
    let n = sb[sb.len() - 1]
    var ba = 0
    var bb = 0
    if sa.len() == 3 { ba = sa[0] }
    if sb.len() == 3 { bb = sb[0] }
    var batch = 1
    if ba > batch { batch = ba }
    if bb > batch { batch = bb }
    var st = 0
    var su = 0
    if ba > 0 { st = m * k }
    if bb > 0 { su = k * n }
    var shape = [m, n]
    if ba > 0 || bb > 0 { shape = [batch, m, n] }
    let c = Tensor.zeros([count(shape)]).bf16()
    gpu.matmul_bf16.launch([(n + 63) / 64, (m + 63) / 64, batch], 128, a, b, c, m, n, k, st, su, batch)
    return c.reshape(shape)
}

fn same(a: Tensor<bf16>, b: Tensor<bf16>) -> bool { return a.f32().equal(b.f32()) }
"""

# x's shape, the weight's shape
SHAPES = [
    ([5, 9], [9, 3]),  # one ragged tile, k shorter than a step
    ([70, 40], [40, 66]),  # ragged in m, n and k
    ([2, 9, 33], [2, 33, 7]),  # batches on both sides, as per-group weights
    ([9, 33], [2, 33, 7]),  # x used for every batch
    ([2, 9, 33], [33, 7]),  # one weight for every batch
]


def program(body, xs, ws):
    nx, nw = 1, 1
    for v in xs:
        nx *= v
    for v in ws:
        nw *= v
    k = xs[-1]
    return (
        HELPERS
        + f"""
fn main() {{
    let x = rnd({nx}, 3).reshape({xs})
    let g = rnd({k}, 4) + 1.0
    let w = rnd({nw}, 5).reshape({ws}).bf16()
    let w2 = rnd({nw}, 6).reshape({ws}).bf16()
{body}
}}
"""
    )


@pytest.mark.parametrize("xs, ws", SHAPES)
def test_norm_matmul_is_the_unfused_form(fake, xs, ws):  # noqa: F811
    body = """
    let fused = nn.norm_matmul(x, g, w, 0.00001)
    let plain = mm(nn.rms_norm(x, g, 0.00001).bf16(), w)
    print(same(fused, plain))
    print(fused.shape())
"""
    out, err, code = run(program(body, xs, ws), fake)
    assert code == 0, err
    batch = max(xs[0] if len(xs) == 3 else 0, ws[0] if len(ws) == 3 else 0)
    shape = ([batch] if batch else []) + [xs[-2], ws[-1]]
    assert out.splitlines() == ["true", str(shape)]


@pytest.mark.parametrize("xs, ws", SHAPES)
def test_norm_swiglu_is_the_unfused_form(fake, xs, ws):  # noqa: F811
    body = """
    let fused = nn.norm_swiglu(x, g, w, w2, 0.00001)
    let h = nn.rms_norm(x, g, 0.00001).bf16()
    print(same(fused, nn.silu_mul_bf16(mm(h, w), mm(h, w2))))
"""
    out, err, code = run(program(body, xs, ws), fake)
    assert code == 0, err
    assert out.splitlines() == ["true"]


@pytest.mark.parametrize("xs, ws", SHAPES[1:4])
def test_swiglu_matmul_is_the_unfused_form(fake, xs, ws):  # noqa: F811
    body = """
    let h = x.bf16()
    print(same(nn.swiglu_matmul(h, w, w2), nn.silu_mul_bf16(mm(h, w), mm(h, w2))))
"""
    out, err, code = run(program(body, xs, ws), fake)
    assert code == 0, err
    assert out.splitlines() == ["true"]


@pytest.mark.parametrize("xs, ws", SHAPES[1:4])
def test_matmul_add_is_the_unfused_form(fake, xs, ws):  # noqa: F811
    # A bf16 model adds a product to its f32 residual stream: the product is rounded to bf16, then added in f32
    body = """
    let a = x.bf16()
    let p = mm(a, w)
    let res = rnd(p.numel(), 7).reshape(p.shape())
    print(nn.matmul_add(a, w, res).equal(res + p.f32()))
"""
    out, err, code = run(program(body, xs, ws), fake)
    assert code == 0, err
    assert out.splitlines() == ["true"]


def test_matmul_bias_rounds_once(fake):  # noqa: F811
    # On small whole numbers the product and the bias add exactly in f32, so the one rounding to bf16 is the whole
    # error; rounding the product first would differ where the sum needs more than bf16's 8 bits
    src = (
        HELPERS
        + """
fn main() {
    let a = whole(2 * 70 * 40, 0.37).reshape([2, 70, 40])
    let w = whole(40 * 66, 0.53).reshape([40, 66])
    let bias = whole(66, 0.91) * 37.0 + 0.5
    let want = (a.matmul(w) + bias).bf16()
    print(same(nn.matmul_bias(a.bf16(), w.bf16(), bias), want))
    print(same(mm(a.bf16(), w.bf16()).f32().bf16(), a.matmul(w).bf16()))
}
"""
    )
    out, err, code = run(src, fake)
    assert code == 0, err
    assert out.splitlines() == ["true", "true"]


def test_silu_mul_bf16_rounds_twice(fake):  # noqa: F811
    # silu(g) is rounded to bf16 before the product, as torch does on bf16 tensors
    src = (
        HELPERS
        + """
fn main() {
    let g = rnd(1000, 8).bf16()
    let u = (rnd(1000, 9) * 3.0).bf16()
    let y = nn.silu_mul_bf16(g, u)
    let gf = g.f32()
    let s = (gf / ((-gf).exp() + 1.0)).bf16().f32()
    let want = (s * u.f32()).bf16()
    print(((y.f32() - want.f32()).abs() - want.f32().abs() * 0.0078125).max() <= 0.0)
    print(y.f32().equal(want.f32()))
    print(y.shape())
}
"""
    )
    out, err, code = run(src, fake)
    assert code == 0, err
    # within one bf16 unit of the same roundings done on the CPU, whose exp is the C library's, not std.gpu's
    lines = out.splitlines()
    assert lines[0] == "true"
    assert lines[2] == "[1000]"


ERRORS = [
    ("nn.norm_matmul(x, g, w.reshape([33, 2, 7]), 0.00001)", "norm_matmul: cannot multiply [2, 9, 33] by [33, 2, 7]"),
    ("nn.norm_matmul(x, g, Tensor.zeros([3, 33, 7]).bf16(), 0.00001)", "the batches differ"),
    ("nn.norm_matmul(x, g + Tensor.zeros([2, 33]), w, 0.00001)", "the norm's weight has 66 elements and the rows 33"),
    ("nn.norm_matmul(x.reshape([2, 3, 3, 33]), g, w, 0.00001)", "the left side is [2, 3, 3, 33]; it takes 2 or 3 axes"),
    ("nn.norm_swiglu(x, g, w, w.reshape([1, 66, 7]), 0.00001)", "the gate's weight is [2, 33, 7] and the up weight"),
    ("nn.matmul_bias(x.bf16(), w, Tensor.zeros([6]))", "matmul_bias: the bias has 6 elements and the product's rows 7"),
    ("nn.matmul_add(x.bf16(), w, Tensor.zeros([2, 7, 9]))", "matmul_add: the residual is [2, 7, 9] and the product"),
]


@pytest.mark.parametrize("call, msg", ERRORS)
def test_errors(fake, call, msg):  # noqa: F811
    body = f"    let c = {call}\n    print(c.shape())\n"
    out, err, code = run(program(body, [2, 9, 33], [2, 33, 7]), fake)
    assert code == 101
    assert msg in err, err


GPU = """
import std.nn

fn main() {
    let x = (Tensor.rand([2 * 130 * 40], 3) * 2.0 - 1.0).reshape([2, 130, 40]).to("cuda")
    let g = (Tensor.rand([40], 4) + 1.0).to("cuda")
    let w = (Tensor.rand([2 * 40 * 70], 5) - 0.5).reshape([2, 40, 70]).bf16().to("cuda")
    let h = nn.norm_swiglu(x, g, w, w, 0.00001)
    print(h.shape())
    print(h.device())
    let q = nn.norm_matmul(x, g, w, 0.00001)
    let r = nn.matmul_add(q, w.reshape([2, 70, 40]), x)
    print(r.device())
}
"""


def test_launches_on_a_gpu(fake):  # noqa: F811
    # One block of 256 threads per row for the row scales, then 128 threads per 64 x 64 tile, batches along z
    out, err, code = run(GPU, fake, FAKE_CUDA_LOG="1", FAKE_CUDA_CC="90")
    assert code == 0, err
    assert out.splitlines() == ["[2, 130, 70]", "cuda:0", "cuda:0"]
    launches = [line.removesuffix(" stream 0") for line in err.splitlines() if line.startswith("launch ")]
    assert launches == [
        "launch nlsk_std_Dnn_Drow__rsqrt__f32 grid 260 1 1 block 256 1 1",
        "launch nlsk_std_Dnn_Dmm__norm__swiglu__bf16 grid 2 3 2 block 128 1 1",
        "launch nlsk_std_Dnn_Drow__rsqrt__f32 grid 260 1 1 block 256 1 1",
        "launch nlsk_std_Dnn_Dmm__norm__bf16 grid 2 3 2 block 128 1 1",
        "launch nlsk_std_Dnn_Dmm__add__bf16 grid 1 3 2 block 128 1 1",
    ], err


def test_older_gpus_are_told_what_they_need(fake):  # noqa: F811
    out, err, code = run(GPU, fake, FAKE_CUDA_CC="75")
    assert code == 101
    assert "uses tensor cores, which need a GPU of compute capability 8.0 or later; GPU 0 is 7.5" in err, err
