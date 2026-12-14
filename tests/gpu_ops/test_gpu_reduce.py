"""sum, mean, max and min on the GPU, fused with the elementwise work before them (docs/decisions/0028-gpu-reductions.md).

As in tests/gpu/test_fuse.py: there is no GPU here, so NLS_FUSE_CPU=1 runs the generated kernels through the CPU path of kernels
(threads, shared memory and barriers) and their results are compared with the CPU's own operations. Integer data, and
float data whose sums are exact (small whole numbers), must match bit for bit; other float sums are compared to a few
ulps of f64, because the GPU adds in another order. The fake driver checks the launches, and the PTX is read as text.
"""

import os
import re
import subprocess

import pytest
from gpu_ops_support import fake, ptx  # noqa: F401  (fake is a fixture)
from gpu_ops_support import run as run_fake

from neuralese.compiler import build


def run(src, **env):
    exe = build(src, compiler="auto")
    r = subprocess.run([exe], capture_output=True, text=True, timeout=120, env={**os.environ, **env})
    return r.stdout, r.stderr, r.returncode


def both(src):
    plain = run(src)
    fused = run(src, NLS_FUSE_CPU="1")
    assert plain[2] == 0, plain[1]
    assert fused[2] == 0, fused[1]
    return plain[0], fused[0]


NUM = re.compile(r"-?(?:\d+\.\d*(?:e[-+]?\d+)?|\d+e[-+]?\d+|\d+|inf|nan)")


def close(a, b, rel):
    """Same text apart from the numbers, and each number within rel of the other."""
    assert NUM.sub("#", a) == NUM.sub("#", b), (a, b)
    for x, y in zip(NUM.findall(a), NUM.findall(b)):
        fx, fy = float(x), float(y)
        if fx != fy:
            assert abs(fx - fy) <= rel * max(abs(fx), abs(fy)), (x, y)


GPU = '    let gpu_mark: Tensor<f32> = Tensor.zeros([1]).to("cpu")\n'


def prog(body, head=""):
    return head + "fn main() {\n" + GPU + body + "}\n"


# Whole numbers in -10..10, so every sum below is exact in f32 and f64 and the order of additions does not matter.
WHOLE = """
    let x: Tensor<DT> = ((Tensor.rand([R, C], 11) - 0.5) * 20.0).i32().DT()
    let y: Tensor<DT> = ((Tensor.rand([C], 12) - 0.5) * 6.0).i32().DT()
"""

EXPRS = [
    "x.sum()",
    "(x * y).sum()",
    "(x * y + 1).sum(1)",
    "(x - y).sum(0)",
    "x.sum(-1, true)",
    "(x * 2).sum(0, true)",
    "x.max()",
    "(x - y).max(1)",
    "x.min(0)",
    "(x + y).min(1, true)",
    "x.mean(1)",
    "(x * y).mean(0)",
]


@pytest.mark.parametrize("dt", ["f32", "f64", "i32", "i64"])
@pytest.mark.parametrize("rc", [(1, 1), (3, 70), (70, 3), (2, 1031), (300, 5)])
def test_exact_reductions_match_the_cpu(dt, rc):
    exprs = [e for e in EXPRS if "mean" not in e or dt[0] == "f"]  # mean is for float tensors
    body = WHOLE.replace("DT", dt).replace("R", str(rc[0])).replace("C", str(rc[1]))
    body += "".join(f"    print({e})\n" for e in exprs)
    plain, fused = both(prog(body))
    assert plain == fused
    assert plain.count("\n") == len(exprs)


def test_float_sums_close_to_the_cpu():
    # Random data: the CPU and the GPU both add in f64 but in another order; max and min do not depend on the order
    body = """
    let x: Tensor<f64> = (Tensor.rand([5, 3000], 11).f64() - 0.5) * 8.0
    let y: Tensor<f32> = (Tensor.rand([3000, 7], 12) - 0.5) * 8.0
    print(x.sum())
    print(x.sum(1))
    print(x.mean(1))
    print((x * x).sum(1).sqrt())
    print(y.sum())
    print(y.sum(1))
    print(y.max(0))
    print(y.min())
    print((y * 3.0).sum(0))
    print((y * 3.0).f64().sum(0).f32())
"""
    plain, fused = both(prog(body))
    pl, fu = plain.splitlines(), fused.splitlines()
    close("\n".join(pl[:4]), "\n".join(fu[:4]), 1e-13)
    close("\n".join(pl[4:6]), "\n".join(fu[4:6]), 1e-6)  # f32 results round to f32 last
    assert pl[6:8] == fu[6:8]
    # Along an outer axis the CPU adds f32 slices in f32; the GPU adds in f64, so it matches the f64 sum rounded once
    close(fu[8], pl[9], 1e-6)
    close(pl[8], pl[9], 1e-3)


def test_softmax_rows():
    body = """
    let x: Tensor<f32> = (Tensor.rand([4, 300], 11) - 0.5) * 8.0
    let m = x.max(1, true)
    let e = (x - m).exp()
    print((e / e.sum(1, true)).sum(1))
    print(m)
"""
    plain, fused = both(prog(body))
    close(plain, fused, 1e-6)
    assert plain.splitlines()[1] == fused.splitlines()[1]


def test_nan_empty_and_infinities():
    body = """
    let n: Tensor<f32> = Tensor.from([1.0, 0.0, 3.0]) / Tensor.from([1.0, 0.0, 1.0])
    let i: Tensor<f64> = Tensor.from([1.0, -1.0]).f64() / Tensor.zeros([2]).f64()
    print(n.max())
    print(n.min())
    print(n.sum())
    print(n.reshape([1, 3]).max(1))
    print(i.max())
    print(i.min())
    print(i.sum())
    print(Tensor.zeros([0]).sum())
    print(Tensor.zeros([0]).mean())
    print(Tensor.zeros([0, 3]).sum(0))
    print(Tensor.zeros([0, 3]).mean(0))
    print(Tensor.zeros([3, 0]).sum(0))
    print(Tensor.zeros([0]).i64().sum())
"""
    plain, fused = both(prog(body))
    assert plain == fused
    assert plain.splitlines()[:3] == ["nan", "nan", "nan"]


def test_views_broadcasting_and_shapes():
    body = """
    let a: Tensor<f32> = ((Tensor.rand([2, 3, 4, 5], 11) - 0.5) * 20.0).i32().f32()
    let p = a.permute([3, 1, 0, 2])
    print(p.sum(1))
    print(p.sum(3, true))
    print(a.slice(3, 1, 4).max(2))
    print((a + Tensor.ones([5])).sum(0))
    print((a.slice(0, 1, 2) * 2.0).sum())
    print(a.sum(2).shape())
    print(a.max(-4, true).shape())
    let s: Tensor<f32> = Tensor.full([], 4.0)
    print((s * 2.0).sum())
    print((s + 1.0).max())
"""
    plain, fused = both(prog(body))
    assert plain == fused


def test_split_into_parts():
    # One output, or a few, over many elements is split into parts added in a second launch
    body = """
    let x: Tensor<i64> = Tensor.arange(0, 200003)
    let c: Tensor<i32> = (Tensor.rand([10000, 3], 13) * 7.0).i32()
    let r: Tensor<f64> = (Tensor.rand([2, 50000], 14) * 5.0).i32().f64()
    print(x.sum())
    print((x * 3 - 7).max())
    print(c.sum(0))
    print(c.max(0))
    print(r.sum(1))
    print(r.mean(1, true))
"""
    plain, fused = both(prog(body))
    assert plain == fused
    assert plain.splitlines()[0] == str(200002 * 200003 // 2)


ERRS = """
    let w: Tensor<i64> = Tensor.from([9223372036854775807, 1]).i64()
    let v: Tensor<i32> = Tensor.from([2147483647, 1]).i32()
"""


@pytest.mark.parametrize(
    "expr, msg",
    [
        ("w.sum()", "integer overflow in tensor sum"),
        ("(w - 2).sum(0, true) + (w * 0 + 2).sum()", "integer overflow in tensor +"),
        ("(w * 0 + 1).sum() + w.reshape([1, 2]).sum(1)", "integer overflow in tensor"),
        ("v.sum(0)", "2147483648 does not fit in an i32"),
        ("Tensor.zeros([0]).max()", "max of an empty tensor"),
        ("Tensor.zeros([2, 0]).min(1)", "min over an axis of size 0"),
        ("v.sum(3)", "axis 3 is out of range for a tensor with 1 axes"),
    ],
)
def test_errors_match_the_cpu(expr, msg):
    src = prog(ERRS + f"    print({expr})\n")
    plain = run(src)
    fused = run(src, NLS_FUSE_CPU="1")
    assert plain[2] == 101 and fused[2] == 101, (plain, fused)
    line = src.count("\n") - 1
    assert f"panic at line {line}: {msg}" in plain[1]
    assert plain[1] == fused[1]


def test_overflow_along_an_outer_axis():
    # The CPU adds whole slices with tensor + along an outer axis; the GPU names the sum (decision 0028)
    src = prog(ERRS + "    print((w.reshape([2, 1]) * Tensor.ones([2, 40]).i64()).sum(0))\n")
    line = src.count("\n") - 1
    assert f"panic at line {line}: integer overflow in tensor +" in run(src)[1]
    assert f"panic at line {line}: integer overflow in tensor sum" in run(src, NLS_FUSE_CPU="1")[1]


def test_broadcasting_that_splits_the_axes():
    # Views are copied first, so only broadcasting can leave more than three runs of axes to walk; then the broadcast
    # operands are copied to the full shape and the reduction goes on
    src = prog(
        "    let x: Tensor<f32> = Tensor.arange(32).f32().reshape([2, 2, 2, 2, 2])\n"
        "    let y: Tensor<f32> = Tensor.arange(8).f32().reshape([2, 1, 2, 1, 2])\n"
        "    let z: Tensor<i64> = Tensor.arange(6).reshape([1, 3, 1, 2, 1])\n"
        "    let w: Tensor<i64> = Tensor.arange(48).reshape([2, 3, 2, 2, 2])\n"
        "    print((x + y).sum(0).to_list())\n"
        "    print((x * y).sum())\n"
        "    print((y - x).max(2).to_list())\n"
        "    print((w + z).sum(1).to_list())\n"
        "    print((z * w).min())\n"
    )
    plain, fused = both(src)
    assert fused == plain


def test_operands_evaluated_once_in_order():
    head = """
fn noisy(t: Tensor<f32>, s: str) -> Tensor<f32> {
    print(s)
    return t
}

fn ax(s: str) -> int {
    print(s)
    return 0
}

"""
    body = """    let x: Tensor<f32> = Tensor.ones([3, 4])
    print((noisy(x, "a") * noisy(x, "b")).sum(ax("axis"), true))
"""
    plain, fused = both(prog(body, head))
    assert plain == fused
    assert plain.splitlines()[:3] == ["a", "b", "axis"]


def test_one_kernel_with_shared_memory(tmp_path):
    src = prog("""    let x: Tensor<i32> = Tensor.arange(10).i32()
    let y: Tensor<f32> = Tensor.ones([4, 8])
    print((x * 2).sum(0))
    print((y - 1.0).max(1))
""")
    p = ptx(src, tmp_path)
    assert ".visible .entry nlsk_fuse0(" in p and ".visible .entry nlsk_fuse1(" in p and "nlsk_fuse2" not in p
    assert ".shared .align 8 .b8 nls_sh1_acc[2048]" in p
    assert "bar.sync" in p and "ld.shared.s64" in p and "st.shared.f64" in p
    c = __import__("neuralese.compiler", fromlist=["compile_c"]).compile_c(src)
    assert '"integer overflow in tensor sum"' in c


def test_launches_on_a_gpu_tensor(fake):  # noqa: F811
    src = """
fn main() {
    let x: Tensor<f32> = Tensor.arange(1000).f32().to("cuda")
    let rows = (x.reshape([10, 100]) * 2.0).sum(1)
    let cols = x.reshape([500, 2]).max(0)
    print(rows.device())
    print(rows.shape())
    print(cols.shape())
    print(x.sum())
}
"""
    out, err, code = run_fake(src, fake, FAKE_CUDA_LOG="1")
    assert code == 0, err
    assert out.splitlines()[:3] == ["cuda:0", "[10]", "[2]"]
    launches = [ln for ln in err.splitlines() if ln.startswith("launch nlsk_fuse")]
    assert launches[0].startswith("launch nlsk_fuse0 grid 10 1 1 block 256 1 1")  # a block for each row
    assert len(launches) >= 3


def test_broadcast_operands_copied_on_a_gpu(fake):  # noqa: F811
    src = """
fn main() {
    let x: Tensor<f32> = Tensor.ones([2, 2, 2, 2, 2]).to("cuda")
    let y: Tensor<f32> = Tensor.ones([2, 1, 2, 1, 2]).to("cuda")
    let s = (x + y).sum(0)
    print(s.shape())
}
"""
    out, err, code = run_fake(src, fake, FAKE_CUDA_LOG="1")
    assert code == 0, err
    assert out.strip() == "[2, 2, 2, 2]"
    launches = [ln.split()[1] for ln in err.splitlines() if ln.startswith("launch ")]
    assert launches == ["nlsk_std_Dgpu_Dexpand__b32", "nlsk_fuse0"]
