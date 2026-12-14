"""Elementwise expressions made into one GPU kernel each (docs/decisions/0017-gpu-elementwise.md).

There is no GPU here. NLS_FUSE_CPU=1 makes the program take the kernel path for tensors on the CPU too, so the
generated kernels run for real through the CPU path of kernels, and their results are compared with the CPU's own
operations, bit for bit where the operations are exactly rounded. The fake driver checks the launch on a GPU tensor,
and the PTX is read as text.
"""

import os
import subprocess

import pytest
from test_gpu import fake, ptx  # noqa: F401  (fake is a fixture)
from test_gpu import run as run_fake

from neuralese.compiler import build


def run(src, **env):
    exe = build(src, compiler="auto")
    r = subprocess.run([exe], capture_output=True, text=True, timeout=120, env={**os.environ, **env})
    return r.stdout, r.stderr, r.returncode


def both(src):
    """The program's output with the CPU's own operations and with the generated kernels; both must succeed."""
    plain = run(src)
    fused = run(src, NLS_FUSE_CPU="1")
    assert plain[2] == 0, plain[1]
    assert fused[2] == 0, fused[1]
    return plain[0], fused[0]


# `.to("cpu")` marks the program as one that uses the GPU, which is when expressions become kernels.
GPU = '    let gpu_mark: Tensor<f32> = Tensor.zeros([1]).to("cpu")\n'

DATA = """
    let x: Tensor<DT> = (Tensor.rand([N], 11).DT() - 0.5) * 10.0  # exact operations, so the same bits both ways
    let y: Tensor<DT> = (Tensor.rand([N], 12).DT() - 0.5) * 6.0
    let top: Tensor<DT> = Tensor.from([0.0, 1.0, -1.0, 0.0, -0.0, 2.0, -3.0]).DT()
    let nan: Tensor<DT> = top / Tensor.from([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]).DT()  # nan, inf, -inf, 0, -0, ...
"""


def prog(dt, n, body):
    return "fn main() {\n" + GPU + DATA.replace("DT", dt).replace("N", str(n)) + body + "}\n"


EXACT = [
    "x + y",
    "x - y * 2.0",
    "(x * y + 1.0) / (y.abs() + 0.5)",
    "x.maximum(y).minimum(y * 0.5 + 1.0)",
    "(-x).relu() + x.relu() - x.abs()",
    "(x.abs() + 1.0).sqrt().clamp(1.25, 2.0)",
    "x.maximum(0.5) - 3 * y.minimum(-1)",
    "1.0 / (x + y)",
]


@pytest.mark.parametrize("dt", ["f32", "f64"])
@pytest.mark.parametrize("n", [1, 3, 4, 1031])  # below, at and above one vector of four, and a tail
def test_exact_operations_match_the_cpu(dt, n):
    body = "".join(f"    print(({e}).to_list())\n" for e in EXACT)
    plain, fused = both(prog(dt, n, body))
    assert plain == fused
    assert plain.count("\n") == len(EXACT)


@pytest.mark.parametrize("dt", ["f32", "f64"])
def test_exp_log_sigmoid_close_to_the_cpu(dt):
    body = """
    let a = (x * 0.5).exp() + (y.abs() + 0.1).log() - x.sigmoid()
    let b = x * 0.5
    let c = b.exp() + ((y.abs() + 0.1).log()) - x.sigmoid()
    print((a - c).abs().max() < 1e-5)
    print(a.to_list())
"""
    plain, fused = both(prog(dt, 1031, body))
    assert plain.splitlines()[0] == "true" and fused.splitlines()[0] == "true"
    p = [float(v) for v in plain.splitlines()[1].strip("[]").split(", ")]
    f = [float(v) for v in fused.splitlines()[1].strip("[]").split(", ")]
    assert len(p) == len(f) == 1031
    assert all(abs(a - b) <= 1e-6 * max(1.0, abs(a)) for a, b in zip(p, f))


@pytest.mark.parametrize("dt", ["f32", "f64"])
def test_tanh_sin_cos_pow_close_to_the_cpu(dt):
    # std.gpu's tanh, sin, cos and pow (decision 0021) against the C library's, which the CPU's operations use: both
    # within about an ulp of the exact result, so within a few ulps of each other.
    body = """
    print((x.tanh() * y.sin() + x.cos()).to_list())
    print(((y.abs() + 0.5).pow(1.7) - x.pow(3.0) + x.pow(2) + (x * 30000.0).sin()).to_list())
    print((x * 2.0).tanh().pow(0.5).to_list())
    print((-x.abs()).pow(-1).to_list())
"""
    plain, fused = both(prog(dt, 1031, body))
    tol = 1e-5 if dt == "f32" else 1e-13
    for pl, fl in zip(plain.splitlines(), fused.splitlines()):
        p = [float(v) for v in pl.strip("[]").split(", ")]
        f = [float(v) for v in fl.strip("[]").split(", ")]
        assert len(p) == len(f) == 1031
        assert all((a != a and b != b) or abs(a - b) <= tol * max(1.0, abs(a)) for a, b in zip(p, f))
    assert "nan" in plain.splitlines()[2] and "nan" in fused.splitlines()[2]  # (negative) ^ 0.5


def test_ptx_has_vector_loads(tmp_path):
    src = (
        "fn main() {\n"
        + GPU
        + """    let x: Tensor<f32> = Tensor.zeros([8])
    let y: Tensor<f64> = Tensor.zeros([8])
    print(((x + 1.0) * x).to_list())
    print((y.exp() - y).to_list())
}
"""
    )
    p = ptx(src, tmp_path)
    assert ".visible .entry nlsk_fuse0(" in p and ".visible .entry nlsk_fuse1(" in p
    assert "ld.global.v4.f32" in p and "st.global.v4.f32" in p
    assert "ld.global.v2.f64" in p and "st.global.v2.f64" in p


def test_no_kernels_without_the_gpu():
    exe_c = __import__("neuralese.compiler", fromlist=["compile_c"]).compile_c(
        "fn main() {\n    let x: Tensor<f32> = Tensor.zeros([8])\n    print((x + 1.0).to_list())\n}\n"
    )
    assert "nls_fuse" not in exe_c


def test_launch_on_a_gpu_tensor(fake):  # noqa: F811
    src = """
fn main() {
    let x: Tensor<f32> = Tensor.arange(1000).f32().to("cuda")
    let y = (x * 2.0 + x).relu()
    print(y.device())
    print(y.shape())
}
"""
    out, err, code = run_fake(src, fake, FAKE_CUDA_LOG="1")
    assert code == 0, err
    assert out.splitlines() == ["cuda:0", "[1000]"]
    assert "launch nlsk_fuse0 grid 1 1 1 block 256 1 1" in err  # 250 vectors of four


def test_mixed_devices(fake):  # noqa: F811
    src = """
fn main() {
    let x: Tensor<f32> = Tensor.arange(8).f32()
    print((x.to("cuda") + x).shape())
}
"""
    out, err, code = run_fake(src, fake)
    assert code != 0
    assert "a tensor on the CPU and one on cuda:0 cannot be combined" in err


# Integer tensors (decision 0024): + - * /, unary -, abs, relu, maximum, minimum and clamp, with the CPU's checks.
INTS = """
    let x: Tensor<DT> = ((Tensor.rand([N], 11) - 0.5) * 2000.0).DT()
    let y: Tensor<DT> = ((Tensor.rand([N], 12) - 0.5) * 600.0).DT()
"""

INT_EXPRS = [
    "x + y",
    "x - y * 3",
    "(x * y + 7) / (y.abs() + 1)",
    "x / -7 + x / 7",
    "x.maximum(y).minimum(y * 2 + 1)",
    "(-x).relu() + x.relu() - x.abs()",
    "x.clamp(-100, 250) * 2 - x.maximum(0)",
]


def int_prog(dt, n, body):
    return "fn main() {\n" + GPU + INTS.replace("DT", dt).replace("N", str(n)) + body + "}\n"


@pytest.mark.parametrize("dt", ["i32", "i64"])
@pytest.mark.parametrize("n", [1, 3, 4, 1031])
def test_integer_operations_match_the_cpu(dt, n):
    body = "".join(f"    print(({e}).to_list())\n" for e in INT_EXPRS)
    plain, fused = both(int_prog(dt, n, body))
    assert plain == fused
    assert plain.count("\n") == len(INT_EXPRS)


MIN64 = "(w * 0 - 9223372036854775807 - 1)"


def test_integer_kernels_carry_the_cpu_messages(tmp_path):
    src = (
        "fn main() {\n"
        + GPU
        + "    let x: Tensor<i64> = Tensor.zeros([8]).i64()\n    print((x * 3 + x / 2).to_list())\n}\n"
    )
    c = __import__("neuralese.compiler", fromlist=["compile_c"]).compile_c(src)
    assert '"integer overflow in tensor *"' in c and '"integer overflow in tensor +"' in c
    assert '"division by zero in a tensor"' in c and "(in kernel elementwise)" not in c
    p = ptx(src, tmp_path)
    assert "ld.global.v2.s64" in p and "mul.hi.s64" in p


def test_update_is_one_kernel_with_the_value(tmp_path):
    src = (
        "fn main() {\n"
        + GPU
        + """    var w: Tensor<f32> = Tensor.zeros([8])
    let g: Tensor<f32> = Tensor.ones([8])
    w -= g * 0.5 + w * 0.01
    print(w.to_list())
}
"""
    )
    p = ptx(src, tmp_path)
    assert ".visible .entry nlsk_fuse0(" in p and "nlsk_fuse1" not in p


def test_integer_update_on_a_gpu_tensor(fake):  # noqa: F811
    src = """
fn main() {
    var x: Tensor<i64> = Tensor.arange(1000).to("cuda")
    x += x * 2 - 1
    let y: Tensor<i32> = Tensor.arange(10).i32().to("cuda")
    let z = (y.maximum(3) + 2147483000).clamp(0, 7)
    print(x.device())
    print(z.shape())
}
"""
    out, err, code = run_fake(src, fake, FAKE_CUDA_LOG="1")
    assert code == 0, err
    assert out.splitlines() == ["cuda:0", "[10]"]
    assert "launch nlsk_fuse0 grid 1 1 1 block 256 1 1" in err
    assert "launch nlsk_fuse1" in err
