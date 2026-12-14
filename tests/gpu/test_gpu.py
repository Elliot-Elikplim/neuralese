"""GPU programs (docs/decisions/0012-gpu.md) on a machine without a GPU.

Kernels compile to PTX in the self-hosted compiler; these tests read that PTX, the checker's messages, and the host
side of the runtime (nls_gpu.h). The host side runs against fake_cuda.c, a stand-in for the driver library that
keeps "device" memory on the host and does two kernels in C, so copies, launch arguments, the error record and the
driver's errors are tested here. tests/gpu/test_device.py runs the same programs on a real GPU when there is one.
"""

import os
import subprocess

import pytest

from neuralese import compiler
from neuralese.compiler import build, selfhost
from selfhost import samec
from support import clean_environ

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
SAXPY = os.path.join(ROOT, "examples", "gpu", "saxpy.nls")

KERNEL = """
@kernel
fn saxpy(a: f32, x: Tensor<f32>, y: Tensor<f32>) {
    let i = global_id(0)
    if i < len(x) { y[i] = a * x[i] + y[i] }
}
"""


# cuBLAS and NCCL are looked for only in NLS_CUDA_LIBS, so a real copy on the machine (PyTorch's, NVIDIA's wheels, the
# CUDA toolkit) never stands in for the fakes and the tests give the same results everywhere.
FAKE_ONLY = {"NLS_CUDA_SEARCH": "off"}


@pytest.fixture(scope="session")
def fake(tmp_path_factory):
    d = tmp_path_factory.mktemp("fake_cuda")
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-O1", "-o", str(d / "libcuda.so.1"), os.path.join(HERE, "fake_cuda.c")], check=True
    )
    return str(d)


def run(src, fake_dir, path=None, **env):
    samec.nlsc()
    exe = build(src, path=path, compiler="auto")  # GPU programs are built by the self-hosted compiler
    e = {**clean_environ(), "LD_LIBRARY_PATH": fake_dir, **FAKE_ONLY, **env}
    r = subprocess.run([exe], capture_output=True, text=True, env=e, timeout=60)
    return r.stdout, r.stderr, r.returncode


def ptx(src, tmp_path):
    f = tmp_path / "k.nls"
    f.write_text(src)
    r = subprocess.run(
        [samec.nlsc(), "ptx", str(f), str(f)],
        capture_output=True,
        text=True,
        env={**os.environ, "NEURALESE_STD": selfhost.STD},
    )
    assert r.returncode == 0, r.stderr
    return r.stdout


def type_error(src, match):
    samec.nlsc()  # built under samec's guard first, so building it does not compare it with itself
    with pytest.raises((compiler.TypeErr, compiler.SyntaxErr), match=match):
        compiler.compile_c(src)


# -- PTX --------------------------------------------------------------------------------------------------------


def test_ptx_module(tmp_path):
    text = ptx(KERNEL + "fn main() {}\n", tmp_path)
    assert text.startswith(".version 7.0\n.target sm_52\n.address_size 64\n")
    assert ".visible .global .align 8 .u64 nls_err[3];" in text
    assert ".visible .entry nlsk_saxpy(" in text
    assert ".param .f32 nlsk_saxpy_p0" in text  # a
    saxpy = text[text.index(".visible .entry nlsk_saxpy(") :]
    saxpy = saxpy[: saxpy.index("\n}\n")]
    assert saxpy.count(".param .u64") == 4  # x and y: an address and a length each
    assert ".visible .entry nlsk_std_Dgpu_Dmatmul__f32(" in text  # std.gpu is added to programs that use the GPU
    # saxpy's a * x[i] + y[i] stays a multiply and an add; only std.gpu's matmul asks for fma, by name.
    assert "mul.rn.f32" in saxpy and "add.rn.f32" in saxpy and "fma" not in saxpy
    assert "atom.global.cas.b64" in text  # the first failed check wins


def test_ptx_names_and_checks(tmp_path):
    src = """
@kernel
fn my_k(x: Tensor<i64>, n: i64) {
    let i = global_id(0)
    x[i] = n * 2 + x[i] / n
}
fn main() {}
"""
    text = ptx(src, tmp_path)
    assert ".visible .entry nlsk_my__k(" in text
    assert "mul.hi.s64" in text or "mul.wide" in text or "mul.lo.s64" in text


def test_ptx_checks_follow_ranges(tmp_path):
    # The same kernel with the thread's index masked to 0..63 and not: the mask proves the shared index in range
    # and the i32 product free of overflow, so those checks go; the global store's stays in both.
    src = """
@kernel
fn fill(y: Tensor<i32>) {
    let tile: Shared<i32> = shared(64)
    let t = thread_id(0)MASK
    tile[t] = i32(t) * 1000
    barrier()
    y[global_id(0)] = tile[t]
}
fn main() {}
"""

    def checks(text):
        k = text[text.index(".visible .entry nlsk_fill(") :]
        return k[: k.index("\n}\n")].count("bra $Lerr")

    masked = checks(ptx(src.replace("MASK", " & 63"), tmp_path))
    plain = checks(ptx(src.replace("MASK", ""), tmp_path))
    assert 1 <= masked < plain


def test_ptx_float_literal_bits(tmp_path):
    text = ptx("@kernel\nfn k(x: Tensor<f32>) { x[0] = 1.5 }\nfn main() {}\n", tmp_path)
    assert "0f3FC00000" in text


# -- the host side, against the stand-in driver ---------------------------------------------------------------


@pytest.mark.parametrize(
    "body, msg",
    [
        ('let y = x.to("tpu")', 'unknown device "tpu": use "cpu", "cuda" or "cuda:N"'),
        ('let y = x.to("cuda:3")', "there is no cuda:3; this machine has 1 GPU"),
        # elementwise work and sum, mean, max and min run on the GPU (test_fuse.py, tests/gpu_ops)
        ('let y = x.to("cuda").argmax()', ".argmax()"),
        ('let y = x.to("cuda").cumsum(0)', ".cumsum()"),
        ('let y = x.to("cuda").at(0)', "indexing"),
    ],
)
def test_runtime_errors(fake, body, msg):
    src = f"fn main() {{\n    let x: Tensor<f32> = Tensor.zeros([4])\n    {body}\n}}\n"
    out, err, code = run(src, fake)
    assert code == 101
    assert "panic at line 3: " in err and msg in err


@pytest.fixture(scope="session")
def fake_blas(tmp_path_factory):
    d = tmp_path_factory.mktemp("fake_cublas")
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-O1", "-o", str(d / "libcublas.so.12"), os.path.join(HERE, "fake_cublas.c")],
        check=True,
    )
    return str(d)


MATMUL = """
fn same(a: Tensor<DT>, b: Tensor<DT>) -> bool {
    return a.to("cuda").matmul(b.to("cuda")).to("cpu").equal(a.matmul(b))
}

fn main() {
    let a: Tensor<DT> = Tensor.arange(12).DT().reshape([3, 4]) - 5.0
    let b: Tensor<DT> = Tensor.arange(20).DT().reshape([4, 5]) * 0.5
    print(same(a, b))
    let v: Tensor<DT> = Tensor.arange(4).DT() + 1.0
    print(same(v, b))
    print(same(a, v))
    print(same(v, v))
    let ba: Tensor<DT> = Tensor.arange(24).DT().reshape([2, 3, 4])
    let bb: Tensor<DT> = Tensor.arange(40).DT().reshape([2, 4, 5]) - 7.0
    print(same(ba, bb))
    print(same(ba, v))
    let c = a.to("cuda").matmul(b.to("cuda"))
    print(c.device())
    print(c.shape())
    let e: Tensor<DT> = Tensor.zeros([3, 0])
    let f: Tensor<DT> = Tensor.zeros([0, 2])
    print(e.to("cuda").matmul(f.to("cuda")).to("cpu").equal(e.matmul(f)))
}
"""


@pytest.mark.parametrize("dt", ["f32", "f64"])
def test_matmul_matches_cpu(fake, fake_blas, dt):
    out, err, code = run(MATMUL.replace("DT", dt), fake, NLS_CUDA_LIBS=fake_blas, FAKE_CUDA_LOG="1")
    assert code == 0, err
    assert out.splitlines() == ["true"] * 6 + ["cuda:0", "[3, 5]", "true"]
    g = "Sgemm" if dt == "f32" else "Dgemm"
    assert f"cublas{g}StridedBatched m=5 n=3 k=4 lda=5 ldb=4 ldc=5 batch=1" in err
    assert f"cublas{g}StridedBatched m=5 n=3 k=4 lda=5 ldb=4 ldc=5 batch=2" in err
    assert err.count("cublasCreate") == 1
