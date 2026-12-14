"""Tensor-core matrix fragments in kernels: frag_a, frag_b, frag_bt, frag_zero, mma and frag_store
(docs/decisions/0030-tensor-cores.md).

A warp loads 16 x 16 pieces of a (16 x 32 for FP8) and 16 x 8 pieces of b from shared arrays and adds their product
into 16 x 8 f32 accumulators. On CPU tensors the kernels run for real, so a tiled matrix multiply is checked against
the exact product. There is no GPU here: the PTX (ldmatrix and mma.sync) is read as text, and the fake driver checks
a launch on GPU tensors and the compute capability the program asks for.
"""

import os
import random
import re
import subprocess

import ml_dtypes
import numpy as np
import pytest
from gpu_ops_support import fake, ptx, type_error  # noqa: F401  (fake is a fixture)
from gpu_ops_support import run as run_fake

from neuralese.compiler import build

NP = {
    "f16": np.float16,
    "bf16": ml_dtypes.bfloat16,
    "f8e4m3": ml_dtypes.float8_e4m3fn,
    "f8e5m2": ml_dtypes.float8_e5m2,
}


def run(src):
    exe = build(src, compiler="auto")
    r = subprocess.run([exe], capture_output=True, text=True, timeout=300, env=os.environ)
    return r.stdout, r.stderr, r.returncode


# One warp per block works out a 16 x 8 tile of c = a @ b, KS values of k at a time. b is k x n (frag_b) or, for
# frag_bt, stored transposed as n x k.
MM = """
@kernel
fn mm(a: Tensor<AT>, b: Tensor<BT>, c: Tensor<CT>, m: i64, n: i64, k: i64) {
    let sa: Shared<AT> = shared(SA)
    let sb: Shared<BT> = shared(SB)
    let lane = thread_id(0)
    let r0 = block_id(1) * 16
    let c0 = block_id(0) * 8
    var acc = frag_zero()
    var kk = 0
    while kk < k {
        var i = lane
        while i < SA {
            sa[i] = a[(r0 + i / KS) * k + kk + i % KS]
            i += 32
        }
        i = lane
        while i < SB {
            LOADB
            i += 32
        }
        barrier()
        let fa = frag_a(sa, 0, 0, KS)
        let fb = FRAGB
        acc = mma(fa, fb, acc)
        barrier()
        kk += KS
    }
    frag_store(c, acc, r0, c0, n)
}
"""

LOAD_B = "sb[i] = b[(kk + i / 8) * n + c0 + i % 8]"
LOAD_BT = "sb[i] = b[(c0 + i / KS) * k + kk + i % KS]"


def kernel(at, bt, ct, trans):
    ks = 32 if at.startswith("f8") else 16
    src = MM.replace("LOADB", LOAD_BT if trans else LOAD_B)
    src = src.replace("FRAGB", "frag_bt(sb, 0, 0, KS)" if trans else "frag_b(sb, 0, 0, 8)")
    for k, v in [("AT", at), ("BT", bt), ("CT", ct), ("SA", str(16 * ks)), ("SB", str(8 * ks)), ("KS", str(ks))]:
        src = src.replace(k, v)
    return src


def floats(xs):
    return "[" + ", ".join(repr(float(x)) for x in xs) + "]"  # exact, and not in e notation for these sizes


def program(at, bt, ct, trans, a, b, m, n, k):
    bl = b.T if trans else b
    main = f"""
fn main() {{
    let a: Tensor<f32> = Tensor.from({floats(a.ravel())})
    let b: Tensor<f32> = Tensor.from({floats(bl.ravel())})
    let c = Tensor.zeros([{m * n}]).{ct}()
    mm.launch([{n // 8}, {m // 16}], 32, a.{at}(), b.{bt}(), c, {m}, {n}, {k})
    print(c.f32().to_list())
}}
"""
    return kernel(at, bt, ct, trans) + main


def result(out):
    return np.array([float(x) for x in out.strip().strip("[]").split(",")])


CASES = [
    ("f16", "f16", False),
    ("bf16", "bf16", False),
    ("f16", "f16", True),
    ("bf16", "bf16", True),
    ("f8e4m3", "f8e4m3", True),
    ("f8e5m2", "f8e5m2", True),
    ("f8e4m3", "f8e5m2", True),
]


@pytest.mark.parametrize("at, bt, trans", CASES)
def test_matmul_is_exact_on_small_integers(at, bt, trans):
    # Products and sums of small integers are exact in f32, so the CPU path must give the product exactly, and
    # rounding it to bf16 on the way out must match the CPU's own conversion.
    rng = np.random.default_rng(7)
    m, n, k = 32, 16, 64
    a = rng.integers(-4, 5, size=(m, k)).astype(np.float64)
    b = rng.integers(-4, 5, size=(k, n)).astype(np.float64)
    want = a @ b
    out, err, code = run(program(at, bt, "f32", trans, a, b, m, n, k))
    assert code == 0, err
    assert np.array_equal(result(out), want.ravel())
    out, err, code = run(program(at, bt, "bf16", trans, a, b, m, n, k))
    assert code == 0, err
    assert np.array_equal(result(out), want.ravel().astype(ml_dtypes.bfloat16).astype(np.float64))


@pytest.mark.parametrize("et", ["bf16", "f16", "f8e4m3"])
def test_matmul_is_within_the_bound_on_random_values(et):
    # The products are exact in f32 and each add rounds once, so every element is within k units of f32 rounding
    # of the sum of the products' sizes.
    rng = np.random.default_rng(11)
    m, n, k = 16, 16, 96
    a = rng.normal(size=(m, k)).astype(NP[et]).astype(np.float64)
    b = rng.normal(size=(k, n)).astype(NP[et]).astype(np.float64)
    a[np.abs(a) < 1e-3] = 0.0
    b[np.abs(b) < 1e-3] = 0.0
    out, err, code = run(program(et, et, "f32", et.startswith("f8"), a, b, m, n, k))
    assert code == 0, err
    got = result(out).reshape(m, n)
    bound = k * 2.0**-24 * (np.abs(a) @ np.abs(b))
    assert np.all(np.abs(got - a @ b) <= bound)
    if not et.startswith("f8"):  # FP8 products and their sums here are exact in f32; f16 and bf16 sums round
        assert not np.array_equal(got, (a @ b).astype(np.float32))


def kernel_module(p, name="mm"):
    """The PTX module that holds the program's kernel: one module for each target (decision 0031), and std.gpu, which
    every program with kernels has, brings tensor-core products of its own at sm_80 and sm_89."""
    mods = [".version" + m for m in p.split(".version")[1:]]
    has = [m for m in mods if ".entry nlsk_" + name + "(" in m]
    assert len(has) == 1, [m.split("\n")[1] for m in mods]
    return has[0]


fragment_module = kernel_module


def test_ptx_f16_and_bf16(tmp_path):
    p = fragment_module(ptx(kernel("bf16", "bf16", "f32", False) + "fn main() {}\n", tmp_path))
    assert p.startswith(".version 7.0\n.target sm_80\n")
    assert "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r" in p
    assert "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%r" in p
    assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f" in p
    assert "mov.u32 %r" in p and ", %laneid;" in p
    assert "vote.sync.any.pred %p" in p and "bra $Lret;" in p
    assert p.count("st.global.f32 [") >= 4
    p = fragment_module(ptx(kernel("f16", "f16", "bf16", True) + "fn main() {}\n", tmp_path))
    assert "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r" in p
    assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in p
    assert p.count("st.global.u16 [") >= 4


def test_ptx_fp8(tmp_path):
    p = fragment_module(ptx(kernel("f8e4m3", "f8e5m2", "f32", True) + "fn main() {}\n", tmp_path))
    assert p.startswith(".version 8.4\n.target sm_89\n")
    assert "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e5m2.f32 {%f" in p
    assert "ldmatrix.sync.aligned.m8n8.x4.shared.b16" in p


def test_programs_without_fragments_keep_the_old_target(tmp_path):
    p = kernel_module(ptx("@kernel\nfn k(y: Tensor<f32>) { y[0] = 1.0 }\nfn main() {}\n", tmp_path), "k")
    assert p.startswith(".version 7.0\n.target sm_52\n")
    assert "mma.sync" not in p


TILE = """
@kernel
fn k(c: Tensor<f32>) {
    let sa: Shared<bf16> = shared(256)
    let sb: Shared<bf16> = shared(128)
    var j = thread_id(0)
    while j < 256 {
        sa[j] = 1.0
        if j < 128 { sb[j] = 2.0 }
        j += 32
    }
    barrier()
    var acc = frag_zero()
    let fa = frag_a(sa, ROW, COL, 16)
    let fb = frag_b(sb, 0, 0, 8)
    acc = mma(fa, fb, acc)
    frag_store(c, acc, 0, 0, 8)
}

fn main() {
    let c: Tensor<f32> = Tensor.zeros([CN])
    k.launch(1, BLOCK, c)
    print(c.to_list())
}
"""


def tile(row="0", col="0", block=32, cn=128):
    src = TILE
    for k, v in [("ROW", row), ("COL", col), ("BLOCK", str(block)), ("CN", str(cn))]:
        src = src.replace(k, v)
    return src


def test_a_tile():
    out, err, code = run(tile())
    assert code == 0, err
    assert out.strip() == "[" + ", ".join(["32.0"] * 128) + "]"


@pytest.mark.parametrize(
    "kw, msg",
    [
        ({"row": "1"}, "frag_a() reads element 256 of sa, which has 256 elements (in kernel k)"),
        (
            {"col": "4"},
            "frag_a() needs each row of the piece to start on 16 bytes, which element 4 of sa does not "
            "(its rows are 16 elements apart) (in kernel k)",
        ),
        ({"cn": 100}, "is out of range for c of 100 elements (in kernel k)"),
        ({"block": 48}, "kernel k uses mma(), so each block is whole warps of 32 threads; 48 threads is not"),
    ],
)
def test_runtime_errors(kw, msg):
    out, err, code = run(tile(**kw))
    assert code != 0
    assert msg in err, err


def test_launch_on_gpu_tensors(fake):  # noqa: F811
    src = (
        tile()
        .replace("Tensor.zeros([128])", 'Tensor.zeros([128]).to("cuda")')
        .replace("print(c.to_list())", "print(c.device())")
    )
    out, err, code = run_fake(src, fake, FAKE_CUDA_LOG="1")
    assert code == 0, err
    assert out.strip() == "cuda:0"
    assert any(ln.startswith("launch nlsk_k grid 1 1 1 block 32 1 1") for ln in err.splitlines()), err


@pytest.mark.parametrize(
    "src, cc, msg",
    [
        ("bf16", "75", "need a GPU of compute capability 8.0 or later; GPU 0 is 7.5"),
        ("fp8", "86", "need a GPU of compute capability 8.9 or later; GPU 0 is 8.6"),
    ],
)
def test_capability(fake, src, cc, msg):  # noqa: F811
    prog = kernel("bf16", "bf16", "f32", False) if src == "bf16" else kernel("f8e4m3", "f8e4m3", "f32", True)
    prog += """
fn main() {
    let a = Tensor.zeros([1024]).AT().to("cuda")
    let c: Tensor<f32> = Tensor.zeros([256]).to("cuda")
    mm.launch([2, 1], 32, a, a, c, 16, 16, 32)
}
""".replace("AT", "bf16" if src == "bf16" else "f8e4m3")
    out, err, code = run_fake(prog, fake, FAKE_CUDA_CC=cc)
    assert code != 0
    assert "kernel mm uses tensor cores, which " + msg in err, err
    out, err, code = run_fake(prog, fake, FAKE_CUDA_CC="90")
    assert code == 0, err


def test_other_kernels_run_on_older_gpus(fake, tmp_path):  # noqa: F811
    # The tensor-core kernels have a module of their own (decision 0031): the rest still runs on a GPU too old for them
    prog = (
        kernel("bf16", "bf16", "f32", False)
        + """
@kernel
fn plain(y: Tensor<f32>) { y[global_id(0)] = 2.0 }

fn main() {
    let y: Tensor<f32> = Tensor.zeros([4]).to("cuda")
    plain.launch(1, 4, y)
    print(y.to("cpu").shape())
    let a = Tensor.zeros([1024]).bf16().to("cuda")
    let c: Tensor<f32> = Tensor.zeros([256]).to("cuda")
    mm.launch([2, 1], 32, a, a, c, 16, 16, 32)
}
"""
    )
    out, err, code = run_fake(prog, fake, FAKE_CUDA_CC="75", FAKE_CUDA_LOG="1")
    assert out.strip() == "[4]"  # the fake driver runs no kernels of the program's own, but it saw the launch
    assert "launch nlsk_plain " in err
    assert code == 101
    assert "panic at line " in err
    assert "kernel mm uses tensor cores, which need a GPU of compute capability 8.0 or later; GPU 0 is 7.5" in err
    p = ptx(prog, tmp_path)
    assert p.startswith(".version 7.0\n.target sm_52\n")
    assert "\n.version 7.0\n.target sm_80\n" in p
    assert kernel_module(p, "plain").startswith(".version 7.0\n.target sm_52\n")
    assert kernel_module(p).startswith(".version 7.0\n.target sm_80\n")
    assert p.count("nls_err[3];") == 3  # sm_52, sm_80 and std.gpu's FP8 products at sm_89


E = """
@kernel
fn k(c: Tensor<f32>, x: Tensor<bf16>) {
    let sa: Shared<bf16> = shared(256)
    let sb: Shared<bf16> = shared(128)
    let s8: Shared<f8e4m3> = shared(512)
    let sf: Shared<f32> = shared(64)
    let i = thread_id(0)
BODY
}
fn main() {}
"""


@pytest.mark.parametrize(
    "body, msg",
    [
        (
            "    if i < 16 { let fa = frag_a(sa, 0, 0, 16) }",
            "frag_a() runs on a whole warp at once, so it cannot be inside the if at line 9, whose condition can "
            "differ between the threads of a warp",
        ),
        (
            "    var j = i\n    while j < 4 {\n        var acc = frag_zero()\n        j += 1\n    }",
            "frag_zero() runs on a whole warp at once, so it cannot be inside the while loop at line 10",
        ),
        (
            "    for j in 0..4 {\n        if i == 3 { break }\n        var acc = frag_zero()\n    }",
            "which a break or continue lets threads leave at different times",
        ),
        (
            "    let n = len(c)\n    var j = 0\n    var z = 0\n    while j < n {\n        z = i\n        j += z\n"
            "        var acc = frag_zero()\n    }",
            "cannot be inside the while loop at line 12, whose condition can differ",
        ),
        (
            "    if i == 0 { return }\n    var acc = frag_zero()",
            "frag_zero() runs on a whole warp at once, but the return at line 9",
        ),
        ("    let fa = frag_a(x, 0, 0, 16)", "frag_a() loads from a shared array; copy the piece into one first"),
        ("    let fa = frag_a(sf, 0, 0, 16)", "frag_a() loads f16, bf16, f8e4m3 or f8e5m2, not f32"),
        ("    let fb = frag_b(s8, 0, 0, 8)", "frag_b() loads f16 or bf16; for FP8, keep b transposed"),
        (
            "    let fa = frag_a(sa, 0, 0, 16)\n    let fb = frag_bt(s8, 0, 0, 32)\n    var acc = frag_zero()\n"
            "    acc = mma(fa, fb, acc)",
            "mma() multiplies f16 by f16, bf16 by bf16, or FP8 by FP8",
        ),
        ("    let fa = frag_a(sa, 0, 0)", "frag_a() takes a shared array, a row, a column and the length"),
        ("    var acc = frag_zero()\n    acc = frag_a(sa, 0, 0, 16)", "cannot assign a fragment of bf16 to acc"),
        ("    var acc = frag_zero()\n    acc += frag_zero()", "fragments have no +="),
        ("    var acc = frag_zero()\n    let y = acc", "acc is a matrix fragment: it is used only by mma()"),
        ("    let fa = frag_a(sa, 0, 0, 16)\n    var acc = mma(fa, fa, fa)", "the second argument of mma() is a"),
        ("    var acc = frag_zero()\n    frag_store(sf, acc, 0, 0)", "frag_store() takes an array, the accumulators"),
        ("    var q = 1\n    frag_store(c, q, 0, 0, 8)", "the second argument of frag_store() is accumulators"),
    ],
)
def test_errors(body, msg):
    type_error(E.replace("BODY", body), re.escape(msg))


def test_not_in_device_functions():
    src = """
@device
fn d(x: f32) -> f32 {
    var acc = frag_zero()
    return x
}
fn main() {}
"""
    type_error(src, r"frag_zero\(\) is used in kernels, not in @device functions")


def test_fp8_matmul_matches_reference_values():
    # Mixed FP8 types and a k that takes several steps of 32.
    random.seed(3)
    m, n, k = 16, 8, 96
    vals = [0.0, 0.5, -0.5, 1.0, -1.0, 1.5, 2.0, -3.0, 0.25]
    a = np.array([[random.choice(vals) for _ in range(k)] for _ in range(m)])
    b = np.array([[random.choice(vals) for _ in range(n)] for _ in range(k)])
    out, err, code = run(program("f8e4m3", "f8e5m2", "f32", True, a, b, m, n, k))
    assert code == 0, err
    assert np.array_equal(result(out), (a @ b).ravel())
