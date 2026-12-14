"""f16, bf16, f8e4m3 and f8e5m2 tensors and shared arrays in kernels (docs/decisions/0035-kernel-narrow-types.md).

A kernel reads an element of one of these types as an f32 and rounds an f32 to the type when it stores one, with the
same rules as the CPU's own conversions (.bf16(), .f32() and the rest). The CPU path runs for real and is compared
with the CPU's conversions bit for bit, over random bit patterns and the special values of each type. There is no GPU
here, so the PTX is read as text; the fake driver checks a launch on GPU tensors.
"""

import os
import subprocess

import pytest
from gpu_ops_support import fake, ptx, type_error  # noqa: F401  (fake is a fixture)
from gpu_ops_support import run as run_fake

from neuralese.compiler import build

TYPES = ["f16", "bf16", "f8e4m3", "f8e5m2"]


def run(src):
    exe = build(src, compiler="auto")
    r = subprocess.run([exe], capture_output=True, text=True, timeout=300, env=os.environ)
    return r.stdout, r.stderr, r.returncode


# Bit patterns that sit on the edges of the four formats: zeros, infinities, NaNs with payloads, the largest finite
# values and the halfway points just past them, subnormals and the halfway points around the smallest of them.
# fmt: off
SPECIAL = [
    0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001, 0x7F800001, 0x7FBFFFFF, 0xFFFFFFFF,
    0x3F800000, 0xBF800000, 0x3F808000, 0x3F818000, 0x3F800001, 0x3F7FFFFF,
    0x477FE000, 0x477FEFFF, 0x477FF000, 0x477FF001, 0xC77FF000,  # f16's largest, 65504, and past it
    0x7F7F0000, 0x7F7F7FFF, 0x7F7F8000, 0x7F7FFFFF, 0xFF7F8000,  # bf16's largest and past it
    0x43E00000, 0x43E7FFFF, 0x43E80000, 0x43F00000, 0xC3E80000,  # f8e4m3's largest, 448, and past it
    0x47600000, 0x476FFFFF, 0x47700000, 0x47800000, 0xC7700000,  # f8e5m2's largest, 57344, and past it
    0x33800000, 0x33000000, 0x33000001, 0x33C00000, 0x387FC000, 0x38800000, 0x387FE000,  # f16 subnormals
    0x3B000000, 0x3A800000, 0x3A800001, 0x3B400000, 0x3C800000, 0x3CE00000,  # f8e4m3 subnormals
    0x37800000, 0x37000000, 0x37000001, 0x37C00000, 0x38600000, 0x38700000,  # f8e5m2 subnormals
    0x00000001, 0x00400000, 0x007FFFFF, 0x00800000, 0x80000001,  # f32 subnormals: bf16 keeps some
]
# fmt: on

ROUND_TRIP = """
@kernel
fn from_bits(b: Tensor<i32>, y: Tensor<f32>) {
    let i = global_id(0)
    if i < len(b) { y[i] = f32_from_bits(b[i]) }
}

@kernel
fn bits(y: Tensor<f32>, b: Tensor<i32>) {
    let i = global_id(0)
    if i < len(y) { b[i] = f32_bits(y[i]) }
}

@kernel
fn down(y: Tensor<f32>, x: Tensor<DT>) {
    let i = global_id(0)
    if i < len(y) { x[i] = y[i] }
}

@kernel
fn up(x: Tensor<DT>, y: Tensor<f32>) {
    let i = global_id(0)
    if i < len(x) { y[i] = x[i] }
}

@kernel
fn differ(a: Tensor<i32>, b: Tensor<i32>, out: Tensor<i32>) {
    let i = global_id(0)
    if i < len(a) {
        out[i] = 0
        if a[i] != b[i] { out[i] = 1 }
    }
}

fn blocks(n: int) -> int { return (n + 255) / 256 }

fn count(a: Tensor<i32>, b: Tensor<i32>) -> int {
    let out: Tensor<i32> = Tensor.zeros([a.numel()]).i32()
    differ.launch(blocks(a.numel()), 256, a, b, out)
    return out.sum()
}

fn f32bits(y: Tensor<f32>) -> Tensor<i32> {
    let b: Tensor<i32> = Tensor.zeros([y.numel()]).i32()
    bits.launch(blocks(y.numel()), 256, y, b)
    return b
}

# The kernel's conversion of the f32 values with bit patterns b, both ways, against the CPU's.
fn check(b: Tensor<i32>) {
    let n = b.numel()
    let y: Tensor<f32> = Tensor.zeros([n])
    from_bits.launch(blocks(n), 256, b, y)
    let xk: Tensor<DT> = Tensor.zeros([n]).DT()
    down.launch(blocks(n), 256, y, xk)
    let xh = y.DT()
    let yk: Tensor<f32> = Tensor.zeros([n])
    up.launch(blocks(n), 256, xk, yk)
    let yh: Tensor<f32> = Tensor.zeros([n])
    up.launch(blocks(n), 256, xh, yh)
    print(count(f32bits(yk), f32bits(xh.f32())), count(f32bits(yh), f32bits(xh.f32())))
}

fn main() {
    let n = 100000
    let hi = (Tensor.rand([n], 1).f64() * 65536.0).i64()
    let lo = (Tensor.rand([n], 2).f64() * 65536.0).i64()
    check((hi * 65536 + lo - 2147483648).i32())
    check(Tensor.from(SPECIAL).i32())
}
"""


@pytest.mark.parametrize("dt", TYPES)
def test_conversions_match_the_cpu_bit_for_bit(dt):
    special = ", ".join(str(b - 2**32 if b >= 2**31 else b) for b in SPECIAL)  # as i32 values with those bits
    src = ROUND_TRIP.replace("DT", dt).replace("SPECIAL", "[" + special + "]")
    out, err, code = run(src)
    assert code == 0, err
    # Mismatches: the kernel's rounding against the CPU's, then the kernel's reading against the CPU's.
    assert out.split() == ["0", "0", "0", "0"], out


SHARED = """
@kernel
fn k(x: Tensor<bf16>, y: Tensor<f16>, z: Tensor<f8e4m3>, w: Tensor<f8e5m2>) {
    let t: Shared<bf16> = shared(8)
    let u: Shared<f8e5m2> = shared(8)
    let j = thread_id(0)
    let i = global_id(0)
    t[j] = x[i]
    u[j] = 0
    barrier()
    u[j] += t[(j + 1) % 8] * 2.0
    barrier()
    y[i] = t[7 - j] + 0.001
    y[i] -= 1
    z[i] = u[j]
    w[i] = x[i] * 1000.0
    x[i] += 0.0001
}

fn main() {
    let a: Tensor<f32> = Tensor.from([1.0, -2.5, 3.140625, 1.0e30, -0.0, 100.0, 7.0e-3, 300.0])
    let x = a.bf16()
    let y: Tensor<f16> = Tensor.zeros([8]).f16()
    let z: Tensor<f8e4m3> = Tensor.zeros([8]).f8e4m3()
    let w: Tensor<f8e5m2> = Tensor.zeros([8]).f8e5m2()
    k.launch(1, 8, x, y, z, w)
    print(x.f32().to_list())
    print(y.f32().to_list())
    print(z.f32().to_list())
    print(w.f32().to_list())
    # The same, step by step with the CPU's own conversions.
    let xb = a.bf16().f32()
    let t = xb
    let u = (Tensor.from([t.to_list()[1], t.to_list()[2], t.to_list()[3], t.to_list()[4], t.to_list()[5],
                          t.to_list()[6], t.to_list()[7], t.to_list()[0]]) * 2.0 + 0.0).f32().f8e5m2().f32()
    print((xb + 0.0001).bf16().f32().to_list())
    let back = Tensor.from([t.to_list()[7], t.to_list()[6], t.to_list()[5], t.to_list()[4], t.to_list()[3],
                            t.to_list()[2], t.to_list()[1], t.to_list()[0]]).f32()
    print(((back + 0.001).f16().f32() - 1.0).f16().f32().to_list())
    print(u.f8e4m3().f32().to_list())
    print((xb * 1000.0).f8e5m2().f32().to_list())
}
"""


def test_shared_arrays_and_compound_assignment():
    out, err, code = run(SHARED)
    assert code == 0, err
    lines = out.splitlines()
    assert len(lines) == 8, out
    assert lines[0] == lines[4]  # x[i] += 0.0001, rounded back to bf16
    assert lines[1] == lines[5]  # through a bf16 shared array, rounded to f16 at each store
    assert lines[2] == lines[6]  # an f8e5m2 shared array read and stored as f8e4m3 (0 + -0.0 is 0.0)
    assert lines[3] == lines[7]  # overflow: inf in f8e5m2
    assert "inf" in lines[3] and "nan" in lines[2]


PTX = """
@kernel
fn k(x: Tensor<bf16>, y: Tensor<f8e4m3>, z: Tensor<f16>) {
    let t: Shared<bf16> = shared(64)
    let u: Shared<f8e5m2> = shared(16)
    let i = global_id(0)
    if i < len(x) { t[thread_id(0)] = x[i] * 2.0 }
    barrier()
    if i < len(y) { y[i] = t[thread_id(0)]; u[thread_id(0) % 16] = z[i]; z[i] = u[thread_id(0) % 16] }
}
fn main() {}
"""


def test_ptx_loads_and_stores_the_codes(tmp_path):
    p = ptx(PTX, tmp_path)
    k = p[p.index(".visible .entry nlsk_k") :]
    # Two-byte elements: the index is doubled; one-byte elements are not shifted at all.
    assert "ld.global.u16" in k and "st.shared.u16" in k and "ld.shared.u16" in k
    assert "st.global.u8" in k and "st.shared.u8" in k and "ld.shared.u8" in k
    assert "shl.b64 %rd18, %rd17, 1;" in k
    # 64 bf16 are 128 bytes; shared arrays of these types start on 16 bytes, as tensor-core loads need.
    assert ".shared .align 16 .b8 nls_sh1_t[128];" in k and ".shared .align 16 .b8 nls_sh2_u[16];" in k
    for f in ["bf16__dec", "bf16__enc", "f8e4m3__enc", "f16__dec", "f8e5m2__enc", "f8e5m2__dec", "f16__enc"]:
        assert "call.uni ($r), nlsd_std_Dgpu_D" + f in k, f
        assert ") nlsd_std_Dgpu_D" + f + "(" in p[: p.index(".visible .entry")], f


def test_launch_on_gpu_tensors(fake):  # noqa: F811
    src = """
@kernel
fn up(x: Tensor<bf16>, y: Tensor<f32>) {
    let i = global_id(0)
    if i < len(x) { y[i] = x[i] }
}
fn main() {
    let x = Tensor.from([1.0, 2.0, 3.0]).bf16().to("cuda")
    let y: Tensor<f32> = Tensor.zeros([3]).to("cuda")
    up.launch(1, 32, x, y)
    print(y.device())
}
"""
    out, err, code = run_fake(src, fake, FAKE_CUDA_LOG="1")
    assert code == 0, err
    assert out.strip() == "cuda:0"
    assert any(ln.startswith("launch nlsk_up grid 1 1 1 block 32 1 1") for ln in err.splitlines()), err


K = "@kernel\nfn k(y: Tensor<f32>%s) {\n%s\n}\nfn main() {}\n"


@pytest.mark.parametrize(
    "param, body, msg",
    [
        (", x: Tensor<bool>", "", "a kernel takes a tensor of f32, f64, i32, i64, f16, bf16, f8e4m3 or f8e5m2"),
        ("", "    let t: Shared<bool> = shared(4)", "a shared array holds f32, f64, i32, i64, f16, bf16"),
        ("", "    let t: Shared<bf16> = shared(24577)", "at most 49152 bytes; t would bring it to 49154"),
        (", x: Tensor<bf16>", "    let a: i32 = x[0]", "f32"),
        (", x: Tensor<f16>", "    x[0] = true", "bool"),
    ],
)
def test_errors(param, body, msg):
    type_error(K % (param, body), msg)
