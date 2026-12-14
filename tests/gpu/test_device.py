"""GPU programs on a real NVIDIA GPU: the PTX the compiler writes, compiled by the driver and run.

Skipped where the driver finds no GPU (the cloud test machines). On a machine with one, `make test` runs these, or
just `python3 -m pytest -q tests/gpu`. Each program checks its own results against the CPU and prints what it found.
"""

import os
import subprocess

import pytest

from neuralese.compiler import build
from selfhost import samec

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SAXPY = os.path.join(ROOT, "examples", "gpu", "saxpy.nls")


GPU = {}


def run(src, path=None, **env):
    """Build src (which every test does, GPU or not, so the programs are checked in the cloud too), then run it where
    there is a GPU."""
    samec.nlsc()
    exe = build(src, path=path, compiler="auto")
    if not GPU["here"]:
        pytest.skip("no GPU here")
    r = subprocess.run([exe], capture_output=True, text=True, timeout=120, env={**os.environ, **env})
    return r.stdout, r.stderr, r.returncode


@pytest.fixture(scope="module", autouse=True)
def gpu():
    samec.nlsc()
    r = subprocess.run(
        [build("import std.gpu\nfn main() { print(gpu.count()) }\n", compiler="auto")], capture_output=True, text=True
    )
    GPU["here"] = r.returncode == 0 and r.stdout.strip() not in ("", "0")


def test_integer_and_loop_kernel():
    src = """
@kernel
fn mix(x: Tensor<i64>, y: Tensor<i32>, n: i64) {
    let i = global_id(0)
    if i >= len(x) { return }
    var acc: i64 = 0
    var k: i64 = 0
    while k < n {
        k += 1
        if k % 3 == 0 { continue }
        acc += (x[i] << 2) / k - (x[i] % 7)
    }
    y[i] = i32(acc & 0xffff)
}

fn main() {
    let n = 10_000
    let x: Tensor<i64> = Tensor.arange(n)
    var want: [int] = []
    for i in 0..n {
        var acc = 0
        for k in 1..21 {
            if k % 3 == 0 { continue }
            acc += (i << 2) / k - i % 7
        }
        want.push(acc & 0xffff)
    }
    let y: Tensor<i32> = Tensor.zeros([n])
    let yg = y.to("cuda")
    mix.launch((n + 127) / 128, 128, x.to("cuda"), yg, 20)
    let got = yg.to("cpu").to_list()
    var bad = 0
    for i in 0..n { if got[i] != want[i] { bad += 1 } }
    print("mismatches: " + str(bad))
}
"""
    out, err, code = run(src)
    assert code == 0, err
    assert out == "mismatches: 0\n"


def test_f64_and_maths():
    src = """
@kernel
fn f(x: Tensor<f64>, y: Tensor<f64>) {
    let i = global_id(0)
    if i < len(x) { y[i] = sqrt(abs(x[i] - 50.0)) + max(x[i], 0.5) - floor(x[i] / 3.0) }
}

fn main() {
    let x: Tensor<f64> = Tensor.linspace(0.0, 100.0, 4096)  # x / 3 is not negative, so i64() is its floor
    let want = (x - 50.0).abs().sqrt() + x.clamp(0.5, 1.0e9) - (x / 3.0).i64().f64()
    let y: Tensor<f64> = Tensor.zeros([4096])
    let yg = y.to("cuda")
    f.launch(16, 256, x.to("cuda"), yg)
    print(yg.to("cpu").allclose(want))
}
"""
    out, err, code = run(src)
    assert code == 0, err
    assert out == "true\n"


def test_index_check():
    src = """
@kernel
fn over(x: Tensor<f32>) {
    let i = global_id(0)
    x[i] = 1.0
}

fn main() {
    let x: Tensor<f32> = Tensor.zeros([100]).to("cuda")
    over.launch(1, 128, x)
    print(x.to("cpu").sum())
}
"""
    out, err, code = run(src)
    assert code == 101
    assert "index 100 is out of range for x of 100 elements (in kernel over)" in err


def test_overflow_check():
    src = """
@kernel
fn grow(x: Tensor<i32>) {
    let i = global_id(0)
    x[i] = x[i] * 65536
}

fn main() {
    let x: Tensor<i32> = Tensor.full([1], 40000)
    let g = x.to("cuda")
    grow.launch(1, 1, g)
    print(g.to("cpu").at(0))
}
"""
    out, err, code = run(src)
    assert code == 101
    assert "integer overflow in * (in kernel grow)" in err


RANGES = """
@kernel
fn fill(y: Tensor<i32>) {
    let tile: Shared<i32> = shared(64)
    let t = thread_id(0)MASK
    tile[t] = i32(t) * 1000 - 7    # in i32 range for every t this kernel can see: no overflow check
    barrier()
    y[global_id(0)] = tile[t]
}

fn main() {
    let y: Tensor<i32> = Tensor.zeros([128])
    let g = y.to("cuda")
    fill.launch(1, 128, g)
    let got = g.to("cpu")
    print(got.at(5))
    print(got.at(127))
}
"""


def test_checks_dropped_only_where_proven():
    # t & 63 is 0..63, so the shared store needs no check and the program runs; plain thread_id(0) can be up to
    # 1023, so the same store keeps its check and the 65th thread stops the program.
    out, err, code = run(RANGES.replace("MASK", " & 63"))
    assert code == 0, err
    assert out.splitlines() == ["4993", str(63 * 1000 - 7)]
    out, err, code = run(RANGES.replace("MASK", ""))
    assert code == 101
    assert "is out of range for tile of 64 elements (in kernel fill)" in err


@pytest.mark.parametrize("cublas", ["on", "off"])
def test_matmul(cublas):
    src = """
import std.gpu
fn main() {
    print(gpu.matmul_library())
    let a: Tensor<f32> = Tensor.randn([300, 200], 1)
    let b: Tensor<f32> = Tensor.randn([200, 100], 2)
    print(a.to("cuda").matmul(b.to("cuda")).to("cpu").allclose(a.matmul(b), 1e-3, 1e-3))
    let c: Tensor<f64> = Tensor.randn([4, 30, 20], 3)
    let d: Tensor<f64> = Tensor.randn([4, 20, 10], 4)
    print(c.to("cuda").matmul(d.to("cuda")).to("cpu").allclose(c.matmul(d), 1e-12, 1e-12))
    let e: Tensor<f64> = Tensor.randn([20, 10], 5)
    print(c.to("cuda").matmul(e.to("cuda")).to("cpu").allclose(c.matmul(e), 1e-12, 1e-12))
}
"""
    out, err, code = run(src, NLS_CUBLAS=cublas)
    assert code == 0, err
    lines = out.splitlines()
    if cublas == "on" and lines[0] == "std.gpu":
        pytest.skip("cuBLAS is not installed here")
    assert lines == ["cuBLAS" if cublas == "on" else "std.gpu", "true", "true", "true"]


def test_std_nn_on_the_gpu_matches_the_cpu_path():
    # std.nn's kernels on the GPU against the same kernels on the CPU path (decision 0014), which tests/gpu/test_nn.py
    # checks against the reference. Both follow the same rounding rules, so the results should agree to the bit;
    # the test allows 1e-6 relative and prints the largest difference of each.
    src = """
import std.nn

# n values that wander between -half and half, steps of a
fn wave(n: int, a: float, half: float) -> Tensor<f32> {
    var v: [float] = []
    for i in 0..n {
        let u = float(i) * a
        v.push(u - floor(u / (2.0 * half)) * 2.0 * half - half)
    }
    return Tensor.from(v).f32()
}

fn diff(a: Tensor<f32>, b: Tensor<f32>) -> float {
    let d = a.to("cpu") - b
    return sqrt((d * d).max()) / max(1.0, sqrt((b * b).max()))
}

fn main() {
    let x: Tensor<f32> = wave(4 * 300, 0.37, 2.5).reshape([4, 300])
    let w: Tensor<f32> = wave(300, 0.7, 0.5) + 1.0
    let g = x.to("cuda")
    print("rms_norm", diff(nn.rms_norm(g, w.to("cuda"), 0.00001), nn.rms_norm(x, w, 0.00001)))
    print("softmax", diff(nn.softmax(g), nn.softmax(x)))
    let s: Tensor<f32> = wave(2 * 64 * 64, 0.71, 4.5).reshape([2, 64, 64])
    print("causal_softmax", diff(nn.causal_softmax(s.to("cuda"), 0.3), nn.causal_softmax(s, 0.3)))
    print("silu_mul", diff(nn.silu_mul(g, g), nn.silu_mul(x, x)))
    let xr: Tensor<f32> = wave(2 * 16 * 3 * 8, 0.13, 1.5).reshape([2, 16, 3, 8])
    let t = nn.rope_tables(16, 8, 10000.0)
    print("apply_rope", diff(nn.apply_rope(xr.to("cuda"), t[0], t[1]), nn.apply_rope(xr, t[0], t[1])))
}
"""
    out, err, code = run(src)
    assert code == 0, err
    print(out)
    for line in out.splitlines():
        name, d = line.split()
        assert float(d) <= 1e-6, line


STREAMS = """
import std.gpu

@kernel
fn saxpy(a: f32, x: Tensor<f32>, y: Tensor<f32>) {
    let i = global_id(0)
    if i < len(x) { y[i] = a * x[i] + y[i] }
}

fn main() {
    let n = 1 << 20
    let blocks = (n + 255) / 256
    let x: Tensor<f32> = Tensor.arange(n).f32() / 1024.0
    let cy: Tensor<f32> = Tensor.ones([n])
    let cz: Tensor<f32> = Tensor.zeros([n])
    for i in 0..10 { saxpy.launch(blocks, 256, 2.0, x, cy) }
    saxpy.launch(blocks, 256, 1.0, cy, cz)
    let gx = x.to("cuda")
    let gy: Tensor<f32> = Tensor.ones([n]).to("cuda")
    let gz: Tensor<f32> = Tensor.zeros([n]).to("cuda")
    let a = gpu.stream("cuda")
    let b = gpu.stream("cuda")
    let t0 = gpu.event("cuda")
    let t1 = gpu.event("cuda")
    let g = gpu.capture(a, fn() { saxpy.launch(blocks, 256, 2.0, gx, gy) })
    a.record(t0)
    for i in 0..10 { g.replay_on(a) }
    a.record(t1)
    b.wait(t1)
    gpu.on(b, fn() { saxpy.launch(blocks, 256, 1.0, gy, gz) })
    b.sync()
    print("graph replays match the CPU:", gy.to("cpu").equal(cy))
    print("stream b waited for a:", gz.to("cpu").equal(cz))
    print("timed:", t1.ms_since(t0) > 0.0)
    g.release()
    let m: Tensor<f32> = Tensor.arange(64 * 64).f32().reshape([64, 64]) / 4096.0
    let gm = m.to("cuda")
    let out: [Tensor<f32>] = []
    let h = a.capture(fn() { out.push(gm.matmul(gm)) })
    h.replay_on(a)
    a.sync()
    print("matmul in a graph:", out[0].to("cpu").allclose(m.matmul(m), 1e-5, 1e-6), gpu.matmul_library())
    h.release()
}
"""


@pytest.mark.parametrize("cublas", ["on", "off"])
def test_streams_events_and_graphs(cublas):
    env = {"NLS_CUBLAS": "off"} if cublas == "off" else {}
    out, err, code = run(STREAMS, **env)
    assert code == 0, err
    lines = out.splitlines()
    assert lines[:3] == ["graph replays match the CPU: true", "stream b waited for a: true", "timed: true"]
    assert lines[3].startswith("matmul in a graph: true")
