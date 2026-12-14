"""Streams, events and CUDA graphs (docs/decisions/0015-streams-graphs.md) on a machine without a GPU.

The programs run against tests/gpu/fake_cuda.c, whose streams queue their work until something waits for it, whose
graphs record work and replay it with the recorded arguments, and which poisons freed memory and fails a kernel that
touches it. So these tests check ordering (a missing event shows as stale data), what a graph keeps alive, the steps
that cannot be recorded, and that matrix products and collectives go on the current stream. Real overlap and timing
need a GPU: tests/gpu/test_device.py runs a graph there when there is one.
"""

import os
import subprocess
import uuid

import pytest
import test_gpu

from neuralese.compiler import build
from selfhost import samec
from support import clean_environ

HERE = os.path.dirname(os.path.abspath(__file__))
fake = test_gpu.fake  # the stand-in driver and cuBLAS, built once per session
fake_blas = test_gpu.fake_blas
KERNEL = test_gpu.KERNEL
run = test_gpu.run


def prog(body, kernel=True):
    return "import std.gpu\n" + (KERNEL if kernel else "") + "\nfn main() {\n" + body + "}\n"


def lines(out):
    return out.splitlines()


SETUP = """    let x: Tensor<f32> = Tensor.arange(4).f32().to("cuda")
    let y: Tensor<f32> = Tensor.ones([4]).to("cuda")
"""


GRAPH = """    let s = gpu.stream("cuda")
    let g = gpu.capture(s, fn() { saxpy.launch(1, 4, 2.0, x, y) })
    print(y.to("cpu").to_list())
    g.replay()
    g.replay()
    g.replay()
    print(y.to("cpu").to_list())
    let one: Tensor<f32> = Tensor.ones([4])
    gpu.copy_f32(x, one)
    g.replay_on(s)
    print(y.to("cpu").to_list())
    g.release()
"""


def test_graph_records_then_replays(fake):
    out, err, code = run(prog(SETUP + GRAPH), fake, FAKE_CUDA_LOG="1")
    assert code == 0, err
    assert lines(out) == [
        "[1.0, 1.0, 1.0, 1.0]",
        "[1.0, 7.0, 13.0, 19.0]",
        "[3.0, 9.0, 15.0, 21.0]",
    ]
    assert "stream 1 records" in err
    assert "launch nlsk_saxpy grid 1 1 1 block 4 1 1 stream 1 (recorded)" in err
    assert "graph recorded: 1 steps" in err
    assert err.count("graph replayed on stream 0") == 3
    assert "graph replayed on stream 1" in err


def test_graph_keeps_what_it_uses_until_released(fake):
    # x is made and dropped inside record(); the graph keeps its 16 bytes until g.release(). y is 32 bytes.
    src = (
        "import std.gpu\n"
        + KERNEL
        + """
fn record(s: gpu.Stream, y: Tensor<f32>) -> gpu.Graph {
    let x: Tensor<f32> = Tensor.arange(4).f32().to("cuda")
    return gpu.capture(s, fn() { saxpy.launch(1, 4, 1.0, x, y) })
}

fn main() {
    let y: Tensor<f32> = Tensor.zeros([8]).to("cuda")
    let g = record(gpu.stream("cuda"), y)
    g.replay()
    g.replay()
    print(y.to("cpu").to_list())
    g.release()
    print("released")
}
"""
    )
    out, err, code = run(src, fake, FAKE_CUDA_LOG="1")
    assert code == 0, err
    assert lines(out) == ["[0.0, 2.0, 4.0, 6.0, 0.0, 0.0, 0.0, 0.0]", "released"]
    freed = err.index("free 16 bytes")
    assert freed > err.rindex("graph replayed")
    assert "free 32 bytes" not in err[:freed]


@pytest.mark.parametrize("blas", ["cuBLAS", "std.gpu"])
def test_matrix_products_in_a_graph(fake, fake_blas, blas):
    # The result is made inside the recording and kept by the graph; cuBLAS's work goes on the recording stream.
    src = prog(
        """    let a: Tensor<f32> = Tensor.arange(6).f32().reshape([2, 3])
    let b: Tensor<f32> = Tensor.arange(6).f32().reshape([3, 2]) - 2.0
    let ga = a.to("cuda")
    let gb = b.to("cuda")
    let out: [Tensor<f32>] = []
    let s = gpu.stream("cuda")
    let g = s.capture(fn() {
        let z = gpu.zeros_like_f32(ga)
        out.push(ga.matmul(gb))
        out.push(z)
    })
    g.replay_on(s)
    print(gpu.matmul_library())
    print(out[0].to("cpu").equal(a.matmul(b)), out[1].to("cpu").to_list())
""",
        kernel=False,
    )
    env = {"NLS_CUBLAS": "off"} if blas == "std.gpu" else {}
    out, err, code = run(src, fake, NLS_CUDA_LIBS=fake_blas, FAKE_CUDA_LOG="1", **env)
    assert code == 0, err
    assert lines(out) == [blas, "true [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]"]
    if blas == "cuBLAS":
        assert "library work on stream 1 (recorded)" in err
    else:
        assert "launch nlsk_std_Dgpu_Dmatmul__f32 grid 1 1 1 block 16 16 1 stream 1 (recorded)" in err


def test_matrix_product_on_a_stream(fake, fake_blas):
    src = prog(
        """    let a: Tensor<f32> = Tensor.arange(4).f32().reshape([2, 2])
    let ga = a.to("cuda")
    let s = gpu.stream("cuda")
    let out: [Tensor<f32>] = []
    gpu.on(s, fn() { out.push(ga.matmul(ga)) })
    print(out[0].to("cpu").equal(a.matmul(a)))
""",
        kernel=False,
    )
    out, err, code = run(src, fake, NLS_CUDA_LIBS=fake_blas, FAKE_CUDA_LOG="1")
    assert code == 0, err
    assert lines(out) == ["true"]
    assert "library work on stream 1\n" in err


@pytest.mark.parametrize(
    "body, msg",
    [
        (
            "gpu.sync()",
            "waiting for the GPU cannot be done while a graph records (gpu.capture on stream 1 of cuda:0)",
        ),
        (
            'let c = x.to("cpu")',
            "moving a tensor between the CPU and a GPU cannot be done while a graph records",
        ),
        ('let c = y.to("cuda")', None),  # already there: nothing to copy, allowed
        (
            "saxpy.launch(1, 4, 1.0, cx, cy)",
            "running a kernel on CPU tensors (it runs at once, on the CPU) cannot be",
        ),
        (
            "gpu.copy_f32(x, cx)",
            "copying a tensor from the CPU cannot be done while a graph records",
        ),
        (
            "gpu.on(t, fn() { saxpy.launch(1, 4, 1.0, x, y) })",
            "gpu.on: stream 2 while a graph records on stream 1",
        ),
        (
            "let h = gpu.capture(t, fn() { })",
            "gpu.capture: a graph is already recording on stream 1 of cuda:0",
        ),
        (
            'let u = gpu.stream("cuda")',
            "making a stream cannot be done while a graph records",
        ),
        ("t.sync()", "waiting for a stream cannot be done while a graph records"),
        ("e.sync()", "waiting for an event cannot be done while a graph records"),
        ("t.record(e)", "recording an event cannot be done while a graph records"),
    ],
)
def test_steps_a_graph_cannot_hold(fake, body, msg):
    src = prog(
        SETUP
        + """    let cx: Tensor<f32> = Tensor.ones([4])
    let cy: Tensor<f32> = Tensor.ones([4])
    let s = gpu.stream("cuda")
    let t = gpu.stream("cuda")
    let e = gpu.event("cuda")
    let g = gpu.capture(s, fn() {
        saxpy.launch(1, 4, 1.0, x, y)
        BODY
    })
    print("recorded")
""".replace("BODY", body)
    )
    out, err, code = run(src, fake)
    if msg is None:
        assert code == 0, err
        assert lines(out) == ["recorded"]
        return
    assert code == 101, out
    assert msg in err
    assert "recorded" not in out


@pytest.fixture(scope="session")
def old_driver(tmp_path_factory):
    d = tmp_path_factory.mktemp("fake_cuda_old")
    subprocess.run(
        [
            "cc",
            "-shared",
            "-fPIC",
            "-O1",
            "-DFAKE_NO_STREAMS",
            "-o",
            str(d / "libcuda.so.1"),
            os.path.join(HERE, "fake_cuda.c"),
        ],
        check=True,
    )
    return str(d)


def test_a_driver_without_streams(old_driver):
    # Everything else still runs; the first stream names what the driver lacks.
    src = prog(
        SETUP + '    saxpy.launch(1, 4, 1.0, x, y)\n    print(y.to("cpu").to_list())\n    let s = gpu.stream("cuda")\n'
    )
    out, err, code = run(src, old_driver)
    assert code == 101
    assert lines(out) == ["[1.0, 2.0, 3.0, 4.0]"]
    assert "gpu.stream: the NVIDIA driver is too old for streams and graphs: it has no cuStreamCreate" in err


# -- collectives on the current stream --------------------------------------------------------------------------------
DIST = """import std.dist
import std.gpu

@kernel
fn saxpy(a: f32, x: Tensor<f32>, y: Tensor<f32>) {
    let i = global_id(0)
    if i < len(x) { y[i] = a * x[i] + y[i] }
}

fn main() {
    let g = dist.init().unwrap()
    let x: Tensor<f32> = Tensor.ones([4]).to(g.gpu())
    let y: Tensor<f32> = Tensor.zeros([4]).to(g.gpu())
    let s = gpu.stream(g.gpu())
    let out: [Tensor<f32>] = []
    gpu.on(s, fn() {
        saxpy.launch(1, 4, float(g.rank() + 1), x, y)
        out.push(g.all_reduce_f32(y, dist.Op.Sum))
    })
    print(out[0].to("cpu").to_list())
}
"""


def test_collectives_go_on_the_current_stream(fake, tmp_path_factory):
    # NCCL is given the stream; the fake NCCL first finishes the work queued on it, as NCCL's kernels would wait.
    d = tmp_path_factory.mktemp("fake_gpu_libs")
    for src, name in (("fake_cuda.c", "libcuda.so.1"), ("fake_nccl.c", "libnccl.so.2")):
        subprocess.run(
            [
                "cc",
                "-shared",
                "-fPIC",
                "-O1",
                "-o",
                str(d / name),
                os.path.join(HERE, src),
            ],
            check=True,
        )
    samec.nlsc()
    exe = build(DIST, compiler="auto")
    run_id = "t" + uuid.uuid4().hex[:12]
    ps = []
    for r in range(2):
        e = {
            **clean_environ(),
            "NLS_RANK": str(r),
            "NLS_WORLD": "2",
            "NLS_LOCAL_RANK": str(r),
            "NLS_DIST_ID": run_id,
            "LD_LIBRARY_PATH": str(d),
            "NLS_CUDA_LIBS": str(d),
            **test_gpu.FAKE_ONLY,
            "FAKE_CUDA_DEVICES": "2",
            "FAKE_NCCL_LOG": "1",
        }
        ps.append(subprocess.Popen([exe], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=e))
    res = []
    try:
        for p in ps:
            o, err = p.communicate(timeout=60)
            res.append((o, err, p.returncode))
    finally:
        for p in ps:
            if p.poll() is None:
                p.kill()
    for o, err, code in res:
        assert code == 0, err
        assert lines(o) == ["[3.0, 3.0, 3.0, 3.0]"]
        assert "nccl on stream 1" in err
