"""std.dist on GPU tensors, run against stand-ins for the driver and for NCCL: through NCCL, and through our own
transports p2p (GPU memory shared between processes) and staged (through the CPU), from nls_dist.h.

tests/gpu/fake_cuda.c (device memory is host memory; FAKE_CUDA_DEVICES sets how many GPUs it reports) and
tests/gpu/fake_nccl.c (ranks meet in shared memory) are built into one folder, found through LD_LIBRARY_PATH and
NLS_CUDA_LIBS. This checks what nls_gpu.h asks of NCCL (the run's id shared from rank 0, one communicator per rank on
the GPU of its local rank, grouped sends and receives for all_to_all, element types and operations for all_reduce)
and that results come back on the right GPU. It cannot check NCCL itself, its speed, or GPUs talking to each other:
that needs a machine with two or more GPUs.
"""

import os
import subprocess

import numpy as np
import pytest
from test_dist import ENV, start

from neuralese.compiler import build
from selfhost import samec

HERE = os.path.dirname(os.path.abspath(__file__))
GPU = os.path.join(HERE, "..", "gpu")


# NCCL and cuBLAS are looked for only in NLS_CUDA_LIBS, so a real copy on the machine (PyTorch's, say) never stands
# in for the fakes (tests/gpu/test_gpu.py does the same).
FAKE_ONLY = {"NLS_CUDA_SEARCH": "off"}


@pytest.fixture(scope="module")
def fakes(tmp_path_factory):
    d = tmp_path_factory.mktemp("fake_gpu_libs")
    for src, name in (("fake_cuda.c", "libcuda.so.1"), ("fake_nccl.c", "libnccl.so.2")):
        subprocess.run(["cc", "-shared", "-fPIC", "-O1", "-o", str(d / name), os.path.join(GPU, src)], check=True)
    return str(d)


def gpu_env(fakes, n, **extra):
    e = {"LD_LIBRARY_PATH": fakes, "NLS_CUDA_LIBS": fakes, **FAKE_ONLY, "FAKE_CUDA_DEVICES": str(n), **extra}
    return {r: e for r in range(n)}


def exe(src):
    samec.nlsc()
    return build(src, compiler="auto")  # GPU programs are built by the self-hosted compiler


PROGRAM = """import std.dist

fn main() {
    let g = dist.init().unwrap()
    let n = g.size()
    let r = g.rank()
    let x: Tensor<f32> = Tensor.arange(n * 3 * 2).f32().reshape([n * 3, 2]) + float(100 * r)
    let y = g.all_to_all_f32(x.to(g.gpu()))
    print(y.device(), y.to("cpu").to_list())
    let b: Tensor<bf16> = (Tensor.arange(4).f32() * 0.5 + float(r)).bf16()
    let s = g.all_reduce_bf16(b.to(g.gpu()), dist.Op.Sum)
    print(s.device(), s.to("cpu").to_list())
    let m = g.all_reduce_i64(Tensor.from([r, -r]).to(g.gpu()), dist.Op.Max)
    print(m.to("cpu").to_list())
    print(g.gpu_library())
}
"""


@pytest.mark.parametrize("n", [2, 4, 8])
def test_gpu_collectives_through_nccl(fakes, n):
    res = start(exe(PROGRAM), n, env=gpu_env(fakes, n, FAKE_NCCL_LOG="1"))
    for r, (o, err, code) in enumerate(res):
        assert code == 0, err
        lines = o.splitlines()
        x = [np.arange(n * 6, dtype=np.float32).reshape(n * 3, 2) + 100 * j for j in range(n)]
        want = np.concatenate([x[j][3 * r : 3 * r + 3] for j in range(n)])
        assert lines[0] == f"cuda:{r} {want.reshape(-1).tolist()}"
        want_s = [float(sum(np.float32(k * 0.5 + j) for j in range(n))) for k in range(4)]
        assert lines[1] == f"cuda:{r} {want_s}"
        assert lines[2] == f"[{n - 1}, 0]"
        assert lines[3] == "NCCL 2.21.5"
        assert f"nccl init rank {r} of {n}" in err
        assert f"nccl send/recv rank {r} bytes {n * 3 * 2 * 4} ops {2 * n}" in err
        assert f"nccl allreduce rank {r} count 4 op 0" in err


def test_one_rank_on_a_gpu_needs_no_nccl(fakes):
    """A run of one copies on the GPU and never opens NCCL."""
    e = {**ENV, "LD_LIBRARY_PATH": fakes, "NLS_CUDA_LIBS": "/nonexistent", **FAKE_ONLY, "FAKE_NCCL_LOG": "1"}
    r = subprocess.run([exe(PROGRAM)], capture_output=True, text=True, env=e, timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines()[0] == "cuda:0 [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]"
    assert "nccl" not in r.stderr


def test_nccl_asked_for_but_missing(fakes, tmp_path):
    """NLS_DIST_GPU=nccl without NCCL stops every rank and says how to get it."""
    os.symlink(os.path.join(fakes, "libcuda.so.1"), tmp_path / "libcuda.so.1")
    e = {
        "LD_LIBRARY_PATH": str(tmp_path),
        "NLS_CUDA_LIBS": str(tmp_path),
        **FAKE_ONLY,
        "FAKE_CUDA_DEVICES": "2",
        "NLS_DIST_GPU": "nccl",
    }
    res = start(exe(PROGRAM), 2, env={0: e, 1: e})
    for _, err, code in res:
        assert code == 101
        assert err.strip().splitlines()[-1].startswith("panic: collectives on a GPU need NCCL: NCCL was not found")


def test_wrong_gpu(fakes):
    src = """import std.dist

fn main() {
    let g = dist.init().unwrap()
    let x: Tensor<f32> = Tensor.zeros([4]).to("cuda:0")
    let _ = g.all_reduce_f32(x, dist.Op.Sum)
}
"""
    res = start(exe(src), 2, env=gpu_env(fakes, 2))
    assert res[0][2] == 0 or res[0][2] == 101  # rank 0 may stop because rank 1 did
    assert res[1][2] == 101
    assert res[1][1].strip().splitlines()[-1] == (
        "panic: rank 1 gave a collective a tensor on cuda:0; a rank uses the GPU of its local rank, cuda:1"
    )


def test_cpu_and_gpu_mixed(fakes):
    """Ranks that pass the same shape on different devices are told so."""
    src = """import std.dist

fn main() {
    let g = dist.init().unwrap()
    var x: Tensor<f32> = Tensor.zeros([4])
    if g.rank() == 1 { x = x.to(g.gpu()) }
    let _ = g.all_reduce_f32(x, dist.Op.Sum)
}
"""
    res = start(exe(src), 2, env=gpu_env(fakes, 2))
    assert res[0][2] == 101
    assert "rank 1 called all_reduce (sum) of a Tensor<f32>[4] on a GPU" in res[0][1]


# -- our own GPU transports -------------------------------------------------------------------------------------------
# Without NCCL: the driver stand-in alone. FAKE_CUDA_IPC=1 lets processes share its memory (files in /dev/shm), as a
# real driver on Linux does; without it, sharing fails as on WSL. Each collective is done on the GPU and on the CPU,
# and both must give the same bits: the CPU transport is the reference.

OWN = """import std.dist

fn show(g: dist.Group, x: Tensor<f32>) {
    let a = g.all_to_all_f32(x.to(g.gpu()))
    let b = g.all_to_all_f32(x)
    print(a.device() == g.gpu(), a.to("cpu").equal(b), b.shape())
}

fn main() {
    let g = dist.init().unwrap()
    let n = g.size()
    let r = g.rank()
    for round in 0..3 {
        # all_to_all, small then past the first shared buffer (1 MiB), then small again
        show(g, Tensor.randn([n * 3, 2], r * 10 + round).f32() * 3.0)
        show(g, Tensor.randn([n * 4096, 80], r * 10 + round).f32())
        show(g, Tensor.randn([n, 5], r * 10 + round).f32())
        for op in [dist.Op.Sum, dist.Op.Max, dist.Op.Min] {
            let f: Tensor<f32> = Tensor.randn([37], r + round).f32() * 5.0
            let f2 = g.all_reduce_f32(f.to(g.gpu()), op).to("cpu")
            print(f2.equal(g.all_reduce_f32(f, op)), f2.shape())
            let d: Tensor<f64> = Tensor.randn([3, 4], r + round).f64()
            print(g.all_reduce_f64(d.to(g.gpu()), op).to("cpu").equal(g.all_reduce_f64(d, op)))
            let i: Tensor<i32> = (Tensor.randn([9], r + round).f32() * 1000.0).i32()
            print(g.all_reduce_i32(i.to(g.gpu()), op).to("cpu").equal(g.all_reduce_i32(i, op)))
            let k: Tensor<i64> = Tensor.from([r, -r, r * r, 7])
            print(g.all_reduce_i64(k.to(g.gpu()), op).to("cpu").equal(g.all_reduce_i64(k, op)))
            let h: Tensor<bf16> = (Tensor.randn([6], r).f32() * 2.0).bf16()
            print(g.all_reduce_bf16(h.to(g.gpu()), op).to("cpu").equal(g.all_reduce_bf16(h, op)))
        }
    }
    let big: Tensor<f32> = Tensor.randn([5000], r).f32()
    print(g.all_reduce_f32(big.to(g.gpu()), dist.Op.Sum).to("cpu").equal(g.all_reduce_f32(big, dist.Op.Sum)))
    var nan: Tensor<f32> = Tensor.zeros([3])
    if r == 1 { nan = Tensor.from([0.0, 1.0, 0.0]).f32() / Tensor.from([0.0, 1.0, 1.0]).f32() }
    print(g.all_reduce_f32(nan.to(g.gpu()), dist.Op.Max).to("cpu").to_list())
    print(g.gpu_library())
}
"""


def own_env(fakes, tmp_path, n, ipc, **extra):
    os.makedirs(tmp_path / "cuda", exist_ok=True)
    if not os.path.exists(tmp_path / "cuda" / "libcuda.so.1"):
        os.symlink(os.path.join(fakes, "libcuda.so.1"), tmp_path / "cuda" / "libcuda.so.1")
    d = str(tmp_path / "cuda")
    e = {
        "LD_LIBRARY_PATH": d,
        "NLS_CUDA_LIBS": d,
        **FAKE_ONLY,
        "FAKE_CUDA_DEVICES": str(n),
        "FAKE_CUDA_LOG": "1",
        **extra,
    }
    if ipc:
        e["FAKE_CUDA_IPC"] = "1"
    return {r: e for r in range(n)}


def fake_files():
    # The stand-in's shared GPU memory is a file per allocation, removed when the process exits normally. A rank that
    # std.dist stops leaves without that, so tests that stop ranks run without FAKE_CUDA_IPC (the driver frees it).
    return {f for f in os.listdir("/dev/shm") if f.startswith("fake-cuda-")}


def leaked(before):
    """Files a process left behind: new since `before`, from a process (fake-cuda-PID-N) that has ended, and still
    there after it ended. Files of other tests' ranks that are still running are not leaks."""
    out = set()
    for f in fake_files() - before:
        pid = int(f.split("-")[2])
        try:
            os.kill(pid, 0)
            continue  # still running
        except ProcessLookupError:
            pass
        except PermissionError:
            continue
        if os.path.exists("/dev/shm/" + f):
            out.add(f)
    return out


@pytest.mark.parametrize("n, chunk", [(2, None), (4, None), (8, None), (3, "4096"), (4, "256")])
@pytest.mark.parametrize("transport, ipc", [("p2p", True), ("staged", False), ("staged", True)])
def test_own_transports(fakes, tmp_path, n, chunk, transport, ipc):
    """With NLS_DIST_CHUNK set, the large all_to_all moves in hundreds of pieces and the all_reduces in several."""
    before = fake_files()
    extra = {"NLS_DIST_CHUNK": chunk} if chunk else {}
    res = start(exe(OWN), n, env=own_env(fakes, tmp_path, n, ipc, NLS_DIST_GPU=transport, **extra))
    library = "std.dist p2p (GPU to GPU)" if transport == "p2p" else "std.dist staged (through the CPU)"
    for o, err, code in res:
        assert code == 0, err
        lines = o.splitlines()
        assert len(lines) == 3 * (3 + 3 * 5) + 3
        for line in lines[:-2]:
            assert line.startswith("true"), line
            assert "false" not in line, line
        assert lines[-2] == "[nan, 1.0, 0.0]", lines[-2]
        assert lines[-1] == library
        if transport == "p2p":
            assert "ipc open" in err  # the data went GPU to GPU
            assert "reduce f32 count" in err and "reduce i32 count" in err  # every rank has a share of these
            if chunk == "256":
                assert "reduce f32 count 64 op 0" in err  # the large all_reduce went in pieces of 64 elements
        else:
            assert "ipc open" not in err and "reduce " not in err
    assert leaked(before) == set()


def test_auto_without_nccl(fakes, tmp_path):
    """Unset NLS_DIST_GPU takes NCCL when there is one (test_gpu_collectives_through_nccl), then p2p, then staged."""
    for ipc, library in ((True, "std.dist p2p (GPU to GPU)"), (False, "std.dist staged (through the CPU)")):
        res = start(exe(PROGRAM), 2, env=own_env(fakes, tmp_path, 2, ipc))
        for o, err, code in res:
            assert code == 0, err
            assert o.splitlines()[-1] == library


def test_auto_takes_what_every_rank_can(fakes, tmp_path):
    """One rank that cannot share GPU memory makes every rank stage through the CPU."""
    env = own_env(fakes, tmp_path, 2, True)
    env[1] = {k: v for k, v in env[1].items() if k != "FAKE_CUDA_IPC"}
    res = start(exe(PROGRAM), 2, env=env)
    for o, err, code in res:
        assert code == 0, err
        assert o.splitlines()[-1] == "std.dist staged (through the CPU)"


def test_p2p_where_memory_cannot_be_shared(fakes, tmp_path):
    res = start(exe(PROGRAM), 2, env=own_env(fakes, tmp_path, 2, False, NLS_DIST_GPU="p2p"))
    for _, err, code in res:
        assert code == 101
        assert (
            err.strip()
            .splitlines()[-1]
            .endswith(
                "NLS_DIST_GPU is p2p, but the NVIDIA driver cannot share GPU memory between processes here: unknown error;"
                " use staged"
            )
        )


def test_unknown_gpu_transport(fakes, tmp_path):
    res = start(exe(PROGRAM), 2, env=own_env(fakes, tmp_path, 2, False, NLS_DIST_GPU="tcp"))
    for _, err, code in res:
        assert code == 101
        assert "NLS_DIST_GPU is tcp; the GPU transports are auto, p2p, staged and nccl" in err


def test_library_before_the_first_collective(fakes, tmp_path):
    """gpu_library() before any GPU collective is not a collective itself: each rank says what it would bring."""
    src = """import std.dist

fn main() {
    let g = dist.init().unwrap()
    let x: Tensor<f32> = Tensor.zeros([2]).to(g.gpu())
    if g.rank() == 0 { print(g.gpu_library(), x.shape()) }
}
"""
    res = start(exe(src), 2, env=gpu_env(fakes, 2))
    assert res[0][2] == 0 and res[1][2] == 0
    assert res[0][0].strip() == "NCCL 2.21.5 [2]"


@pytest.mark.parametrize("gpu", ["staged", "auto"])
def test_gpu_tensors_over_tcp(fakes, tmp_path, gpu):
    """With NLS_DIST_ADDR the ranks may be on different machines: staged goes through the CPU and TCP, and auto takes
    it even where GPU memory could be shared, as p2p only works on one machine."""
    from test_dist_tcp import addr

    a = addr()
    env = own_env(fakes, tmp_path, 3, True, NLS_DIST_GPU=gpu, NLS_DIST_CHUNK="4096")
    env = {r: {**e, "NLS_DIST_ADDR": a} for r, e in env.items()}
    res = start(exe(OWN), 3, env=env)
    for o, err, code in res:
        assert code == 0, err
        lines = o.splitlines()
        assert len(lines) == 3 * (3 + 3 * 5) + 3
        assert all(line.startswith("true") and "false" not in line for line in lines[:-2])
        assert lines[-2] == "[nan, 1.0, 0.0]"
        assert lines[-1] == "std.dist staged (through the CPU)"
        assert "ipc open" not in err


def test_p2p_over_tcp(fakes, tmp_path):
    from test_dist_tcp import addr

    a = addr()
    env = {r: {**e, "NLS_DIST_ADDR": a} for r, e in own_env(fakes, tmp_path, 2, False, NLS_DIST_GPU="p2p").items()}
    for _, err, code in start(exe(PROGRAM), 2, env=env):
        assert code == 101
        assert (
            "NLS_DIST_GPU is p2p, which shares GPU memory on one machine; with NLS_DIST_ADDR use staged or nccl" in err
        )
