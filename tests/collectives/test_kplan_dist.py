"""Plans (`neuralese plan`, run by std.kplan) with collectives, on several ranks: all_to_all along the first axis and
along an inner one, all_reduce_sum and sum_values, on the CPU (values checked against NumPy) and on stand-ins for
the driver and NCCL (tests/gpu/fake_cuda.c and fake_nccl.c, which run no kernels, so only what the host does is
checked: devices, launches, the NCCL calls). The cases in tests/cases/kplan/ops.nlt check every other operation on
one rank; collectives need several processes, which nltest cases do not have yet."""

import os
import subprocess
import sys

import numpy as np
import pytest
from test_dist import start
from test_dist_gpu import FAKE_ONLY

from neuralese.compiler import build
from selfhost import samec

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
GPU = os.path.join(ROOT, "tests", "gpu")  # the stand-ins for the driver and NCCL
RUN_PLAN = os.path.join(ROOT, "tests", "kplan", "run_plan.nls")

PROGRAM = """main(x: [4, 4, 3]) -> (a, b, s) {
    a = all_to_all(x, axis=1)
    b = all_to_all(x * 2.0, axis=0)
    s = all_reduce_sum(x) + sum_values(x)
}
"""


@pytest.fixture(scope="module")
def run_plan():
    samec.nlsc()
    with open(RUN_PLAN) as f:
        return build(f.read(), path=RUN_PLAN, compiler="auto")


@pytest.fixture(scope="module")
def fakes(tmp_path_factory):
    d = tmp_path_factory.mktemp("fake_gpu_libs")
    for src, name in (("fake_cuda.c", "libcuda.so.1"), ("fake_nccl.c", "libnccl.so.2")):
        subprocess.run(["cc", "-shared", "-fPIC", "-O1", "-o", str(d / name), os.path.join(GPU, src)], check=True)
    return str(d)


def plan(tmp_path, n):
    (tmp_path / "k.nls").write_text(PROGRAM)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    res = subprocess.run(
        [sys.executable, "-m", "neuralese", "plan", "k.nls", "-o", "k.json"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    xs = [(np.arange(48, dtype=np.float32).reshape(4, 4, 3) * 0.25 + 10 * r).astype(np.float32) for r in range(n)]
    for r, x in enumerate(xs):
        np.save(tmp_path / f"x{r}.npy", x)
    return xs


@pytest.mark.parametrize("n", [2, 4])
def test_collectives_on_the_cpu(run_plan, tmp_path, n):
    xs = plan(tmp_path, n)
    args = [tmp_path / "k.json", "cpu", tmp_path / "out{rank}", "x=" + str(tmp_path / "x{rank}.npy")]
    for r, (out, err, code) in enumerate(start(run_plan, n, args=list(map(str, args)))):
        assert code == 0, out + err
        d = tmp_path / f"out{r}"
        # all_to_all: the axis is cut into n blocks, block r of every rank comes to rank r, in rank order
        blk = 4 // n
        want_a = np.concatenate([x[:, r * blk : (r + 1) * blk] for x in xs], axis=1)
        np.testing.assert_array_equal(np.load(d / "a.npy"), want_a)
        want_b = np.concatenate([(x * 2)[r * blk : (r + 1) * blk] for x in xs], axis=0)
        np.testing.assert_array_equal(np.load(d / "b.npy"), want_b)
        np.testing.assert_array_equal(np.load(d / "s.npy"), sum(xs) * 2)


def test_collectives_on_stand_in_gpus(run_plan, fakes, tmp_path):
    n = 2
    plan(tmp_path, n)
    env = {"LD_LIBRARY_PATH": fakes, "NLS_CUDA_LIBS": fakes, **FAKE_ONLY, "FAKE_CUDA_DEVICES": str(n)}
    env.update(FAKE_CUDA_LOG="1", FAKE_NCCL_LOG="1")
    args = [tmp_path / "k.json", "gpu", tmp_path / "out{rank}", "x=" + str(tmp_path / "x{rank}.npy")]
    for r, (out, err, code) in enumerate(start(run_plan, n, args=list(map(str, args)), env={k: env for k in range(n)})):
        assert code == 0, out + err
        assert f"nccl init rank {r} of {n}" in err
        assert "nccl send/recv" in err and "nccl allreduce" in err
        assert "launch nlsk_std_Dkplan_Dew__f32" in err  # the axis 1 all_to_all reorders blocks with kernels
        for name, shape in (("a", (4, 4, 3)), ("b", (4, 4, 3)), ("s", (4, 4, 3))):
            assert np.load(tmp_path / f"out{r}" / f"{name}.npy").shape == shape


LOOP = """main(x: [4, 4, 3]) -> (z) {
    acc = x
    loop 5 carry (acc) {
        acc = all_to_all(acc * 0.5 + 1.0, axis=1)
    }
    z = acc
}
"""


def loop_plan(tmp_path, n):
    (tmp_path / "k.nls").write_text(LOOP)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    res = subprocess.run(
        [sys.executable, "-m", "neuralese", "plan", "k.nls", "-o", "k.json"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    xs = [(np.arange(48, dtype=np.float32).reshape(4, 4, 3) * 0.25 + 10 * r).astype(np.float32) for r in range(n)]
    for r, x in enumerate(xs):
        np.save(tmp_path / f"x{r}.npy", x)
    return xs


def test_loop_with_a_collective_on_the_cpu(run_plan, tmp_path):
    """The loop that the GPU records in a graph, here on the CPU (fused, no graph): five passes of an elementwise
    step and an all_to_all, against NumPy."""
    n = 2
    xs = loop_plan(tmp_path, n)
    args = [tmp_path / "k.json", "cpu", tmp_path / "out{rank}", "x=" + str(tmp_path / "x{rank}.npy")]
    for out, err, code in start(run_plan, n, args=list(map(str, args))):
        assert code == 0, out + err
    accs = [x.copy() for x in xs]
    for _ in range(5):
        ys = [a * np.float32(0.5) + np.float32(1.0) for a in accs]
        accs = [np.concatenate([y[:, r * 2 : (r + 1) * 2] for y in ys], axis=1) for r in range(n)]
    for r in range(n):
        np.testing.assert_array_equal(np.load(tmp_path / f"out{r}" / "z.npy"), accs[r])


@pytest.mark.parametrize("graphs", ["1", "0"])
def test_loop_in_a_graph_on_stand_in_gpus(run_plan, fakes, tmp_path, graphs):
    """On a GPU the loop's first pass runs on its own (NCCL and the GPU's libraries set up there). After it, each
    pass is split at the all_to_all: the work before it and the work after it are recorded once as two graphs on a
    stream of their own and replayed on every later pass (8 replays for the 4 passes left), and the all_to_all runs
    between them. The stand-in runs no kernels; it does check that nothing in a recording touches the default stream
    or frees memory, which the driver refuses while a graph records. NLS_KPLAN_GRAPHS=0 runs every pass as before."""
    n = 2
    loop_plan(tmp_path, n)
    env = {"LD_LIBRARY_PATH": fakes, "NLS_CUDA_LIBS": fakes, **FAKE_ONLY, "FAKE_CUDA_DEVICES": str(n)}
    env.update(FAKE_CUDA_LOG="1", FAKE_NCCL_LOG="1", NLS_KPLAN_GRAPHS=graphs)
    args = [tmp_path / "k.json", "gpu", tmp_path / "out{rank}", "x=" + str(tmp_path / "x{rank}.npy")]
    for r, (out, err, code) in enumerate(start(run_plan, n, args=list(map(str, args)), env={k: env for k in range(n)})):
        assert code == 0, out + err
        assert np.load(tmp_path / f"out{r}" / "z.npy").shape == (4, 4, 3)
        if graphs == "1":
            assert err.count("graph recorded") == 2, err  # before the all_to_all and after it
            assert err.count("graph replayed") == 8, err
            assert "launch nlsk_std_Dkplan_Dfused__f32" in err
        else:
            assert "graph" not in err
