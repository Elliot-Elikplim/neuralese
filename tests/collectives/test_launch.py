"""std.launch, through `nlsc launch N FILE [ARGS...]` and `neuralese launch -n N FILE [ARGS...]`: one process per
rank, in place of torchrun. Checks the environment each rank gets, that a failing rank stops the others (with SIGKILL
for one that ignores SIGTERM), the exit code, and that no shared memory is left behind."""

import os
import signal
import subprocess
import sys
import time

import pytest

from selfhost.samec import nlsc  # sets samec._building: selfhost.nlsc would deadlock on a cold cache

PROG = """
import std.dist
import std.os

fn main() -> int {
    match dist.init() {
        Err(e) => {
            print("init failed: " + e)
            return 1
        }
        Ok(g) => {
            let s = g.all_reduce_i64(Tensor.from([g.rank(), 1]), dist.Op.Sum)
            let args = os.args()
            print("rank", g.rank(), "of", g.size(), "local", g.local_rank(), "sum", s.to_list()[0], s.to_list()[1],
                  "args", args.len() - 1)
            if args.len() > 1 && args[1] == "fail" && g.rank() == 1 { return 3 }
            if args.len() > 1 && args[1] == "die" && g.rank() == 1 { let _ = os.kill(os.pid(), 9) }
            if args.len() > 1 { g.barrier() }
            return 0
        }
    }
}
"""


@pytest.fixture(scope="module")
def prog(tmp_path_factory):
    p = tmp_path_factory.mktemp("launch") / "ranks.nls"
    p.write_text(PROG)
    return str(p)


def launch(argv, timeout=120):
    """Run `nlsc launch ...`; returns (stdout, stderr, code, seconds). Checks that the launch left no shared memory."""
    t = time.monotonic()
    p = subprocess.Popen([nlsc(), "launch", *argv], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out, err = p.communicate(timeout=timeout)
    left = [f for f in os.listdir("/dev/shm") if f.startswith(f"nls-dist-r{p.pid}-")]
    assert left == [], f"shared memory left behind: {left}"
    return out, err, p.returncode, time.monotonic() - t


@pytest.mark.parametrize("n", [1, 2, 4, 8])
def test_every_rank_runs(prog, n):
    out, err, code, _ = launch([str(n), prog])
    assert code == 0, err
    want = {f"rank {r} of {n} local {r} sum {n * (n - 1) // 2} {n} args 0" for r in range(n)}
    assert set(out.splitlines()) == want


def test_arguments_reach_every_rank(prog):
    out, err, code, _ = launch(["2", prog, "a", "b c", "--x"])
    assert code == 0, err
    assert sorted(out.splitlines()) == ["rank 0 of 2 local 0 sum 1 2 args 3", "rank 1 of 2 local 1 sum 1 2 args 3"]


def test_failing_rank_stops_the_others(prog):
    # rank 1 returns 3 while the others wait for it in a barrier: they are stopped and the launch exits with 3
    out, err, code, secs = launch(["4", prog, "fail"])
    assert code == 3
    assert "launch: rank 1 ended with code 3; stopping the other ranks" in err
    assert secs < 30
    # a rank stopped after printing keeps its whole line (output is line-buffered once a rank joins); a rank may
    # also be stopped before it gets to print
    lines = out.splitlines()
    assert "rank 1 of 4 local 1 sum 6 4 args 1" in lines
    assert all(x.startswith("rank ") and x.endswith(" sum 6 4 args 1") for x in lines)


def test_killed_rank_and_its_shared_memory(prog):
    # rank 1 is killed by SIGKILL after joining, so it cannot remove its own files; the launcher does
    _, err, code, _ = launch(["3", prog, "die"])
    assert code == 128 + signal.SIGKILL
    assert "launch: rank 1 ended with code 137" in err


def test_rank_ignoring_sigterm_is_killed():
    script = 'if [ "$NLS_RANK" = 0 ]; then exit 5; fi; trap "" TERM; exec sleep 60'
    _, err, code, secs = launch(["2", "sh", "-c", script])
    assert code == 5
    assert "rank 0 ended with code 5" in err
    assert secs < 20


def test_any_executable(tmp_path):
    out, _, code, _ = launch(["3", "sh", "-c", 'echo "$NLS_RANK $NLS_WORLD $NLS_LOCAL_RANK $NLS_DIST_ID"'])
    assert code == 0
    lines = sorted(out.splitlines())
    assert [x.split()[:3] for x in lines] == [["0", "3", "0"], ["1", "3", "1"], ["2", "3", "2"]]
    assert len({x.split()[3] for x in lines}) == 1  # one id for the whole launch


@pytest.mark.parametrize(
    "argv,code,msg",
    [
        (["0", "true"], 2, "launch: the number of ranks must be from 1 to 1024, not 0"),
        (["2000", "true"], 2, "launch: the number of ranks must be from 1 to 1024, not 2000"),
        (["2", "/nonexistent/program"], 127, "cannot start /nonexistent/program"),
    ],
)
def test_bad_launch(argv, code, msg):
    _, err, got, _ = launch(argv)
    assert got == code
    assert msg in err


def test_neuralese_launch(prog):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    p = subprocess.run(
        [sys.executable, "-m", "neuralese", "launch", "-n", "2", prog], capture_output=True, text=True, env=env
    )
    assert p.returncode == 0, p.stderr
    assert sorted(p.stdout.splitlines()) == ["rank 0 of 2 local 0 sum 1 2 args 0", "rank 1 of 2 local 1 sum 1 2 args 0"]
    p = subprocess.run([sys.executable, "-m", "neuralese", "launch", prog], capture_output=True, text=True, env=env)
    assert p.returncode == 2
    assert "usage: neuralese launch -n N" in p.stderr


def free_addr():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{s.getsockname()[1]}"


@pytest.mark.parametrize("per,nodes", [(1, 2), (2, 2), (2, 3)])
def test_several_machines(prog, per, nodes):
    # every node's launcher on this machine, with rank 0's address: the ranks form one group over TCP
    addr, n = free_addr(), per * nodes
    ps = [
        subprocess.Popen(
            [nlsc(), "launch", str(per), "--nodes", str(nodes), "--node", str(k), "--addr", addr, prog],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for k in reversed(range(nodes))
    ]
    outs = [p.communicate(timeout=120) for p in ps]
    assert all(p.returncode == 0 for p in ps), [e for _, e in outs]
    lines = {x for o, _ in outs for x in o.splitlines()}
    assert lines == {f"rank {r} of {n} local {r % per} sum {n * (n - 1) // 2} {n} args 0" for r in range(n)}


def test_neuralese_launch_on_several_machines(prog):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    addr = free_addr()
    ps = [
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "neuralese",
                "launch",
                "-n",
                "1",
                "--nodes",
                "2",
                "--node",
                str(k),
                "--addr",
                addr,
                prog,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for k in range(2)
    ]
    outs = [p.communicate(timeout=120) for p in ps]
    assert [p.returncode for p in ps] == [0, 0], [e for _, e in outs]
    assert sorted(o.strip() for o, _ in outs) == [
        "rank 0 of 2 local 0 sum 1 2 args 0",
        "rank 1 of 2 local 0 sum 1 2 args 0",
    ]


@pytest.mark.parametrize(
    "argv,msg",
    [
        (["2", "--nodes", "2", "--node", "2", "--addr", "127.0.0.1:1", "true"], "--node must be from 0 to 1, not 2"),
        (["2", "--nodes", "2", "--node", "1", "true"], "a group on 2 machines needs --addr, rank 0's host:port"),
    ],
)
def test_bad_nodes(argv, msg):
    _, err, code, _ = launch(argv)
    assert code == 2
    assert msg in err


def test_any_executable_on_several_machines():
    out, _, code, _ = launch(
        [
            "2",
            "--nodes",
            "3",
            "--node",
            "1",
            "--addr",
            "h:1",
            "sh",
            "-c",
            'echo "$NLS_RANK $NLS_WORLD $NLS_LOCAL_RANK $NLS_DIST_ADDR ${NLS_DIST_ID-none}"',
        ]
    )
    assert code == 0
    assert sorted(out.splitlines()) == ["2 6 0 h:1 none", "3 6 1 h:1 none"]
