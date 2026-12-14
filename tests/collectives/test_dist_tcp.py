"""std.dist over TCP: with NLS_DIST_ADDR the ranks may be on different machines, and the group (joining, the check
that every rank makes the same call, barriers) and the CPU collectives go over TCP connections. Tested here with every
rank on 127.0.0.1, against the same NumPy references as the shared-memory transport (test_dist.py)."""

import os
import socket
import subprocess
import time
import uuid

import pytest
from test_dist import ENV, REDUCE, build, check, program, start, stopped


def addr():
    """A free port on this machine, for rank 0 to listen on."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"127.0.0.1:{port}"


def tcp(n, **extra):
    a = addr()
    return {r: {"NLS_DIST_ADDR": a, **extra} for r in range(n)}


def run_ids():
    return {f for f in os.listdir("/dev/shm") if f.startswith("nls-dist-")}


@pytest.mark.parametrize("n, chunk", [(2, None), (3, "256"), (8, None), (8, "256")])
@pytest.mark.parametrize("dt", ["f32", "f64", "i32", "i64", "bf16", "f16", "u8", "f8e4m3"])
def test_collectives_over_tcp(dt, n, chunk):
    """The same bits as on one machine. With 256-byte pieces all_reduce combines in many pieces."""
    before = run_ids()
    extra = {"NLS_DIST_CHUNK": chunk} if chunk else {}
    exe = build(program(dt, dt in REDUCE))
    check(dt, n, start(exe, n, env=tcp(n, **extra)), dt in REDUCE)
    assert run_ids() == before  # nothing in /dev/shm: the group lives in its connections


def test_gather_str_and_barrier():
    src = """import std.dist
import std.strings

fn main() {
    let g = dist.init().unwrap()
    g.barrier()
    let words = g.all_gather_str("rank " + str(g.rank()) + strings.repeat("x", g.rank() * 3000))
    for w in words { print(len(w)) }
    print(g.all_gather_str("")[0] == "")
    g.barrier()
}
"""
    res = start(build(src), 4, env=tcp(4))
    for o, err, code in res:
        assert code == 0, err
        assert o.split() == ["6", "3006", "6006", "9006", "true"]


def test_rank_zero_starts_last():
    """The other ranks try again until rank 0 listens."""
    src = """import std.dist

fn main() {
    let g = dist.init().unwrap()
    print(g.all_reduce_i64(Tensor.from([g.rank() + 1]), dist.Op.Sum).to_list())
}
"""
    exe = build(src)
    a = addr()
    run = "t" + uuid.uuid4().hex[:12]
    ps = []
    for r in (2, 1, 0):
        e = {
            **ENV,
            "NLS_RANK": str(r),
            "NLS_WORLD": "3",
            "NLS_LOCAL_RANK": str(r),
            "NLS_DIST_ID": run,
            "NLS_DIST_ADDR": a,
        }
        ps.append(subprocess.Popen([exe], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=e))
        if r == 1:
            time.sleep(1.0)
    for p in ps:
        out, err = p.communicate(timeout=60)
        assert p.returncode == 0, err
        assert out.strip() == "[6]"


def test_shapes_differ_over_tcp():
    src = """import std.dist

fn main() {
    let g = dist.init().unwrap()
    let x: Tensor<f32> = Tensor.zeros([4, 2 + g.rank()])
    let _ = g.all_to_all_f32(x)
}
"""
    res = stopped(start(build(src), 2, env=tcp(2)))
    assert all(code == 101 for code, _ in res)
    assert "this rank called all_to_all of a Tensor<f32>[4, 2] on the CPU, rank 1 called all_to_all of a " in res[0][1]


def test_rank_ends_while_others_wait_over_tcp():
    """Rank 0 sees rank 1's connection close; rank 2, waiting on rank 0, then sees rank 0's close."""
    src = """import std.dist

fn main() {
    let g = dist.init().unwrap()
    if g.rank() == 1 { return }
    let _ = g.all_reduce_f64(Tensor.zeros([3]), dist.Op.Sum)
}
"""
    res = stopped(start(build(src), 3, env=tcp(3)))
    assert res[1] == (0, "")
    what = "all_reduce (sum) of a Tensor<f64>[3] on the CPU"
    assert res[0] == (101, f"panic: rank 0 of 3: rank 1 ended while this rank waited for it in {what}")
    assert res[2] == (101, f"panic: rank 2 of 3: rank 0 ended while this rank waited for it in {what}")


def test_timeout_over_tcp():
    src = """import std.dist
import std.time

fn main() {
    let g = dist.init().unwrap()
    if g.rank() == 0 {
        let t0 = time.monotonic_ns()
        while time.monotonic_ns() - t0 < 3000000000 {}
    }
    g.barrier()
}
"""
    env = tcp(2)
    env[1]["NLS_DIST_TIMEOUT"] = "0.5"
    res = stopped(start(build(src), 2, env=env))
    assert res[1] == (
        101,
        "panic: rank 1 of 2: waited 0.5 s for the other ranks in barrier (NLS_DIST_TIMEOUT); a rank may be stuck or may "
        "have skipped this call",
    )


INIT = """import std.dist

fn main() {
    match dist.init() {
        Ok(g) => print("joined", g.rank())
        Err(e) => print("error:", e)
    }
}
"""


def test_ranks_disagree_when_joining():
    """Rank 0 checks every greeting and tells every rank what was wrong."""
    env = tcp(3)
    env[2]["NLS_DIST_CHUNK"] = "8192"
    res = start(build(INIT), 3, env=env)
    for o, err, code in res:
        assert code == 0, err
        assert (
            o.strip()
            == "error: rank 2 was started with NLS_DIST_CHUNK 8192, rank 0 with 4194304; every rank must use the same"
        )


def test_bad_address():
    e = {**ENV, "NLS_WORLD": "2", "NLS_RANK": "1", "NLS_DIST_ADDR": "localhost"}
    r = subprocess.run([build(INIT)], capture_output=True, text=True, env=e, timeout=60)
    assert r.stdout.strip() == "error: NLS_DIST_ADDR is localhost; it is rank 0's host:port, such as 10.0.0.1:29500"


def test_nobody_at_the_address():
    e = {**ENV, "NLS_WORLD": "2", "NLS_RANK": "1", "NLS_DIST_ADDR": addr(), "NLS_DIST_TIMEOUT": "0.5"}
    r = subprocess.run([build(INIT)], capture_output=True, text=True, env=e, timeout=60)
    assert r.stdout.strip().startswith("error: nothing answered at rank 0 at 127.0.0.1:")
    assert "for 0.5 s (NLS_DIST_TIMEOUT)" in r.stdout


@pytest.mark.parametrize(
    "transport, with_addr, msg",
    [
        (
            "shm",
            True,
            "NLS_DIST_TRANSPORT is shm, which works on one machine; with NLS_DIST_ADDR the ranks talk over TCP (leave "
            "NLS_DIST_TRANSPORT unset or make it tcp)",
        ),
        (
            "tcp",
            False,
            "NLS_DIST_TRANSPORT is tcp, which needs NLS_DIST_ADDR (rank 0's host:port, the same for every rank)",
        ),
    ],
)
def test_transport_needs_its_group(transport, with_addr, msg):
    src = """import std.dist

fn main() {
    let g = dist.init().unwrap()
    let _ = g.all_reduce_f32(Tensor.zeros([2]), dist.Op.Sum)
}
"""
    env = tcp(2, NLS_DIST_TRANSPORT=transport) if with_addr else {r: {"NLS_DIST_TRANSPORT": transport} for r in (0, 1)}
    res = stopped(start(build(src), 2, env=env))
    assert res[0] == (101, "panic: rank 0 of 2: " + msg)
