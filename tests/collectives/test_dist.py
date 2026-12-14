"""std.dist on the CPU: all_to_all and all_reduce across 2, 4 and 8 processes, checked against NumPy.

The reference behaviour is PyTorch's (torch.distributed):
`dist.all_to_all_single(out, x)` with equal splits along axis 0, and `dist.all_reduce(x, op)` with SUM and MAX. Each
rank prints its input and its results with to_list(); the test rebuilds every rank's input and works out what each
rank should get. Floats print in the shortest text that reads back to the same value, so f32 and f64 compare exactly.
"""

import json
import os
import subprocess
import tempfile
import uuid

import ml_dtypes
import numpy as np
import pytest

from neuralese.compiler import build
from support import clean_environ

NP = {
    "f32": np.float32,
    "f64": np.float64,
    "i32": np.int32,
    "i64": np.int64,
    "f16": np.float16,
    "bf16": ml_dtypes.bfloat16,
    "f8e4m3": ml_dtypes.float8_e4m3fn,
    "f8e5m2": ml_dtypes.float8_e5m2,
    "i8": np.int8,
    "u8": np.uint8,
}
A2A = list(NP)
REDUCE = ["f32", "f64", "i32", "i64", "f16", "bf16"]
ENV = {**clean_environ(), "ASAN_OPTIONS": "detect_leaks=1:abort_on_error=0", "UBSAN_OPTIONS": "halt_on_error=1"}


def start(exe, n, args=(), env=None, timeout=120):
    """Run `exe` as ranks 0 to n-1 of one run, as `neuralese launch` does; returns [(stdout, stderr, code)].
    env: {rank: {name: value}} for variables of single ranks. Output goes to files, not pipes: a rank blocked on a
    full pipe would hold up the others in a collective."""
    run_id = "t" + uuid.uuid4().hex[:12]
    with tempfile.TemporaryDirectory() as d:
        ps, files = [], []
        for r in range(n):
            e = {**ENV, "NLS_RANK": str(r), "NLS_WORLD": str(n), "NLS_LOCAL_RANK": str(r), "NLS_DIST_ID": run_id}
            e.update((env or {}).get(r, {}))
            out, err = open(os.path.join(d, f"{r}.out"), "w+"), open(os.path.join(d, f"{r}.err"), "w+")
            files.append((out, err))
            ps.append(subprocess.Popen([exe, *args], stdout=out, stderr=err, env=e))
        try:
            for p in ps:
                p.wait(timeout=timeout)
        finally:
            for p in ps:
                if p.poll() is None:
                    p.kill()
                    p.wait()
        res = []
        for p, (out, err) in zip(ps, files):
            out.seek(0)
            err.seek(0)
            res.append((out.read(), err.read(), p.returncode))
            out.close()
            err.close()
    leftovers = [f for f in os.listdir("/dev/shm") if f.startswith("nls-dist-" + run_id)]
    assert leftovers == [], f"shared memory left behind: {leftovers}"
    return res


def values(dt):
    """Neuralese code for a rank's input of element type dt and shape `shape`, from seed `seed`."""
    if dt in ("f32", "f64"):
        return f"Tensor.randn(shape, seed).{dt}() * 3.0"
    if dt in ("f16", "bf16", "f8e4m3", "f8e5m2"):
        return f"(Tensor.randn(shape, seed) * 3.0).{dt}()"
    if dt == "u8":
        return "(Tensor.rand(shape, seed) * 255.0).u8()"
    if dt == "i8":
        return "(Tensor.rand(shape, seed) * 250.0 - 125.0).i8()"
    return f"(Tensor.rand(shape, seed) * 2000000.0 - 1000000.0).{dt}()"


def program(dt, reduce):
    """Each round: an input of a new shape (rows divide by the number of ranks), its all_to_all and, when `reduce`,
    its all_reduce with Sum, Max and Min. A round that transposes its input checks a non-contiguous tensor."""
    body = f"""
        let t = {values(dt)}
        var x = t
        if round == 2 {{ x = t.transpose(0, 1).contiguous().transpose(0, 1) }}
        print("IN", round, x.shape(), x.to_list())
        print("A2A", round, g.all_to_all_{dt}(x).to_list())
"""
    if reduce:
        body += f"""
        print("SUM", round, g.all_reduce_{dt}(x, dist.Op.Sum).to_list())
        print("MAX", round, g.all_reduce_{dt}(x, dist.Op.Max).to_list())
        print("MIN", round, g.all_reduce_{dt}(x, dist.Op.Min).to_list())
"""
    return f"""import std.dist

fn main() {{
    let g = dist.init().unwrap()
    let n = g.size()
    let sizes = [[1, 3], [3, 5], [4, 6], [64, 33], [2, 2]]
    for round in 0..len(sizes) {{
        let shape = [n * sizes[round][0], sizes[round][1]]
        let seed = 1000 * round + 17 * g.rank() + 5
{body}    }}
    g.barrier()
}}
"""


def parse(out):
    """{(kind, round): values} from one rank's output."""
    res = {}
    for line in out.splitlines():
        kind, rnd, rest = line.split(" ", 2)
        if kind == "IN":
            shape, vals = rest.split("] ", 1)
            res[("SHAPE", int(rnd))] = json.loads(shape + "]")
            rest = vals
        res[(kind, int(rnd))] = json.loads(rest)
    return res


def reduce_ref(dt, ins, how):
    """What every rank should get: the ranks' values combined in rank order, in f32 for f16 and bf16, rounded once."""
    wide = {"f16": np.float32, "bf16": np.float32}.get(dt, NP[dt])
    acc = ins[0].astype(wide)
    for x in ins[1:]:
        x = x.astype(wide)
        if how == "SUM":
            acc = (acc + x).astype(wide)
        elif how == "MAX":
            acc = np.maximum(acc, x)
        else:
            acc = np.minimum(acc, x)
    return acc.astype(NP[dt])


def check(dt, n, results, reduce):
    for _, err, code in results:
        assert code == 0, err
    parsed = [parse(o) for o, _, _ in results]
    rounds = sorted({k[1] for k in parsed[0] if k[0] == "IN"})
    for rnd in rounds:
        shape = parsed[0][("SHAPE", rnd)]
        ins = [np.array(p[("IN", rnd)], dtype=np.float64).astype(NP[dt]).reshape(shape) for p in parsed]
        block = shape[0] // n
        for r, p in enumerate(parsed):
            got = np.array(p[("A2A", rnd)], dtype=np.float64).astype(NP[dt]).reshape(shape)
            want = np.concatenate([ins[j][r * block : (r + 1) * block] for j in range(n)])
            assert np.array_equal(got.view(np.uint8), want.view(np.uint8)), f"all_to_all {dt} rank {r} round {rnd}"
            if reduce:
                for how in ("SUM", "MAX", "MIN"):
                    got = np.array(p[(how, rnd)], dtype=np.float64).astype(NP[dt]).reshape(shape)
                    want = reduce_ref(dt, ins, how)
                    assert np.array_equal(got.view(np.uint8), want.view(np.uint8)), f"{how} {dt} rank {r} round {rnd}"


@pytest.mark.parametrize("n", [2, 4, 8])
@pytest.mark.parametrize("dt", A2A)
def test_collectives_match_numpy(dt, n):
    exe = build(program(dt, dt in REDUCE))
    check(dt, n, start(exe, n), dt in REDUCE)


@pytest.mark.parametrize("n", [2, 3, 8])
@pytest.mark.parametrize("dt", ["f32", "i64", "bf16", "u8"])
def test_collectives_in_pieces(dt, n):
    """NLS_DIST_CHUNK of 256 bytes splits the larger rounds into many pieces (and leaves the small ones whole); results
    are the same bits. Three ranks give shares of different sizes."""
    exe = build(program(dt, dt in REDUCE))
    check(dt, n, start(exe, n, env={r: {"NLS_DIST_CHUNK": "256"} for r in range(n)}), dt in REDUCE)


def test_chunk_differs():
    """The rank whose NLS_DIST_CHUNK differs from the first rank's stops; the other sees it at its first collective."""
    src = """import std.dist

fn main() {
    let g = dist.init().unwrap()
    g.barrier()
    print("past")
}
"""
    env = {0: {"NLS_DIST_CHUNK": "4096"}, 1: {"NLS_DIST_CHUNK": "8192"}}
    res = start(build(src), 2, env=env)
    assert all(code != 0 for _, _, code in res)
    errs = "\n".join(err for _, err, _ in res)
    assert "NLS_DIST_CHUNK 8192, another with 4096; every rank must use the same" in errs or (
        "NLS_DIST_CHUNK 4096, another with 8192; every rank must use the same" in errs
    ), errs


def test_one_rank_without_launcher():
    """A program started on its own is a run of one: collectives return copies."""
    exe = build(program("f32", True))
    r = subprocess.run([exe], capture_output=True, text=True, env=ENV, timeout=60)
    check("f32", 1, [(r.stdout, r.stderr, r.returncode)], True)


def test_files_written_with_dist(tmp_path):
    """A program that writes a file and uses std.dist runs both exit hooks: files are flushed and the run's shared
    memory is removed (opening the first file once replaced std.dist's hook)."""
    src = f"""import std.dist
import std.io

fn main() {{
    let g = dist.init().unwrap()
    let t: Tensor<f32> = Tensor.ones([4]) * float(g.rank() + 1)
    let s = g.all_reduce_f32(t, dist.Op.Sum)
    let f = io.create("{tmp_path}/r" + str(g.rank())).unwrap()
    let _ = f.write_str(str(s.sum())).unwrap()
}}
"""
    for out, err, code in start(build(src), 2):  # start fails when shared memory is left behind
        assert code == 0, out + err
    assert [(tmp_path / f"r{r}").read_text() for r in range(2)] == ["12.0", "12.0"]


@pytest.mark.parametrize("n", [2, 4])
def test_under_sanitizers(n):
    exe = build(program("bf16", True), sanitize=True)
    check("bf16", n, start(exe, n), True)


STRESS = """import std.dist

fn main() {
    let g = dist.init().unwrap()
    var total = 0.0
    for i in 0..300 {
        let x: Tensor<f64> = Tensor.full([g.size() * (1 + i % 7), 3], float(g.rank() + i))
        let y = g.all_to_all_f64(x)
        total = total + y.sum()
        let s = g.all_reduce_f64(Tensor.full([1 + i % 5], 1.0), dist.Op.Sum)
        total = total + s.sum()
        if i % 50 == 0 { g.barrier() }
    }
    print(total)
}
"""


@pytest.mark.parametrize("n", [2, 8])
def test_many_calls_in_a_row(n):
    """Ranks that run ahead start the next collective while others finish this one."""
    res = start(build(STRESS), n)
    want = 0.0
    for i in range(300):
        rows = 1 + i % 7
        want += sum(3 * rows * (j + i) for j in range(n))
        want += n * (1 + i % 5)
    for o, err, code in res:
        assert code == 0, err
        assert float(o) == want


def stopped(results):
    return [(code, err.strip().splitlines()[-1] if err.strip() else "") for _, err, code in results]


def test_shapes_differ():
    src = """import std.dist

fn main() {
    let g = dist.init().unwrap()
    let x: Tensor<f32> = Tensor.zeros([4, 2 + g.rank()])
    let _ = g.all_to_all_f32(x)
}
"""
    res = stopped(start(build(src), 2))
    assert all(code == 101 for code, _ in res)
    assert "this rank called all_to_all of a Tensor<f32>[4, 2] on the CPU, rank 1 called all_to_all of a " in res[0][1]


def test_calls_differ():
    src = """import std.dist

fn main() {
    let g = dist.init().unwrap()
    let x: Tensor<f32> = Tensor.zeros([4])
    if g.rank() == 0 { let _ = g.all_to_all_f32(x) } else { let _ = g.all_reduce_f32(x, dist.Op.Max) }
}
"""
    res = stopped(start(build(src), 2))
    assert res[1] == (
        101,
        "panic: rank 1 of 2: this rank called all_reduce (max) of a Tensor<f32>[4] on the CPU, rank 0 called "
        "all_to_all of a Tensor<f32>[4] on the CPU; every rank must pass the same shape and element type",
    )


def test_rows_do_not_divide():
    src = """import std.dist

fn main() {
    let g = dist.init().unwrap()
    let _ = g.all_to_all_i64(Tensor.zeros([5, 2]))
}
"""
    res = stopped(start(build(src), 4))
    assert res[2] == (
        101,
        "panic: rank 2 of 4: all_to_all splits axis 0 into 4 equal blocks, one per rank, but it has 5 rows",
    )


def test_rank_ends_while_others_wait():
    src = """import std.dist

fn main() {
    let g = dist.init().unwrap()
    if g.rank() == 1 { return }
    let _ = g.all_reduce_f64(Tensor.zeros([3]), dist.Op.Sum)
}
"""
    res = stopped(start(build(src), 3))
    assert res[1] == (0, "")
    for r in (0, 2):
        assert res[r] == (
            101,
            f"panic: rank {r} of 3: rank 1 ended while this rank waited for it in all_reduce (sum) "
            "of a Tensor<f64>[3] on the CPU",
        )


def test_timeout():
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
    res = stopped(start(build(src), 2, env={1: {"NLS_DIST_TIMEOUT": "0.5"}}))
    assert res[1] == (
        101,
        "panic: rank 1 of 2: waited 0.5 s for the other ranks in barrier (NLS_DIST_TIMEOUT); a rank may be stuck or may "
        "have skipped this call",
    )


def test_integer_sum_overflow():
    src = """import std.dist

fn main() {
    let g = dist.init().unwrap()
    let _ = g.all_reduce_i32(Tensor.full([2], 2000000000).i32(), dist.Op.Sum)
}
"""
    res = stopped(start(build(src), 2))
    assert res[0] == (101, "panic: rank 0 of 2: integer overflow in all_reduce (sum) of a Tensor<i32>")


def test_nan_wins_max_and_min():
    src = """import std.dist

fn main() {
    let g = dist.init().unwrap()
    var v = 1.0
    if g.rank() == 1 { v = 0.0 / 0.0 }
    let x: Tensor<f32> = Tensor.from([v, 2.0])
    print(g.all_reduce_f32(x, dist.Op.Max).to_list(), g.all_reduce_f32(x, dist.Op.Min).to_list())
}
"""
    for o, err, code in start(build(src), 2):
        assert code == 0, err
        assert o.strip() == "[nan, 2.0] [nan, 2.0]"


@pytest.mark.parametrize(
    "env, msg",
    [
        ({"NLS_WORLD": "2", "NLS_RANK": "2", "NLS_DIST_ID": "x"}, "NLS_RANK is 2, but NLS_WORLD is 2"),
        (
            {"NLS_WORLD": "2", "NLS_RANK": "0"},
            "NLS_WORLD is 2 but NLS_DIST_ID is not set; start the ranks with `neuralese launch`",
        ),
        ({"NLS_WORLD": "two"}, "NLS_WORLD is two, not a whole number"),
        ({"NLS_DIST_CHUNK": "100"}, "NLS_DIST_CHUNK is 100; it is a number of bytes, at least 256"),
        (
            {"NLS_WORLD": "2", "NLS_RANK": "0", "NLS_DIST_ID": "a/b"},
            "NLS_DIST_ID may hold up to 64 letters, digits, - and _",
        ),
    ],
)
def test_bad_variables(env, msg):
    src = """import std.dist

fn main() {
    match dist.init() {
        Ok(g) => print(g.rank())
        Err(e) => print("error:", e)
    }
}
"""
    r = subprocess.run([build(src)], capture_output=True, text=True, env={**ENV, **env}, timeout=60)
    assert r.stdout.strip() == "error: " + msg


def test_gpu_names():
    src = """import std.dist

fn main() {
    let g = dist.init().unwrap()
    print(g.rank(), g.size(), g.local_rank(), g.gpu(), g.gpu_library())
}
"""
    res = start(build(src), 2)
    assert [o.strip() for o, _, _ in res] == ["0 2 0 cuda:0", "1 2 1 cuda:1"]
