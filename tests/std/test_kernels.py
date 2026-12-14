"""std.kernels: a program runs a kernel program natively. The results are checked against the same C run from
Python (tests/kernel_native.py), and the collectives against what each rank should get."""

import ctypes
import json
import os
import subprocess
import sys

import pytest

from support import run

np = pytest.importorskip("numpy")

from kernel_native import NativeProgram  # noqa: E402
from neuralese.kernels import compile_source  # noqa: E402
from neuralese.kernels.codegen_c import compile_c  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
EXAMPLES = os.path.join(ROOT, "examples", "kernels")

# Runs the kernel program in argv[1] (C) on the .npy inputs in argv[2] and writes its outputs there, or prints the
# error.
HOST = """
import std.fs
import std.kernels
import std.npy
import std.os
import std.path

fn main() -> int {
    let a = os.args()
    match kernels.compile_c(fs.read(a[1]).unwrap()) {
        Err(e) => {
            print("error:", e)
            return 1
        }
        Ok(k) => {
            var ins: {str: Tensor<f32>} = {}
            for x in k.inputs {
                let f = path.join(a[2], x.name + ".npy")
                if fs.is_file(f) { ins[x.name] = npy.read_f32(f).unwrap() }
            }
            match k.run(ins) {
                Err(e) => {
                    print("error:", e)
                    return 1
                }
                Ok(outs) => {
                    for x in k.outputs {
                        let _ = npy.write_f32(path.join(a[2], "out_" + x.name + ".npy"), outs[x.name]).unwrap()
                    }
                }
            }
            k.close()
        }
    }
    return 0
}
"""


def compiled(src):
    return compile_c(compile_source(src))


def host(tmp_path, src, inputs, code=0):
    """Run HOST on kernel source src with inputs {name: array}; returns ({name: output}, stdout)."""
    c = tmp_path / "k.c"
    c.write_text(compiled(src).source)
    d = tmp_path / "io"
    d.mkdir(exist_ok=True)
    for k, v in inputs.items():
        np.save(d / f"{k}.npy", np.asarray(v, dtype=np.float32))
    out, err, rc = run(HOST, args=(str(c), str(d)))
    assert rc == code, out + err
    return {f.name[4:-4]: np.load(f) for f in d.iterdir() if f.name.startswith("out_")}, out


@pytest.mark.parametrize("name", ["attention.nls", "gated_rnn.nls", "mlp_train.nls"])
def test_same_results_as_from_python(tmp_path, name):
    with open(os.path.join(EXAMPLES, name), encoding="utf-8") as f:
        src = f.read()
    c = compiled(src)
    rng = np.random.default_rng(0)
    ins = {}
    for k, shape in c.inputs:
        ins[k] = rng.standard_normal(shape).astype(np.float32)
    if name == "attention.nls":
        ins["mask"] = np.tril(np.ones((16, 16), np.float32))
    if name == "mlp_train.nls":
        ins["lr"], ins["steps"] = np.float32(0.1), np.float32(20)
    want = NativeProgram(c)(**ins)
    got, _ = host(tmp_path, src, ins)
    assert sorted(got) == sorted(want)
    for k in want:
        assert got[k].shape == want[k].shape
        np.testing.assert_allclose(got[k], want[k], rtol=1e-6, atol=1e-6, err_msg=k)


def test_the_library_describes_itself(tmp_path):
    """nls_meta is the meta the compiler returns, and nls_main_v gives what nls_main gives."""
    with open(os.path.join(EXAMPLES, "hello.nls"), encoding="utf-8") as f:
        c = compiled(f.read())
    p = NativeProgram(c)
    p.lib.nls_meta.restype = ctypes.c_char_p
    m = json.loads(p.lib.nls_meta())
    assert [(n, tuple(s)) for n, s in m["inputs"]] == c.inputs
    assert [(n, tuple(s)) for n, s in m["outputs"]] == c.outputs
    assert m["stats"] == c.stats
    x = np.arange(5, dtype=np.float32)
    out = np.zeros(c.outputs[0][1], np.float32)
    ptr = ctypes.POINTER(ctypes.c_float)
    ins = (ptr * 1)(x.ctypes.data_as(ptr))
    outs = (ptr * 1)(out.ctypes.data_as(ptr))
    assert p.lib.nls_main_v(ins, outs) == 0
    np.testing.assert_array_equal(out, p(x=x)["p"])


ADD = """main(x: [2, 3], w: [3], b: []) -> (y, s) {
    y = x * w + b
    s = sum(y)
}
"""


def test_inputs_broadcast(tmp_path):
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    got, _ = host(tmp_path, ADD, {"x": np.float32(2), "w": [1, 2, 3], "b": 0.5})
    np.testing.assert_array_equal(got["y"], np.full((2, 3), 2, np.float32) * [1, 2, 3] + 0.5)
    got, _ = host(tmp_path, ADD, {"x": x, "w": [1, 0, -1], "b": 1})
    np.testing.assert_array_equal(got["y"], x * [1, 0, -1] + 1)


@pytest.mark.parametrize(
    "inputs, msg",
    [
        ({"x": np.zeros((2, 3)), "w": np.zeros(3)}, "error: missing input b"),
        (
            {"x": np.zeros((3, 3)), "w": np.zeros(3), "b": 0},
            "error: input x has shape [3, 3], the program takes [2, 3]",
        ),
        (
            {"x": np.zeros((1, 2, 3)), "w": np.zeros(3), "b": 0},
            "error: input x has shape [1, 2, 3], the program takes [2, 3]",
        ),
    ],
)
def test_input_errors(tmp_path, inputs, msg):
    _, out = host(tmp_path, ADD, inputs, code=1)
    assert out == msg + "\n"


def test_the_program_stopping_is_an_error(tmp_path):
    src = "main(x: [4], i: [2]) -> y {\n    y = gather(x, i)\n}\n"
    got, _ = host(tmp_path, src, {"x": [1, 2, 3, 4], "i": [3, 0]})
    np.testing.assert_array_equal(got["y"], [4, 1])
    _, out = host(tmp_path, src, {"x": [1, 2, 3, 4], "i": [1, 9]}, code=1)
    assert out == "error: gather index out of range\n"


def test_not_a_kernel_library(tmp_path):
    (tmp_path / "plain.c").write_text("int f(void) { return 1; }\n")
    so = tmp_path / "plain.so"
    subprocess.run(["cc", "-shared", "-fPIC", str(tmp_path / "plain.c"), "-o", str(so)], check=True)
    (tmp_path / "text.so").write_text("not a library")
    src = """import std.kernels
fn main() {
    for f in [ARGS] {
        match kernels.load(f) {
            Ok(_) => print("opened")
            Err(e) => print(e)
        }
    }
}
""".replace("ARGS", ", ".join(f'"{tmp_path / n}"' for n in ("plain.so", "text.so", "none.so")))
    out, err, rc = run(src)
    assert rc == 0, err
    lines = out.splitlines()
    assert lines[0] == f"{so} is not a kernel program library (no nls_main_v or nls_meta)"
    assert str(tmp_path / "text.so") in lines[1] and str(tmp_path / "none.so") in lines[2]


def test_a_c_compiler_error_is_returned(tmp_path):
    (tmp_path / "bad.c").write_text("int nls_main_v(float *const *in, float *const *out) { return }\n")
    out, err, rc = run(HOST, args=(str(tmp_path / "bad.c"), str(tmp_path)))
    assert rc == 1 and out.startswith("error: C compiler failed:\n"), out + err


COLL = """main(x: [4, 2]) -> (a, r) {
    a = all_to_all(x)
    r = all_reduce_sum(x * 2)
}
"""

RANKS = """
import std.dist
import std.fs
import std.io
import std.kernels
import std.os
import std.strings

fn main() {
    let g = dist.init().unwrap()
    let k = kernels.compile_c(fs.read(os.args()[1]).unwrap()).unwrap()
    let x: Tensor<f32> = Tensor.arange(8).f32().reshape([4, 2]) + float(g.rank()) * 100.0
    let o = k.run({"x": x}).unwrap()
    var parts: [str] = []
    for v in o["a"].to_list() { parts.push(str(v)) }
    parts.push("|")
    for v in o["r"].to_list() { parts.push(str(v)) }
    print(g.rank(), strings.join(parts, " "))
    let _ = io.stdout().flush()
}
"""


@pytest.mark.parametrize("n", [1, 2, 4])
def test_collectives_run_in_the_group(tmp_path, n):
    (tmp_path / "k.c").write_text(compiled(COLL).source)
    (tmp_path / "ranks.nls").write_text(RANKS)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    p = subprocess.run(
        [sys.executable, "-m", "neuralese", "launch", "-n", str(n), str(tmp_path / "ranks.nls"), str(tmp_path / "k.c")],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    xs = [np.arange(8, dtype=np.float32).reshape(4, 2) + r * 100 for r in range(n)]
    want_r = sum(2 * x for x in xs)
    rows = 4 // n
    lines = sorted(p.stdout.splitlines())
    assert len(lines) == n
    for r, line in enumerate(lines):
        rank, rest = line.split(" ", 1)
        a, rr = rest.split(" | ")
        want_a = np.concatenate([xs[j][r * rows : (r + 1) * rows] for j in range(n)])
        assert int(rank) == r
        np.testing.assert_array_equal(np.array(a.split(), np.float32), want_a.reshape(-1))
        np.testing.assert_array_equal(np.array(rr.split(), np.float32), want_r.reshape(-1))


def test_both_compilers_give_the_same_c(tmp_path):
    """The runs above build with the self-hosted compiler; this builds with the Python one too, which the test suite
    compares with it (tests/selfhost/samec.py)."""
    from neuralese.compiler import build

    assert os.path.exists(build(HOST)) and os.path.exists(build(RANKS))
