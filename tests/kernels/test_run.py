"""`neuralese run kernel.nls x=data.npy`: the command runs a tensor kernel natively with std.kernels, with inputs
from .npy files or numbers, and prints the outputs or writes them as .npy files (-o DIR). Results are compared with
the test suite's Python runner (kernel_native.py). Both compilers take the same route, so the command needs no NumPy."""

import os
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")

from kernel_native import build  # noqa: E402
from neuralese.kernels import compile_source  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
HELLO = os.path.join(ROOT, "examples", "kernels", "hello.nls")
MLP = os.path.join(ROOT, "examples", "kernels", "mlp_train.nls")


def neuralese(*args, compiler="self", cwd=None):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "NEURALESE_COMPILER": compiler}
    r = subprocess.run(
        [sys.executable, "-m", "neuralese", *args], capture_output=True, text=True, env=env, cwd=cwd, timeout=600
    )
    return r.returncode, r.stdout, r.stderr


@pytest.mark.parametrize("compiler", ["self", "python"])
def test_prints_the_outputs(compiler):
    code, out, err = neuralese("run", HELLO, "x=3", compiler=compiler)
    assert code == 0, err
    assert out == "p [5]:\nTensor<f32>[5] [0.2, 0.2, 0.2, 0.2, 0.2]\n"


def test_writes_npy_outputs(tmp_path):
    with open(MLP, encoding="utf-8") as f:
        prog = compile_source(f.read())
    rng = np.random.default_rng(1)
    ins = {"X": rng.standard_normal((32, 4)), "Y": rng.standard_normal((32, 3))}
    ins.update(W1=rng.standard_normal((4, 16)) * 0.3, W2=rng.standard_normal((16, 3)) * 0.3)
    args = []
    for k, v in ins.items():
        np.save(tmp_path / f"{k}.npy", v.astype(np.float32))
        args.append(f"{k}={tmp_path / k}.npy")
    code, out, err = neuralese("run", MLP, *args, "lr=0.05", "steps=30", "-o", str(tmp_path / "out"))
    assert code == 0, err
    names = ["W1", "W2", "loss"]
    assert out.splitlines() == [str(tmp_path / "out" / f"{n}.npy") for n in names]
    want = build(prog)(**{k: v.astype(np.float32) for k, v in ins.items()}, lr=np.float32(0.05), steps=np.float32(30))
    for n in names:
        got = np.load(tmp_path / "out" / f"{n}.npy")
        assert got.dtype == np.float32
        np.testing.assert_allclose(got, want[n], rtol=1e-6, atol=1e-6, err_msg=n)


@pytest.mark.parametrize(
    "args, code, msg",
    [
        (["y=3"], 2, "hello.nls: no input named y (it takes x)"),
        (["x"], 2, "kernel inputs are name=file.npy or name=number, not 'x'"),
        (["x=abc"], 1, "hello.nls: input x: 'abc' is neither a .npy file nor a number"),
        (["x=nope.npy"], 1, "hello.nls: input x: nope.npy: "),
        ([], 1, "hello.nls: missing input x"),
    ],
)
def test_errors(tmp_path, args, code, msg):
    with open(HELLO, encoding="utf-8") as f:
        (tmp_path / "hello.nls").write_text(f.read())
    got, out, err = neuralese("run", "hello.nls", *args, cwd=tmp_path)
    assert got == code and out == ""
    assert err.startswith(msg), err


def test_a_shape_that_does_not_fit(tmp_path):
    np.save(tmp_path / "x.npy", np.zeros((2, 5), np.float32))
    code, out, err = neuralese("run", HELLO, f"x={tmp_path / 'x.npy'}")
    assert code == 1 and err.endswith("input x has shape [2, 5], the program takes [5]\n"), err
