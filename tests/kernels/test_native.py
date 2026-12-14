"""The native C backend against the NLZ reference interpreter, instruction by instruction and on whole programs."""

import os

import numpy as np
import pytest

nlz = pytest.importorskip("nlz", reason="needs the NLZ reference interpreter (set NLZ_PATH)")
if not hasattr(nlz, "run"):  # an empty nlz/ folder imports as an empty namespace package
    pytest.skip("needs the NLZ reference interpreter (set NLZ_PATH)", allow_module_level=True)
from kernel_native import NativeError, build  # noqa: E402
from neuralese.kernels import compile_source  # noqa: E402
from neuralese.kernels.codegen_c import CompileError, compile_c  # noqa: E402

EX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "examples", "kernels")
rng = np.random.default_rng(0)


def same(src, fuse=True, rtol=1e-5, atol=1e-5, **inputs):
    p = compile_source(src)
    ref, _ = nlz.run(p, **inputs)
    got = build(p, fuse=fuse)(**inputs)
    for k in ref:
        np.testing.assert_allclose(got[k], ref[k], rtol=rtol, atol=atol, err_msg=k)
    return got


A = rng.normal(size=(3, 4))
B = rng.normal(size=(4,))
P = rng.uniform(0.5, 2, size=(3, 4))


@pytest.mark.parametrize("fuse", [True, False])
@pytest.mark.parametrize(
    "expr",
    [
        "neg(a)",
        "exp(a)",
        "log(p)",
        "tanh(a)",
        "relu(a)",
        "sqrt(p)",
        "recip(p)",
        "a + b",
        "a - b",
        "a * b",
        "a / p",
        "max(a, b)",
        "min(a, b)",
        "a > b",
        "b < a",
        "where(a > 0, a, b)",
        "exp(a - b) / (1 + p) * 2",
        "fill(3, a)",
        "const(1.5, shape=[2, 2])",
    ],
)
def test_elementwise(expr, fuse):
    same(f"main(a: [3, 4], b: [4], p: [3, 4]) -> y {{ y = {expr} }}", fuse=fuse, a=A, b=B, p=P)


def test_broadcast_both_ways():
    same("main(c: [3, 1], r: [1, 4]) -> y { y = exp(c) * r - c }", c=rng.normal(size=(3, 1)), r=rng.normal(size=(1, 4)))


@pytest.mark.parametrize("op", ["sum", "maxr"])
@pytest.mark.parametrize("axis, keep", [(0, False), (1, True), (2, False), (-1, True)])
def test_reductions(op, axis, keep):
    same(
        f"main(x: [2, 3, 5]) -> y {{ y = {op}(x, axis={axis}, keep={'true' if keep else 'false'}) }}",
        x=rng.normal(size=(2, 3, 5)),
    )


def test_matmul_batched_and_broadcast():
    same("main(a: [2, 3, 4], b: [4, 5]) -> y { y = a @ b }", a=rng.normal(size=(2, 3, 4)), b=rng.normal(size=(4, 5)))
    same("main(a: [3, 4], b: [2, 4, 5]) -> y { y = a @ b }", a=rng.normal(size=(3, 4)), b=rng.normal(size=(2, 4, 5)))


def test_transpose_reshape():
    x = rng.normal(size=(2, 3, 4))
    same("main(x: [2, 3, 4]) -> y { y = transpose(x, perm=[2, 0, 1]) }", x=x)
    same("main(x: [2, 3, 4]) -> y { y = transpose(x) }", x=x)
    same("main(x: [2, 3, 4]) -> y { y = reshape(x, shape=[4, -1]) + 1 }", x=x)


@pytest.mark.parametrize("axis", [0, 1])
def test_scan_with_broadcast_decay(axis):
    same(
        f"main(a: [5, 1], b: [5, 3]) -> h {{ h = scan(a, b, axis={axis}) }}",
        a=rng.uniform(0, 1, size=(5, 1)),
        b=rng.normal(size=(5, 3)),
    )


def test_gather_and_its_errors():
    x = rng.normal(size=(5, 3))
    same("main(x: [5, 3], i: [4]) -> y { y = gather(x, i) }", x=x, i=np.array([4, 0, -1, 2]))
    same("main(x: [5, 3], i: [2]) -> y { y = gather(x, i, axis=1) }", x=x, i=np.array([2, 0]))
    prog = build(compile_source("main(x: [5, 3], i: [1]) -> y { y = gather(x, i) }"))
    with pytest.raises(NativeError, match="out of range"):
        prog(x=x, i=np.array([5]))


def test_outputs_keep_the_program_names():
    p = compile_source("word w(x) -> y { y = x * 2 }\nmain(x: [2]) -> p { p = w(x) }")
    assert list(build(p)(x=np.ones(2))) == ["p"]


def test_shape_is_a_compile_time_constant():
    out = same("main(x: [7, 2]) -> n { n = shape(x, axis=0) * shape(x, axis=1) }", x=np.zeros((7, 2)))
    assert float(out["n"]) == 14


def test_loop_counter_carry_and_swap():
    same(
        """
    word id(x) -> x { }
    main(a: [3], b: [3], n: []) -> (a, b, s) {
        s = 0
        loop n carry (a, b, s) {
            t = a
            a = id(b)
            b = t * 2
            s = s + i
        }
    }""",
        a=np.arange(3.0),
        b=np.ones(3),
        n=5,
    )


def test_negative_loop_count_is_an_error():
    prog = build(compile_source("main(n: []) -> s { s = 0; loop n carry (s) { s = s + 1 } }"))
    assert float(prog(n=3)["s"]) == 3
    with pytest.raises(NativeError, match="negative"):
        prog(n=-1)


def test_shape_errors_at_compile_time():
    with pytest.raises(CompileError, match="do not broadcast"):
        compile_c(compile_source("main(a: [3], b: [4]) -> y { y = a + b }"))
    with pytest.raises(CompileError, match="changes shape"):
        compile_c(compile_source("main(a: [3], n: []) -> a { loop n carry (a) { a = sum(a, axis=0) } }"))
    with pytest.raises(CompileError, match="needs a shape"):
        compile_c(compile_source("main(a) -> a { }"))


def test_fusion_removes_intermediate_buffers():
    c = compile_c(compile_source("main(x: [8], m: [8], s: [8]) -> y { y = exp(x - m) / s * 2 + 1 }"))
    assert c.stats["fused"] == 4 and c.stats["buffers"] == 1
    assert c.source.count("for (long") == 1  # one pass over memory


def test_examples():
    X = rng.normal(size=(32, 4))
    Y = np.eye(3)[rng.integers(0, 3, 32)]
    src = open(os.path.join(EX, "mlp_train.nls")).read()
    # 20 steps: over hundreds, two float32 engines that add in a different order can drift apart when a ReLU input
    # sits at zero (measured: either one can be the one closer to a float64 run), so long runs are not compared.
    same(src, X=X, Y=Y, W1=rng.normal(size=(4, 16)) * 0.5, W2=rng.normal(size=(16, 3)) * 0.5, lr=0.5, steps=20)
    w = lambda *s: rng.normal(size=s) * 0.2  # noqa: E731
    same(
        open(os.path.join(EX, "gated_rnn.nls")).read(),
        x=rng.normal(size=(64, 32)),
        Wz=w(32, 16),
        Wh=w(32, 16),
    )
    same(
        open(os.path.join(EX, "attention.nls")).read(),
        q=w(4, 16, 8),
        k=w(4, 16, 8),
        v=w(4, 16, 8),
        mask=np.tril(np.ones((16, 16))),
    )


def test_nlz_hand_written_program_compiles_too():
    """The backend takes any NLZ program, not only ones written in Neuralese."""
    path = os.path.join(os.path.dirname(nlz.__file__), "..", "programs", "mlp_train.nlz.json")
    p = nlz.load(path)
    shapes = {"X": [16, 4], "Y": [16, 3], "W1": [4, 8], "W2": [8, 3], "lr": [], "steps": []}
    ins = dict(
        X=rng.normal(size=(16, 4)),
        Y=np.eye(3)[rng.integers(0, 3, 16)],
        W1=rng.normal(size=(4, 8)),
        W2=rng.normal(size=(8, 3)),
        lr=0.3,
        steps=40,
    )
    ref, _ = nlz.run(p, **ins)
    got = build(p, shapes)(**ins)
    for k in ref:
        np.testing.assert_allclose(got[k], ref[k], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("m, k, n", [(129, 90, 97), (64, 900, 33), (300, 300, 300)])
def test_large_matmul_uses_the_packed_kernel(m, k, n):
    """Edges in every direction (partial tiles), K longer than one packed slice (384)."""
    src = f"main(a: [{m}, {k}], b: [{k}, {n}]) -> y {{ y = relu(a @ b) }}"
    assert "nls_sgemm(" in compile_c(compile_source(src)).source
    same(src, rtol=1e-4, atol=1e-4, a=rng.normal(size=(m, k)), b=rng.normal(size=(k, n)))


def test_large_batched_matmul():
    same(
        "main(a: [3, 100, 128], b: [128, 90]) -> y { y = a @ b }",
        rtol=1e-4,
        atol=1e-4,
        a=rng.normal(size=(3, 100, 128)),
        b=rng.normal(size=(128, 90)),
    )


def test_portable_kernel_without_avx512():
    from kernel_native import CFLAGS, NativeProgram

    p = compile_source("main(a: [77, 500], b: [500, 45]) -> y { y = a @ b }")
    a, b = rng.normal(size=(77, 500)), rng.normal(size=(500, 45))
    got = NativeProgram(compile_c(p), flags=CFLAGS + ["-mno-avx512f"])(a=a, b=b)["y"]
    np.testing.assert_allclose(got, (a.astype(np.float32) @ b.astype(np.float32)), rtol=1e-4, atol=1e-4)
