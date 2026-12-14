"""grad() in the tensor kernel language (compiler/kgrad.nls). Each program is expanded to NLZ by `nlsc nlz`, run in
float64 by nlz64.py, and its gradients are compared with central finite differences of the same
program's loss. A few programs also run through the C backend (float32) and are compared with the evaluator."""

import os
import sys

import pytest

np = pytest.importorskip("numpy")
from kernel_native import build  # noqa: E402
from neuralese.kernels import NeuraleseError, NeuraleseSyntaxError, compile_source  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nlz64 import evaluate, evaluate_ranks  # noqa: E402

# -- finite differences ---------------------------------------------------------------------------------------------


def numeric_grad(prog, inputs, name, eps=1e-6):
    x = np.array(inputs[name], dtype=np.float64)
    g = np.zeros_like(x)
    for k in np.ndindex(x.shape):
        old = x[k]
        x[k] = old + eps
        up = float(evaluate(prog, {**inputs, name: x})["loss"])
        x[k] = old - eps
        down = float(evaluate(prog, {**inputs, name: x})["loss"])
        x[k] = old
        g[k] = (up - down) / (2 * eps)
    return g


def check(src, inputs, wrt, rtol=1e-6, atol=1e-7):
    prog = compile_source(src)
    assert not any(ins[1] == "grad" for ins in prog["body"]), "grad left in the expanded program"
    out = evaluate(prog, inputs)
    for name in wrt:
        got = out["g" + name]
        assert got.shape == np.shape(inputs[name])
        np.testing.assert_allclose(got, numeric_grad(prog, inputs, name), rtol=rtol, atol=atol, err_msg=name)
    return prog, out


rng = np.random.default_rng(7)


def r(*shape):
    return rng.normal(size=shape)


def program(params, expr, wrt, rshape):
    """A loss sum(expr * R) over a random weight R, so that every element of the result has its own gradient."""
    names = ", ".join("g" + w for w in wrt)
    return (
        f"main({params}, R: {rshape}) -> (loss, {names}) {{\n"
        f"    y = {expr}\n"
        f"    loss = sum(reshape(y * R, shape=[-1]), axis=0)\n"
        f"    {names} = grad(loss, {', '.join(wrt)})\n"
        "}\n"
    )


def positive(*shape):
    return np.abs(r(*shape)) + 0.5


# name: (parameters, expression, inputs, result shape)
OPS = {
    "add_broadcast": ("x: [3, 4], b: [4]", "x + b", lambda: dict(x=r(3, 4), b=r(4)), [3, 4]),
    "sub_both_broadcast": ("x: [3, 1], b: [4]", "x - b", lambda: dict(x=r(3, 1), b=r(4)), [3, 4]),
    "mul": ("x: [2, 3, 4], b: [3, 1]", "x * b", lambda: dict(x=r(2, 3, 4), b=r(3, 1)), [2, 3, 4]),
    "div": ("x: [3, 4], b: [4]", "x / b", lambda: dict(x=r(3, 4), b=positive(4)), [3, 4]),
    "max": ("x: [3, 4], b: [3, 4]", "max(x, b)", lambda: dict(x=r(3, 4), b=r(3, 4)), [3, 4]),
    "min_number": ("x: [3, 4], b: [4]", "min(x, b) + min(x, 0.2)", lambda: dict(x=r(3, 4), b=r(4)), [3, 4]),
    "where": ("x: [3, 4], b: [4]", "where(x > 0, x * b, b)", lambda: dict(x=r(3, 4), b=r(4)), [3, 4]),
    "neg": ("x: [5]", "-x", lambda: dict(x=r(5)), [5]),
    "exp": ("x: [5]", "exp(x)", lambda: dict(x=r(5)), [5]),
    "log": ("x: [5]", "log(x)", lambda: dict(x=positive(5)), [5]),
    "tanh": ("x: [5]", "tanh(x)", lambda: dict(x=r(5)), [5]),
    "sin": ("x: [5]", "sin(3 * x)", lambda: dict(x=r(5)), [5]),
    "cos": ("x: [5]", "cos(3 * x)", lambda: dict(x=r(5)), [5]),
    "relu": ("x: [6]", "relu(x)", lambda: dict(x=r(6)), [6]),
    "sqrt": ("x: [5]", "sqrt(x)", lambda: dict(x=positive(5)), [5]),
    "recip": ("x: [5]", "recip(x)", lambda: dict(x=positive(5)), [5]),
    "fill": ("x: [2, 3], s: []", "fill(1, x) * s * s + x", lambda: dict(x=r(2, 3), s=np.float64(0.7)), [2, 3]),
    "sum_keep": ("x: [3, 4]", "sum(x * x, axis=1, keep=true) * x", lambda: dict(x=r(3, 4)), [3, 4]),
    "sum_drop": ("x: [2, 3, 4]", "sum(x * x, axis=1)", lambda: dict(x=r(2, 3, 4)), [2, 4]),
    "maxr": ("x: [3, 5]", "maxr(x, axis=-1)", lambda: dict(x=r(3, 5)), [3]),
    "maxr_keep": ("x: [3, 5]", "x - maxr(x, axis=0, keep=true)", lambda: dict(x=r(3, 5)), [3, 5]),
    "matmul": ("x: [3, 4], b: [4, 2]", "x @ b", lambda: dict(x=r(3, 4), b=r(4, 2)), [3, 2]),
    "matmul_batched": ("x: [2, 3, 4], b: [4, 2]", "x @ b", lambda: dict(x=r(2, 3, 4), b=r(4, 2)), [2, 3, 2]),
    "matmul_batch_broadcast": (
        "x: [3, 4], b: [2, 4, 5]",
        "x @ b",
        lambda: dict(x=r(3, 4), b=r(2, 4, 5)),
        [2, 3, 5],
    ),
    "transpose": ("x: [2, 3, 4]", "transpose(x, perm=[2, 0, 1])", lambda: dict(x=r(2, 3, 4)), [4, 2, 3]),
    "transpose_default": ("x: [2, 3, 4]", "transpose(x)", lambda: dict(x=r(2, 3, 4)), [2, 4, 3]),
    "reshape": ("x: [2, 6]", "reshape(x, shape=[3, 4]) * 2", lambda: dict(x=r(2, 6)), [3, 4]),
    # the Monarch mix's exchange between N = 3 shares of w = 6: piece h of share g goes to share h. On one process it
    # is a reshape and transpose; across GPUs it is the all-to-all
    "exchange": (
        "x: [2, 3, 6]",
        "reshape(transpose(reshape(x, shape=[2, 3, 3, 2]), perm=[0, 2, 1, 3]), shape=[2, 3, 6])",
        lambda: dict(x=r(2, 3, 6)),
        [2, 3, 6],
    ),
    "scan_axis0": ("a: [5, 3], b: [5, 3]", "scan(a, b, axis=0)", lambda: dict(a=r(5, 3), b=r(5, 3)), [5, 3]),
    "scan_middle_axis": (
        "a: [2, 6, 3], b: [2, 6, 3]",
        "scan(a, b, axis=1)",
        lambda: dict(a=r(2, 6, 3) * 0.5, b=r(2, 6, 3)),
        [2, 6, 3],
    ),
    "scan_last_axis_broadcast": (
        "a: [3, 1], b: [3, 7]",
        "scan(a, b, axis=-1)",
        lambda: dict(a=r(3, 1) * 0.5, b=r(3, 7)),
        [3, 7],
    ),
    "scan_number": ("b: [6, 2]", "scan(0.8, b, axis=0)", lambda: dict(b=r(6, 2)), [6, 2]),
}

WRT = {
    "neg": ["x"],
    "exp": ["x"],
    "log": ["x"],
    "tanh": ["x"],
    "sin": ["x"],
    "cos": ["x"],
    "relu": ["x"],
    "sqrt": ["x"],
    "recip": ["x"],
    "fill": ["x", "s"],
    "sum_keep": ["x"],
    "sum_drop": ["x"],
    "maxr": ["x"],
    "maxr_keep": ["x"],
    "transpose": ["x"],
    "transpose_default": ["x"],
    "reshape": ["x"],
    "exchange": ["x"],
    "scan_axis0": ["a", "b"],
    "scan_middle_axis": ["a", "b"],
    "scan_last_axis_broadcast": ["a", "b"],
    "scan_number": ["b"],
}


@pytest.mark.parametrize("name", sorted(OPS))
def test_gradient_matches_finite_differences(name):
    params, expr, make, rshape = OPS[name]
    wrt = WRT.get(name, ["x", "b"])
    inputs = make()
    inputs["R"] = r(*rshape)
    check(program(params, expr, wrt, rshape), inputs, wrt)


def test_gather_adds_rows_back_where_they_came_from():
    src = """
main(E: [5, 3], idx: [4], R: [4, 3]) -> (loss, gE) {
    loss = sum(sum(gather(E, idx, axis=0) * R, axis=1), axis=0)
    gE = grad(loss, E)
}
"""
    idx = np.array([1, 3, 1, 0.0])  # row 1 twice, row 2 and 4 never
    check(src, dict(E=r(5, 3), idx=idx, R=r(4, 3)), ["E"])


def test_gather_along_a_middle_axis_with_2d_indices():
    src = """
main(x: [2, 5, 3], idx: [2, 2], R: [2, 2, 2, 3]) -> (loss, gx) {
    y = gather(x, idx, axis=1)
    loss = sum(reshape(y * R, shape=[-1]), axis=0)
    gx = grad(loss, x)
}
"""
    check(src, dict(x=r(2, 5, 3), idx=np.array([[4, 0], [0, 2.0]]), R=r(2, 2, 2, 3)), ["x"])


def test_ties_split_the_gradient_evenly():
    src = """
main(x: [4], b: [4]) -> (loss, gx, gb) {
    loss = sum(max(x, b), axis=0) + maxr(x, axis=0)
    gx, gb = grad(loss, x, b)
}
"""
    out = evaluate(compile_source(src), dict(x=np.array([1.0, 2, 2, 0]), b=np.array([1.0, 0, 3, 0])))
    # max(x, b): ties at 0 and 3 give half each; maxr: two maxima of 2 share 1
    np.testing.assert_allclose(out["gx"], [0.5, 1.5, 0.5, 0.5])
    np.testing.assert_allclose(out["gb"], [0.5, 0, 1, 0.5])


def test_softmax_cross_entropy_and_words():
    src = """
word softmax(x) -> y {
    e = exp(x - maxr(x, axis=-1, keep=true))
    y = e / sum(e, axis=-1, keep=true)
}
main(X: [5, 4], Y: [5, 3], W: [4, 3], b: [3]) -> (loss, gW, gb) {
    p = softmax(X @ W + b)
    loss = -sum(sum(Y * log(p), axis=-1), axis=0) / 5
    gW, gb = grad(loss, W, b)
}
"""
    Y = np.eye(3)[rng.integers(0, 3, size=5)]
    X, W, b = r(5, 4), r(4, 3), r(3)
    _, out = check(src, dict(X=X, Y=Y, W=W, b=b), ["W", "b"])
    z = X @ W + b
    p = np.exp(z - z.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    np.testing.assert_allclose(out["gW"], X.T @ (p - Y) / 5, rtol=1e-10)
    np.testing.assert_allclose(out["gb"], (p - Y).sum(0) / 5, rtol=1e-10)


def test_a_value_the_loss_does_not_use_gets_zeros():
    src = "main(x: [3], b: [2, 2]) -> (loss, gx, gb) { loss = sum(x * x, axis=0); gx, gb = grad(loss, x, b) }"
    out = evaluate(compile_source(src), dict(x=np.array([1.0, 2, 3]), b=r(2, 2)))
    np.testing.assert_allclose(out["gx"], [2, 4, 6])
    np.testing.assert_array_equal(out["gb"], np.zeros((2, 2)))


def test_values_used_twice_add_up_and_can_be_differentiated_again_later():
    src = """
main(x: [3], w: [3]) -> (loss, gx, loss2, gw) {
    h = tanh(x * w)
    loss = sum(h * h + h * x, axis=0)
    gx = grad(loss, x)
    loss2 = sum(gx * gx, axis=0)
    gw = grad(loss2, w)
}
"""
    inputs = dict(x=r(3), w=r(3))
    prog = compile_source(src)
    out = evaluate(prog, inputs)
    np.testing.assert_allclose(out["gx"], numeric_grad(prog, inputs, "x"), rtol=1e-6, atol=1e-8)
    eps, w = 1e-6, inputs["w"].copy()
    fd = np.zeros(3)
    for k in range(3):
        w[k] += eps
        up = float(evaluate(prog, {**inputs, "w": w})["loss2"])
        w[k] -= 2 * eps
        down = float(evaluate(prog, {**inputs, "w": w})["loss2"])
        w[k] += eps
        fd[k] = (up - down) / (2 * eps)
    np.testing.assert_allclose(out["gw"], fd, rtol=1e-5, atol=1e-7)


def test_grad_inside_a_loop_body_trains():
    src = """
main(X: [8, 3], y: [8, 1], W: [3, 1], steps: []) -> (W, loss) {
    loss = 0
    loop steps carry (W, loss) {
        e = X @ W - y
        loss = sum(sum(e * e, axis=1), axis=0) / 8
        gW = grad(loss, W)
        W = W - gW * 0.1
    }
}
"""
    X = r(8, 3)
    true = np.array([[1.0], [-2.0], [0.5]])
    out = evaluate(compile_source(src), dict(X=X, y=X @ true, W=np.zeros((3, 1)), steps=np.float64(300)))
    np.testing.assert_allclose(out["W"], true, atol=1e-6)


def test_the_backward_of_the_exchange_is_the_same_exchange():
    """All-to-all's backward is an all-to-all of the gradients (docs/decisions/0014-kernel-gradients.md)."""
    params, expr, _, rshape = OPS["exchange"]
    R = r(*rshape)
    out = evaluate(compile_source(program(params, expr, ["x"], rshape)), dict(x=r(2, 3, 6), R=R))
    np.testing.assert_array_equal(out["gx"], R.reshape(2, 3, 3, 2).transpose(0, 2, 1, 3).reshape(2, 3, 6))


# -- collectives across ranks (docs/reference/kernels.md, Collectives) --------------------------------------------
#
# Each rank's loss counts toward one total, so all_to_all and all_reduce_sum are checked against finite differences
# of the sum of every rank's loss. sum_values is for values every rank then uses the same way, so its loss is the same
# on every rank and counts once.

COLLECTIVES = """
main(x: [6, 12], R1: [6, 12], R2: [6, 12]) -> (loss, gx) {
    y1 = all_to_all(tanh(x), axis=AXIS)
    y2 = all_reduce_sum(x * x)
    loss = sum(reshape(y1 * R1 + y2 * R2, shape=[-1]), axis=0)
    gx = grad(loss, x)
}
"""


def rank_inputs(n, names, shape):
    g = np.random.default_rng(11)
    return [{k: g.normal(size=shape) for k in names} for _ in range(n)]


def numeric_rank_grad(prog, ins, rank, total, eps=1e-6):
    x = np.array(ins[rank]["x"])
    g = np.zeros_like(x)
    for k in np.ndindex(x.shape):
        vals = []
        for d in (eps, -eps):
            moved = [dict(i) for i in ins]
            moved[rank]["x"] = x.copy()
            moved[rank]["x"][k] += d
            vals.append(total(evaluate_ranks(prog, moved)))
        g[k] = (vals[0] - vals[1]) / (2 * eps)
    return g


@pytest.mark.parametrize("n, axis", [(1, 0), (2, 0), (2, 1), (3, 1), (3, -1)])
def test_all_to_all_and_all_reduce_gradients_match_finite_differences_across_ranks(n, axis):
    prog = compile_source(COLLECTIVES.replace("AXIS", str(axis)))
    ins = rank_inputs(n, ["x", "R1", "R2"], (6, 12))
    outs = evaluate_ranks(prog, ins)
    for rank in range(n):
        want = numeric_rank_grad(prog, ins, rank, lambda o: sum(float(x["loss"]) for x in o))
        np.testing.assert_allclose(outs[rank]["gx"], want, rtol=1e-6, atol=1e-7, err_msg=f"rank {rank}")


def test_sum_values_passes_its_gradient_through_for_a_loss_every_rank_shares():
    src = """
main(x: [3, 4], C: [3, 4]) -> (loss, gx) {
    loss = sum(reshape(sum_values(exp(x)) * C, shape=[-1]), axis=0)
    gx = grad(loss, x)
}
"""
    prog = compile_source(src)
    ins = rank_inputs(3, ["x"], (3, 4))
    C = np.random.default_rng(5).normal(size=(3, 4))
    for i in ins:
        i["C"] = C
    outs = evaluate_ranks(prog, ins)
    assert len({float(o["loss"]) for o in outs}) == 1
    for rank in range(3):
        want = numeric_rank_grad(prog, ins, rank, lambda o: float(o[0]["loss"]))
        np.testing.assert_allclose(outs[rank]["gx"], want, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(outs[rank]["gx"], np.exp(ins[rank]["x"]) * C, rtol=1e-12)


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_the_backward_all_to_all_keeps_the_forward_axis(axis):
    prog = compile_source(COLLECTIVES.replace("AXIS", str(axis)))
    ops = [ins for ins in prog["body"] if ins[1] == "all_to_all"]
    assert len(ops) == 2
    assert [ins[-1] for ins in ops] == [{"axis": axis % 2}] * 2
    assert [ins[1] for ins in prog["body"]].count("all_reduce_sum") == 2


@pytest.mark.parametrize(
    "src, msg",
    [
        ("main(x: [3]) -> (y, g) { y = x * 2; g = grad(y, x) }", r"single number, got shape \(3,\)"),
        ("main(x: [3]) -> (y, g) { y = sum(x, axis=0); g = grad(y, 2) }", "names"),
        ("main(x: [3]) -> (y, g, h) { y = sum(x, axis=0); g, h = grad(y, x) }", "1 gradients, 2 names"),
        ("main(x: [3]) -> g { g = grad(x) }", "a loss and the values"),
        ("main(x) -> (y, g) { y = sum(x, axis=0); g = grad(y, x) }", "shape of every input"),
        (
            "main(x: [3], n: []) -> (y, g) {\n y = sum(x, axis=0)\n loop n carry (y) { y = y * 2 }\n g = grad(y, x)\n}",
            "loop",
        ),
        ("word grad(x) -> y { y = x }\nmain(x: [1]) -> y { y = grad(x) }", "grad"),
    ],
)
def test_errors(src, msg):
    with pytest.raises((NeuraleseError, NeuraleseSyntaxError), match=msg):
        compile_source(src)


# -- the C backend against the evaluator ----------------------------------------------------------------------------

C_PROGRAMS = ["softmax", "scan_middle_axis", "matmul_batch_broadcast", "maxr_keep", "where", "gather"]


@pytest.mark.parametrize("name", C_PROGRAMS)
def test_c_backend_runs_gradients_like_the_evaluator(name):
    if name == "softmax":
        src = OPS_SOFTMAX
        inputs = dict(X=r(5, 4), Y=np.eye(3)[rng.integers(0, 3, size=5)], W=r(4, 3), b=r(3))
    elif name == "gather":
        src = """
main(E: [5, 3], idx: [4], R: [4, 3]) -> (loss, gE) {
    loss = sum(sum(gather(E, idx, axis=0) * R, axis=1), axis=0)
    gE = grad(loss, E)
}
"""
        inputs = dict(E=r(5, 3), idx=np.array([1, 3, 1, 0.0]), R=r(4, 3))
    else:
        params, expr, make, rshape = OPS[name]
        wrt = WRT.get(name, ["x", "b"])
        inputs = make()
        inputs["R"] = r(*rshape)
        src = program(params, expr, wrt, rshape)
    prog = compile_source(src)
    want = evaluate(prog, inputs)
    got = build(prog)(**{k: np.asarray(v, dtype=np.float32) for k, v in inputs.items()})
    for k, v in want.items():
        np.testing.assert_allclose(got[k], v, rtol=2e-4, atol=2e-5, err_msg=k)


OPS_SOFTMAX = """
word softmax(x) -> y {
    e = exp(x - maxr(x, axis=-1, keep=true))
    y = e / sum(e, axis=-1, keep=true)
}
main(X: [5, 4], Y: [5, 3], W: [4, 3], b: [3]) -> (loss, gW, gb) {
    p = softmax(X @ W + b)
    loss = -sum(sum(Y * log(p), axis=-1), axis=0) / 5
    gW, gb = grad(loss, W, b)
}
"""
