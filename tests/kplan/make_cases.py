"""Writes tests/cases/kplan/ops.nlt: plans that std.kplan runs on the CPU, checked against the outputs of the same
kernel programs built to C by `neuralese run` (the reference). Run it again after a change to the plan format:
    python tests/kplan/make_cases.py
It needs NumPy (for the .npy inputs of `neuralese run`); the cases it writes need nothing but nltest."""

import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "tests", "cases", "kplan", "ops.nlt")

OPS = """word norm(x) -> y {
    y = x / sqrt(sum(x * x, axis=-1, keep=true) + 0.001)
}

word abs1(x) -> y {
    y = sqrt(x * x) + 1.0
}

main(x: [2, 3, 4], w: [4, 5], v: [3, 4], idx: [3], n: [], c: [2, 1, 4]) -> (a, b, m, t, g, s, f, e, h, k, l, q, z, r, o, p) {
    a = norm(x) @ w
    b = x @ transpose(v)
    m = maxr(log(abs1(x)), axis=1)
    t = transpose(x, perm=[2, 0, 1])
    g = gather(v, idx, axis=0)
    s = scan(c * 0.5 + 0.25, x, axis=2)
    f = fp8_e4m3(x * 100.0)
    e = fp8_e5m2(x)
    h = bf16(tanh(x) + sin(x) * cos(x))
    k = reshape(relu(x) - min(x, 0.2) + max(x, c), shape=[4, 6])
    l = fill(n, x) + const(2, shape=[4])
    q = recip(x + 3.0) + neg(x) + exp(x)
    acc = x
    tot = 0
    loop n carry (acc, tot) {
        acc = acc * 0.9 + 0.1 * i
        tot = tot + sum(sum(sum(acc, axis=0), axis=0), axis=0)
    }
    z = acc
    r = tot
    o = shape(x, axis=2) + x
    p = where(x > 0.0, x, c)
}
"""

# What p.summary() says of the program, fused and not.
SUMMARY_FUSED = (
    "operations 59, launches 27, fused kernels 7 (35 operations), views 1, made at load 3, bf16 products 0, graphs 0"
)
SUMMARY_PLAIN = (
    "operations 59, launches 58, fused kernels 0 (0 operations), views 1, made at load 0, bf16 products 0, graphs 0"
)

# Outputs that only move, compare, round or add exactly representable numbers: equal to the C bit for bit.
EXACT = set("tgfeklop")

GATHER = """main(v: [3, 4], idx: [2]) -> (g) {
    g = gather(v, idx, axis=0)
}
"""

LOOP = """main(x: [4], n: []) -> (z) {
    acc = x
    loop n carry (acc) {
        acc = acc + 1.0
    }
    z = acc
}
"""


def value(k, seed):
    """Element k of an input, as the case program makes it."""
    return float((k * 7919 + seed * 31) % 101 - 50) / 25.0


def neuralese(*args, cwd):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(ROOT, "src"), *sys.path]))
    res = subprocess.run(
        [sys.executable, "-m", "neuralese", *map(str, args)], cwd=cwd, env=env, capture_output=True, text=True
    )
    if res.returncode != 0:
        raise SystemExit(res.stdout + res.stderr)
    return res.stdout


def plan(src, d):
    with open(os.path.join(d, "k.nls"), "w") as f:
        f.write(src)
    neuralese("plan", "k.nls", "-o", "plan.json", cwd=d)
    with open(os.path.join(d, "plan.json")) as f:
        return f.read().strip()


def nums(a):
    return "[" + ", ".join(repr(float(v)) for v in a.reshape(-1).tolist()) + "]"


def ops_case(d):
    text = plan(OPS, d)
    shapes = {"x": [2, 3, 4], "w": [4, 5], "v": [3, 4], "c": [2, 1, 4]}
    ins = []
    for seed, (name, shape) in enumerate(shapes.items()):
        n = int(np.prod(shape))
        a = np.array([value(k, seed) for k in range(n)], dtype=np.float64).astype(np.float32).reshape(shape)
        np.save(os.path.join(d, name + ".npy"), a)
        ins.append(f"{name}={name}.npy")
    np.save(os.path.join(d, "idx.npy"), np.array([2, -1, 0], dtype=np.float32))
    np.save(os.path.join(d, "n.npy"), np.array(3, dtype=np.float32))
    neuralese("run", "k.nls", *ins, "idx=idx.npy", "n=n.npy", "-o", "ref", cwd=d)
    checks = []
    for name in "abmtgsfehklqzrop":
        ref = np.load(os.path.join(d, "ref", name + ".npy"))
        how = "true" if name in EXACT else "false"
        checks.append(f'    ok = check(outs, "{name}", {list(ref.shape)}, {nums(ref)}, {how}) && ok')
    lines = [
        "=== test_every_op_matches_the_c",
        "--- file plan.json",
        text,
        "--- src run",
        "import std.dist",
        "import std.fs",
        "import std.kplan",
        "",
        PROGRAM_HEAD,
        "fn main() -> int {",
        "    let g = dist.init().unwrap()",
        '    var p = kplan.load(fs.read("$WORK/plan.json").unwrap(), "cpu", g).unwrap()',
        "    var ins: {str: Tensor<f32>} = {}",
        *[f'    ins["{k}"] = sample({s}, {i})' for i, (k, s) in enumerate(shapes.items())],
        '    ins["idx"] = Tensor.from([2.0, -1.0, 0.0])',
        '    ins["n"] = Tensor.from([3.0]).reshape([])',
        "    let outs = p.run(ins).unwrap()",
        "    var ok = true",
        *checks,
        "    # each operation in its own kernel, as before fusion: the same values to the bit",
        '    var u = kplan.load_with(fs.read("$WORK/plan.json").unwrap(), "cpu", g, kplan.Opts { fuse: false, graphs: false, bf16: false }).unwrap()',
        "    let plain = u.run(ins).unwrap()",
        "    for o in p.outputs {",
        "        if !outs[o.name].equal(plain[o.name]) {",
        '            print(o.name, "differs unfused:", outs[o.name], plain[o.name])',
        "            ok = false",
        "        }",
        "    }",
        '    if ok { print("all match") }',
        "    print(p.summary())",
        "    print(u.summary())",
        "    return 0",
        "}",
        "--- out",
        "all match",
        SUMMARY_FUSED,
        SUMMARY_PLAIN,
    ]
    return lines


PROGRAM_HEAD = """# Element k of an input: the same numbers as tests/kplan/make_cases.py gave the C build.
fn sample(shape: [int], seed: int) -> Tensor<f32> {
    var n = 1
    for s in shape { n = n * s }
    var xs: [float] = []
    for k in 0..n { xs.push(float((k * 7919 + seed * 31) % 101 - 50) / 25.0) }
    return Tensor.from(xs).reshape(shape)
}

# The C's values; exact ones must be equal bit for bit, the others (exp, log, sqrt, tanh, sin, cos, rounded or fused
# differently) within a few units of the last place.
fn check(outs: {str: Tensor<f32>}, name: str, shape: [int], want: [float], exact: bool) -> bool {
    let got = outs[name]
    let w = Tensor.from(want).reshape(shape)
    var same = got.allclose(w, 0.000002, 0.000001)
    if exact { same = got.equal(w) }
    if !same { print(name, "differs:", got, "C:", w) }
    return same
}
"""


def error_case(name, src, ins, want, d):
    text = plan(src, d)
    return [
        f"=== {name}",
        "--- file plan.json",
        text,
        "--- src run",
        "import std.dist",
        "import std.fs",
        "import std.kplan",
        "",
        "fn main() -> int {",
        "    let g = dist.init().unwrap()",
        '    var p = kplan.load(fs.read("$WORK/plan.json").unwrap(), "cpu", g).unwrap()',
        "    var ins: {str: Tensor<f32>} = {}",
        *[f'    ins["{k}"] = {v}' for k, v in ins.items()],
        "    match p.run(ins) {",
        '        Ok(_) => print("ran")',
        '        Err(e) => print("error: " + e)',
        "    }",
        "    return 0",
        "}",
        "--- out",
        want,
    ]


def main():
    lines = [
        "# Plans (neuralese plan) run by std.kplan on the CPU, with the GPU's rules. Written by",
        "# tests/kplan/make_cases.py from the C build of the same kernel programs; format: tests/runner/README.md.",
    ]
    with tempfile.TemporaryDirectory() as d:
        lines += ops_case(d)
    with tempfile.TemporaryDirectory() as d:
        lines += error_case(
            "test_gather_index_out_of_range",
            GATHER,
            {"v": "Tensor.zeros([3, 4])", "idx": "Tensor.from([0.0, 3.0])"},
            "error: gather index out of range",
            d,
        )
    with tempfile.TemporaryDirectory() as d:
        lines += error_case(
            "test_negative_loop_count",
            LOOP,
            {"x": "Tensor.zeros([4])", "n": "Tensor.from([-2.0]).reshape([])"},
            "error: negative loop count",
            d,
        )
    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
