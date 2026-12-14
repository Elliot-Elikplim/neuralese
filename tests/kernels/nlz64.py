"""NLZ version 0 programs run in float64 with NumPy, for gradient checks (test_grad.py). The
reference interpreter (github.com/Elliot-Elikplim/nlz) computes in float32, too coarse for finite differences."""

import threading

import numpy as np

UNARY = {
    "neg": np.negative,
    "exp": np.exp,
    "log": np.log,
    "tanh": np.tanh,
    "sin": np.sin,
    "cos": np.cos,
    "relu": lambda x: np.maximum(x, 0.0),
    "sqrt": np.sqrt,
    "recip": lambda x: 1.0 / x,
    "bf16": lambda x: bf16(x),
    "grad_bf16": lambda x: np.array(x, dtype=np.float64),
    "grad_fp8_e5m2": lambda x: np.array(x, dtype=np.float64),
}
BINARY = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": np.divide,
    "max": np.maximum,
    "min": np.minimum,
    "gt": lambda a, b: (a > b).astype(np.float64),
}


FP8 = {"fp8_e4m3": (3, -6, 448.0), "fp8_e5m2": (2, -14, 57344.0)}


def bf16(x):
    """float64 -> float32 -> bfloat16 (nearest even), as torch rounds; returned as float64."""
    u = np.atleast_1d(np.asarray(x, dtype=np.float32)).copy().view(np.uint32)
    keep = (u & 0x7F800000) == 0x7F800000
    r = ((u.astype(np.uint64) + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    r = np.where(keep, u, r)
    return r.view(np.float32).astype(np.float64).reshape(np.shape(x))


def round_fp(t, mbits, emin):
    """Round float32 t to a float with mbits mantissa bits, exponents from emin (subnormals below), nearest even."""
    e = np.frexp(t)[1]
    q = np.ldexp(np.float32(1.0), np.maximum(e - 1, emin) - mbits).astype(np.float32)
    return np.rint(t / q) * q


def fp8(x, op):
    """Tensorwise FP8 quantization in float32, then the scale multiplied back in."""
    mbits, emin, mx = FP8[op]
    x32 = np.asarray(x, dtype=np.float32)
    amax = np.float32(np.max(np.abs(x32))) if x32.size else np.float32(0.0)
    s = np.float32(max(amax, np.float32(1e-12))) / np.float32(mx)
    t = np.clip(x32 / s, np.float32(-mx), np.float32(mx)).astype(np.float32)
    return round_fp(t, mbits, emin).astype(np.float64) * np.float64(s)


class Group:
    """Ranks of one simulated run, one thread each, for the collectives (docs/reference/kernels.md). A program run
    without one is a group of one, where every collective is a copy, as in the native backend."""

    def __init__(self, n):
        self.n = n
        self.slots = [None] * n
        self.barrier = threading.Barrier(n)

    def swap(self, rank, x):
        self.slots[rank] = x
        self.barrier.wait()
        got = list(self.slots)
        self.barrier.wait()
        return got

    def all_to_all(self, rank, x, axis):
        return np.concatenate([np.split(y, self.n, axis=axis)[rank] for y in self.swap(rank, x)], axis=axis)

    def all_reduce_sum(self, rank, x):
        return sum(self.swap(rank, x))


_rank = threading.local()


def collective(op, x, attrs):
    group, rank = getattr(_rank, "group", None), getattr(_rank, "rank", 0)
    if group is None:
        return np.array(x)
    if op == "all_to_all":
        return group.all_to_all(rank, x, attrs.get("axis", 0))
    return group.all_reduce_sum(rank, x)


def split(ins):
    attrs = ins[-1] if isinstance(ins[-1], dict) else {}
    args = ins[2:-1] if attrs or isinstance(ins[-1], dict) else ins[2:]
    return ins[0], ins[1], args, attrs


def value(a, env):
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return np.float64(a)
    return env[a]


def run_body(body, env, words=None):
    for ins in body:
        dst, op, args, attrs = split(ins)
        if op == "loop":
            for i in range(int(value(args[0], env))):
                local = dict(env)
                local["i"] = np.float64(i)
                run_body(attrs.get("body", []), local, words)
                for c in attrs.get("carry", []):
                    env[c] = local[c]
            continue
        if op == "call":  # a word: its own names, its parameters bound to the arguments
            word = words[args[0]]
            local = {k: value(a, env) for k, a in zip(word["params"], args[1:], strict=True)}
            run_body(word["body"], local, words)
            outs = [local[r] for r in word["returns"]]
            for k, v in zip(dst if isinstance(dst, list) else [dst], outs, strict=True):
                env[k] = np.asarray(v, dtype=np.float64)
            continue
        env[dst] = np.asarray(base(op, args, attrs, env), dtype=np.float64)


def base(op, args, attrs, env):
    if op == "const":
        return np.full(attrs.get("shape", []), float(args[0]))
    v = [value(a, env) for a in args]
    if op == "fill":
        return np.full(np.shape(v[1]), float(v[0]))
    if op in UNARY:
        return UNARY[op](v[0])
    if op in BINARY:
        return BINARY[op](v[0], v[1])
    if op == "where":
        return np.where(v[0] != 0, v[1], v[2])
    if op in ("sum", "maxr"):
        f = np.sum if op == "sum" else np.max
        return f(v[0], axis=attrs.get("axis", -1), keepdims=attrs.get("keep", False))
    if op == "matmul":
        return np.matmul(v[0], v[1])
    if op == "transpose":
        a = v[0]
        return np.transpose(a, attrs.get("perm") or list(range(a.ndim - 2)) + [a.ndim - 1, a.ndim - 2])
    if op == "reshape":
        return np.reshape(v[0], attrs["shape"])
    if op == "scan":
        a, b = np.broadcast_arrays(v[0], v[1])
        axis = attrs.get("axis", 0)
        a, b = np.moveaxis(a, axis, 0), np.moveaxis(b, axis, 0)
        h = np.zeros(b.shape[1:])
        out = np.empty_like(b)
        for t in range(b.shape[0]):
            h = a[t] * h + b[t]
            out[t] = h
        return np.moveaxis(out, 0, axis)
    if op == "gather":
        return np.take(v[0], v[1].astype(np.int64), axis=attrs.get("axis", 0))
    if op in FP8:
        return fp8(v[0], op)
    if op in ("all_to_all", "all_reduce_sum", "sum_values"):
        return collective(op, v[0], attrs)
    if op == "shape":
        return np.float64(np.shape(v[0])[attrs.get("axis", 0)])
    raise AssertionError(f"unknown operation {op!r}")


def evaluate(prog, inputs):
    env = {k: np.asarray(v, dtype=np.float64) for k, v in inputs.items()}
    run_body(prog["body"], env, prog.get("words", {}))
    return {name: env[name] for name in prog["outputs"]}


def evaluate_ranks(prog, inputs):
    """Run prog once per rank, each on its own inputs, as one group; gives each rank's outputs."""
    group = Group(len(inputs))
    outs, errors = [None] * group.n, []

    def one(rank):
        _rank.group, _rank.rank = group, rank
        try:
            outs[rank] = evaluate(prog, inputs[rank])
        except BaseException as e:  # a rank that fails would leave the others waiting
            errors.append(e)
            group.barrier.abort()

    threads = [threading.Thread(target=one, args=(r,)) for r in range(group.n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return outs
