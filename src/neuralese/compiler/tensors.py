"""Tensor<D>: type rules for the checker and C for the code generator (docs/decisions/0008-tensors.md).

A tensor type is ("tensor", D) with D one of f32, f64, i32, i64, or a low precision type: f16, bf16, f8e4m3,
f8e5m2, f4e2m1 (floats) and i8, u8, i4 (integers), kept in their own width and computed in f32 or i64. The element
type is fixed when the program is compiled; the shape is a run-time value. Everything here is called from a few
small hooks in typecheck.py and codegen.py, and the C side is runtime/nls_tensor.h, pasted into the program only when it uses tensors.

Rules worth knowing:
  - a number next to a tensor takes the tensor's element type: an int is fine anywhere, a float with an integer
    tensor is a compile error (convert the tensor with .f32() or .f64() first);
  - two tensors in one operation need the same element type (no silent promotion);
  - x += y on a tensor variable makes a new tensor, like x = x + y; the in-place forms are x.add_(y) and friends;
  - a tensor made without a type to follow (Tensor.zeros([2, 3]) on its own) is f32 for float constructors and
    i64 when every value given is an int, like PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass

FLOATS = ("f32", "f64", "f16", "bf16", "f8e4m3", "f8e5m2", "f4e2m1")
INTS = ("i32", "i64", "i8", "u8", "i4")
DTYPES = FLOATS + INTS
CODE = {d: "NLS_" + d.upper() for d in DTYPES}
OPS = {"+": "NLS_OP_ADD", "-": "NLS_OP_SUB", "*": "NLS_OP_MUL", "/": "NLS_OP_DIV"}
SHAPE = ("list", "int")


def used(ck, node):
    """The program uses tensors: the C output needs runtime/nls_tensor.h, and the JavaScript target names this line."""
    ck.uses_tensors = True
    if not ck.tensor_line:
        ck.tensor_line = getattr(node, "line", 0)


def is_tensor(t) -> bool:
    return isinstance(t, tuple) and len(t) == 2 and t[0] == "tensor"


def elem(t) -> str:
    """The language type of one element: float for the float types, int for the integer types."""
    return "float" if t[1] in FLOATS else "int"


def sfx(t) -> str:
    return "_f" if t[1] in FLOATS else "_i"


@dataclass
class Op:
    """One form of a tensor method. params: int, float, bool, shape ([int]), T (a tensor of the same type),
    S (one element: float or int by the tensor's type), TS (a tensor of the same type or a number), ints* (any
    number of ints), ints*S (any number of ints, then one element). ret: T, S, int, bool, str, shape, list
    (a list of elements), void, or T:d for a tensor of element type d. c: the C function; {s} becomes _f or _i.
    lead and extra are C arguments put before the tensor and after the arguments."""

    params: tuple
    ret: str
    c: str
    float_only: bool = False
    lead: tuple = ()
    extra: tuple = ()


def _forms(*ops):
    return list(ops)


METHODS: dict[str, list[Op]] = {
    # facts
    "shape": _forms(Op((), "shape", "nls_t_shape")),
    "strides": _forms(Op((), "shape", "nls_t_strides")),
    "ndim": _forms(Op((), "int", "nls_t_ndim")),
    "numel": _forms(Op((), "int", "nls_t_numel")),
    "dtype": _forms(Op((), "str", "nls_t_dtype")),
    "device": _forms(Op((), "str", "nls_t_device")),
    "is_contiguous": _forms(Op((), "bool", "nls_t_is_contiguous")),
    # elements
    "at": _forms(Op(("ints*",), "S", "nls_t_at{s}")),
    "set": _forms(Op(("ints*S",), "void", "nls_t_set{s}")),
    "item": _forms(Op((), "S", "nls_t_item{s}")),
    "to_list": _forms(Op((), "list", "nls_t_to_list")),
    "to_bytes": _forms(Op((), "bytes", "nls_t_to_bytes")),
    # views: no copy
    "reshape": _forms(Op(("shape",), "T", "nls_t_reshape")),
    "view": _forms(Op(("shape",), "T", "nls_t_view")),
    "transpose": _forms(Op(("int", "int"), "T", "nls_t_transpose")),
    "permute": _forms(Op(("shape",), "T", "nls_t_permute")),
    "t": _forms(Op((), "T", "nls_t_t")),
    "slice": _forms(Op(("int", "int", "int"), "T", "nls_t_slice")),
    "select": _forms(Op(("int", "int"), "T", "nls_t_select")),
    "unsqueeze": _forms(Op(("int",), "T", "nls_t_unsqueeze")),
    "squeeze": _forms(Op(("int",), "T", "nls_t_squeeze")),
    "expand": _forms(Op(("shape",), "T", "nls_t_expand")),
    "flatten": _forms(Op((), "T", "nls_t_flatten")),
    # copies
    "contiguous": _forms(Op((), "T", "nls_t_contiguous")),
    "clone": _forms(Op((), "T", "nls_t_clone")),
    **{d: _forms(Op((), "T:" + d, "nls_t_cast", extra=(CODE[d],))) for d in DTYPES},
    # elementwise
    **{
        n: _forms(Op((), "T", "nls_t_" + n, float_only=True))
        for n in ("exp", "log", "sqrt", "tanh", "sigmoid", "sin", "cos")
    },
    "abs": _forms(Op((), "T", "nls_t_abs")),
    "relu": _forms(Op((), "T", "nls_t_relu")),
    "pow": _forms(Op(("float",), "T", "nls_t_pow", float_only=True)),
    "maximum": _forms(Op(("TS",), "T", "nls_t_binop", lead=("NLS_OP_MAX",))),
    "minimum": _forms(Op(("TS",), "T", "nls_t_binop", lead=("NLS_OP_MIN",))),
    "clamp": _forms(Op(("S", "S"), "T", "nls_t_clamp{s}")),
    # in place
    "fill": _forms(Op(("S",), "void", "nls_t_fill{s}")),
    "copy_": _forms(Op(("T",), "void", "nls_t_copy_")),
    "add_": _forms(Op(("TS",), "void", "nls_t_inplace", lead=("NLS_OP_ADD",))),
    "sub_": _forms(Op(("TS",), "void", "nls_t_inplace", lead=("NLS_OP_SUB",))),
    "mul_": _forms(Op(("TS",), "void", "nls_t_inplace", lead=("NLS_OP_MUL",))),
    "div_": _forms(Op(("TS",), "void", "nls_t_inplace", lead=("NLS_OP_DIV",))),
    # reductions: all elements to a number, or one axis to a tensor (keep holds that axis at size 1)
    **{
        n: _forms(
            Op((), "S", f"nls_t_{n}{{s}}", float_only=n == "mean"),
            Op(("int",), "T", f"nls_t_{n}_axis", float_only=n == "mean", extra=("false",)),
            Op(("int", "bool"), "T", f"nls_t_{n}_axis", float_only=n == "mean"),
        )
        for n in ("sum", "mean", "max", "min")
    },
    # scans: same shape, each element combining everything before it along the axis
    **{n: _forms(Op(("int",), "T", "nls_t_" + n)) for n in ("cumsum", "cumprod", "cummax", "cummin")},
    "argmax": _forms(
        Op((), "int", "nls_t_argmax"),
        Op(("int",), "T:i64", "nls_t_argmax_axis", extra=("false",)),
        Op(("int", "bool"), "T:i64", "nls_t_argmax_axis"),
    ),
    # products
    "matmul": _forms(Op(("T",), "T", "nls_t_matmul")),
    # comparing
    "equal": _forms(Op(("T",), "bool", "nls_t_equal")),
    "allclose": _forms(
        Op(("T",), "bool", "nls_t_allclose", extra=("1e-05", "1e-08")),
        Op(("T", "float", "float"), "bool", "nls_t_allclose"),
    ),
}

# Tensor.name(...): (params, float only, default element type when nothing says otherwise or None to work it out
# from the values given)
STATIC = {
    "zeros": (("shape",), False, "f32"),
    "ones": (("shape",), False, "f32"),
    "full": (("shape", "S"), False, None),
    "from": (("nested",), False, None),
    "from_bytes": (("bytes", "shape"), False, "f32"),
    "arange": (("S", "S?", "S?"), False, None),
    "linspace": (("float", "float", "int"), True, "f32"),
    "eye": (("int",), False, "f32"),
    "rand": (("shape", "int"), True, "f32"),
    "randn": (("shape", "int"), True, "f32"),
}


def _count(k: int) -> str:
    return f"{k} argument{'s' if k != 1 else ''}"


# checking -------------------------------------------------------------------------------------------------------------
def resolve(ck, t):
    """The type written Tensor<f32>."""
    if len(t.args) != 1:
        ck.err(t, f"Tensor takes one element type, like Tensor<f32>, got {len(t.args)}")
    a = t.args[0]
    name = getattr(a, "name", None)
    if name not in DTYPES or getattr(a, "args", None):
        shown = name if name is not None else "this type"
        ck.err(t, f"a tensor holds {', '.join(DTYPES[:-1])} or {DTYPES[-1]}, not {shown}")
    used(ck, t)
    return ("tensor", name)


def wrong_type(ck, node, name):
    """A hint for the bare names Tensor, f32, f64, i32, i64 (and the other element types) written as types."""
    if name == "Tensor":
        ck.err(node, "Tensor needs an element type, like Tensor<f32>, Tensor<i64> or Tensor<f16>")
    if name in DTYPES:
        ck.err(node, f"{name} is a tensor element type: write Tensor<{name}>")


def _number(ck, e, t, what):
    """e checked as one element of tensor type t."""
    return _as_elem(ck, ck.expr(e), t, what)


def _as_elem(ck, a, t, what):
    """An already checked expression as one element of tensor type t."""
    want = elem(t)
    if a.ty == "float" and want == "int":
        ck.err(a, f"{what} needs an int for {_shown(t)}; convert the tensor with .f32() or .f64() first")
    if a.ty not in ("int", "float"):
        from .typecheck import an

        ck.err(a, f"{what} needs {'a float' if want == 'float' else 'an int'}, found {an(a.ty)}")
    return ck.coerce(a, want)


def _shown(t) -> str:
    return f"Tensor<{t[1]}>"


def _any(t) -> str:
    from .typecheck import show

    return _shown(t) if is_tensor(t) else show(t)


def _tensor_or_number(ck, e, t, what):
    a = ck.expr(e)
    if is_tensor(a.ty):
        if a.ty != t:
            ck.err(a, f"{what} needs {_shown(t)}, found {_shown(a.ty)}; convert one with .{t[1]}() first")
        return a
    if a.ty in ("int", "float"):
        return _as_elem(ck, a, t, what)
    from .typecheck import an

    ck.err(a, f"{what} needs {_shown(t)} or a number, found {an(a.ty)}")


def _ret(ck, ret, t):
    if ret == "T":
        return t
    if ret.startswith("T:"):
        return ("tensor", ret[2:])
    if ret == "S":
        return elem(t)
    if ret == "shape":
        return ck.note(SHAPE)
    if ret == "list":
        return ck.note(("list", elem(t)))
    return ret


def check_method(ck, e, t):
    """value.name(...) on a tensor."""
    used(ck, e)
    forms = METHODS.get(e.name)
    if forms is None:
        ck.err(e, f"{_shown(t)} has no method {e.name!r}")
    n = len(e.args)
    op = None
    for f in forms:
        p = f.params
        if (p and p[0].startswith("ints*")) or len(p) == n:
            op = f
            break
    if op is None:
        counts = " or ".join(str(len(f.params)) for f in forms)
        ck.err(e, f".{e.name}() takes {counts} argument{'s' if counts != '1' else ''}, got {n}")
    if op.float_only and elem(t) != "float":
        ck.err(e, f".{e.name}() needs a float tensor, not {_shown(t)}; convert it with .f32() or .f64() first")
    what = f".{e.name}()"
    args = []
    if op.params == ("ints*",):
        args = [ck.expr(a, "int") for a in e.args]
    elif op.params == ("ints*S",):
        if n == 0:
            ck.err(e, ".set() needs the indexes and then the new value: t.set(i, j, v)")
        args = [ck.expr(a, "int") for a in e.args[:-1]] + [_number(ck, e.args[-1], t, what)]
    else:
        for a, p in zip(e.args, op.params):
            if p in ("int", "float", "bool"):
                args.append(ck.expr(a, p))
            elif p == "shape":
                args.append(ck.expr(a, SHAPE))
            elif p == "T":
                x = ck.expr(a)
                if x.ty != t:
                    shown = _shown(x.ty) if is_tensor(x.ty) else x.ty
                    ck.err(x, f"{what} needs {_shown(t)}, found {shown}")
                args.append(x)
            elif p == "S":
                args.append(_number(ck, a, t, what))
            else:  # TS
                args.append(_tensor_or_number(ck, a, t, what))
    e.args = args
    e.func, e.tensor_op = None, op
    e.ty = _ret(ck, op.ret, t)
    return e


def _list_depth(t):
    depth = 0
    while isinstance(t, tuple) and t[0] == "list":
        depth, t = depth + 1, t[1]
    return depth, t


def check_static(ck, e, want):
    """Tensor.name(...): making a tensor. The element type comes from the type the context expects."""
    used(ck, e)
    e.static, e.func = True, None
    if e.name not in STATIC:
        ck.err(e, f"Tensor has no function {e.name!r} ({', '.join(STATIC)})")
    params, float_only, default = STATIC[e.name]
    n = len(e.args)
    lo = len([p for p in params if not p.endswith("?")])
    if not lo <= n <= len(params):
        k = f"{lo} to {len(params)}" if lo != len(params) else str(lo)
        ck.err(e, f"Tensor.{e.name}() takes {k} argument{'s' if k != '1' else ''}, got {n}")
    what = f"Tensor.{e.name}()"
    d = want[1] if is_tensor(want) else None
    if e.name == "from":
        x = ck.expr(e.args[0])
        depth, leaf = _list_depth(x.ty)
        if depth == 0 or leaf not in ("int", "float"):
            ck.err(x, "Tensor.from() takes a list of numbers, or a list of such lists: Tensor.from([[1.0, 2.0]])")
        if d is None:
            d = "f32" if leaf == "float" else "i64"
        if leaf == "float" and d in INTS:
            ck.err(x, f"Tensor.from() cannot put floats into Tensor<{d}>; give ints, or make a float tensor first")
        e.args = [x]
        e.tensor_from = (depth, leaf == "float")
    else:
        checked = {}
        if d is None and default is None:  # from the values: any float makes f32, all ints make i64
            for k, p in enumerate(params[:n]):
                if p.startswith("S"):
                    checked[k] = ck.expr(e.args[k])
            d = "f32" if any(x.ty == "float" for x in checked.values()) else "i64"
        d = d or default
        t = ("tensor", d)
        if float_only and d in INTS:
            ck.err(e, f"{what} makes float tensors, not Tensor<{d}>")
        args = []
        for k, (a, p) in enumerate(zip(e.args, params)):
            p = p.rstrip("?")
            if p == "S":
                args.append(_as_elem(ck, checked[k], t, what) if k in checked else _number(ck, a, t, what))
            elif p == "shape":
                args.append(ck.expr(a, SHAPE))
            else:
                args.append(ck.expr(a, p))
        e.args = args
    e.tensor_static = d
    e.ty = ("tensor", d)
    return e


def check_binary(ck, e):
    """a op b where at least one side is a tensor: + - * / elementwise, numbers broadcast."""
    a, b = e.a.ty, e.b.ty
    if e.op in ("==", "!=", "<", ">", "<=", ">="):
        ck.err(e, f"cannot compare tensors with {e.op}; use a.equal(b) or a.allclose(b)")
    if e.op == "@":
        if not (is_tensor(a) and is_tensor(b)):
            ck.err(e, f"@ multiplies two tensors, not {_any(a)} and {_any(b)}")
        if a != b:
            ck.err(e, f"cannot apply @ to {_shown(a)} and {_shown(b)}; convert one with .{a[1]}() first")
        used(ck, e)
        e.ty = a
        return e
    if e.op not in OPS:
        ck.err(e, f"cannot apply {e.op} to tensors (+, -, * and / work elementwise, @ is the matrix product)")
    t = a if is_tensor(a) else b
    what = f"{e.op} with {_shown(t)}"
    if is_tensor(a) and is_tensor(b):
        if a != b:
            ck.err(e, f"cannot apply {e.op} to {_shown(a)} and {_shown(b)}; convert one with .{a[1]}() first")
    elif is_tensor(a):
        e.b = _as_elem(ck, e.b, t, what)
    else:
        e.a = _as_elem(ck, e.a, t, what)
    used(ck, e)
    e.ty = t
    return e


def check_compound(ck, s, tt, value):
    """x op= v on a tensor place: x = x op v, a new tensor."""
    op = s.op[0]
    if op not in OPS:
        ck.err(s, f"cannot apply {s.op} to tensors")
    if is_tensor(value.ty):
        if value.ty != tt:
            ck.err(s, f"cannot apply {s.op} to {_shown(tt)} and {_shown(value.ty)}")
        return value
    return _as_elem(ck, value, tt, f"{s.op} on {_shown(tt)}")


# C --------------------------------------------------------------------------------------------------------------------
def _as_tensor(g, code, ty, t, line):
    """A tensor operand: a number becomes a 0-axis tensor of t's element type (an owned temporary)."""
    if is_tensor(ty):
        return code
    if elem(t) == "float":
        return g.owned(t, f"nls_t_scalar_f({code}, {CODE[t[1]]})")[0]
    return g.owned(t, f"nls_t_scalar_i({code}, {CODE[t[1]]}, {line})")[0]


def gen_binop(g, op, a, at, b, bt, t, line):
    a = _as_tensor(g, a, at, t, line)
    b = _as_tensor(g, b, bt, t, line)
    return g.owned(t, f"nls_t_binop({OPS[op]}, {a}, {b}, {line})")


def gen_binary(g, e):
    a, _ = g.expr(e.a)
    b, _ = g.expr(e.b)
    if e.op == "@":
        return g.owned(e.ty, f"nls_t_matmul({a}, {b}, {e.line})")
    return gen_binop(g, e.op, a, e.a.ty, b, e.b.ty, e.ty, e.line)


def gen_neg(g, e, a):
    return g.owned(e.ty, f"nls_t_neg({a}, {e.line})")


def _result(g, ret, ty, code):
    if ret == "void":
        g.w(code + ";")
        return "", False
    if g.rc(ty):
        return g.owned(ty, code)
    return g.value(ty, code)


def _ints(codes) -> list:
    if not codes:
        return ["NULL", "0"]
    return [f"(const int64_t[]){{{', '.join(codes)}}}", str(len(codes))]


def gen_method(g, e):
    if getattr(e, "tensor_static", None):
        return gen_static(g, e)
    op = e.tensor_op
    t = e.obj.ty
    o, _ = g.expr(e.obj)
    codes = []
    for x in e.args:
        c, _ = g.expr(x)
        codes.append(c)
    if op.params == ("ints*",):
        args = _ints(codes)
    elif op.params == ("ints*S",):
        args = _ints(codes[:-1]) + [codes[-1]]
    else:
        args = [_as_tensor(g, c, x.ty, t, e.line) if p == "TS" else c for c, x, p in zip(codes, e.args, op.params)]
    name = op.c.replace("{s}", sfx(t))
    call = f"{name}({', '.join([*op.lead, o, *args, *op.extra, str(e.line)])})"
    return _result(g, op.ret, e.ty, call)


def gen_static(g, e):
    d = e.tensor_static
    t = ("tensor", d)
    codes = [g.expr(x)[0] for x in e.args]
    dt, ln, s = CODE[d], e.line, sfx(t)
    n = e.name
    if n == "from":
        depth, leaf_float = e.tensor_from
        code = f"nls_t_from_list({codes[0]}, {depth}, {int(leaf_float)}, {dt}, {ln})"
    elif n in ("zeros", "ones"):
        code = f"nls_t_full{s}({codes[0]}, {0 if n == 'zeros' else 1}, {dt}, {ln})"
    elif n == "full":
        code = f"nls_t_full{s}({codes[0]}, {codes[1]}, {dt}, {ln})"
    elif n == "arange":
        zero, one = ("0.0", "1.0") if s == "_f" else ("INT64_C(0)", "INT64_C(1)")
        start, end, step = (
            (zero, codes[0], one) if len(codes) == 1 else (codes[0], codes[1], one) if len(codes) == 2 else codes
        )
        code = f"nls_t_arange{s}({start}, {end}, {step}, {dt}, {ln})"
    elif n == "linspace":
        code = f"nls_t_linspace({codes[0]}, {codes[1]}, {codes[2]}, {dt}, {ln})"
    elif n == "eye":
        code = f"nls_t_eye({codes[0]}, {dt}, {ln})"
    elif n == "from_bytes":
        code = f"nls_t_from_bytes({codes[0]}, {codes[1]}, {dt}, {ln})"
    else:  # rand, randn
        code = f"nls_t_{n}({codes[0]}, {codes[1]}, {dt}, {ln})"
    return g.owned(t, code)
