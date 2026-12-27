"""C code generator for the Neuralese core language (after check.py has typed everything).

Ownership, the whole memory model in four rules:
  1. every variable of a counted type (str, list, a struct holding either) owns one count;
  2. reading a variable borrows it, and so does reading a field of a parameter (which cannot change while the
     function runs); a call result, a new string, a list element or any other field read is an owned temporary,
     released at the end of its statement unless it is moved into a variable;
  3. parameters are borrowed (the caller keeps them alive); results are owned;
  4. leaving a block, a loop round (break, continue) or the function (return) releases what was declared inside.

Evaluation is strictly left to right: every call, list read and new value is hoisted into a temporary in order.
"""

from __future__ import annotations

import os

from . import tensors
from .syntax import (
    FILES,
    Assign,
    Binary,
    Break,
    Call,
    Continue,
    ExprStmt,
    Field,
    ForEach,
    ForRange,
    Func,
    If,
    Index,
    Invoke,
    Lambda,
    Let,
    ListLit,
    Lit,
    MapLit,
    Match,
    Method,
    Name,
    PVariant,
    PWild,
    Return,
    StructLit,
    Try,
    Unary,
    While,
)
from .typecheck import Checker, EnumLit, FuncRef, is_enum, is_fn, is_handle, is_list, is_map, is_struct, show

RUNTIME_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime")
RUNTIME = os.path.join(RUNTIME_DIR, "nls_core.h")
RUNTIME_SYS = os.path.join(RUNTIME_DIR, "nls_sys.h")  # files, OS, sockets: only for programs with externs
RUNTIME_CRYPTO = os.path.join(RUNTIME_DIR, "nls_crypto.h")  # only for programs with nls_crypto_ externs
RUNTIME_DATA = os.path.join(RUNTIME_DIR, "nls_data.h")  # std.data: only for programs with nls_data_ externs
RUNTIME_DIST = os.path.join(RUNTIME_DIR, "nls_dist.h")  # std.dist: only for programs with nls_dist_ externs
RUNTIME_DIST_PLUGIN = os.path.join(RUNTIME_DIR, "nls_dist_plugin.h")  # std.dist's interface for outside transports
RUNTIME_KERNELS = os.path.join(RUNTIME_DIR, "nls_kernels.h")  # std.kernels (needs std.dist's collectives)
RUNTIME_THREAD = os.path.join(RUNTIME_DIR, "nls_thread.h")  # threads and what they share: only for programs using them
RUNTIME_TASK = os.path.join(RUNTIME_DIR, "nls_task.h")  # tasks: only for programs that start them

# the C name stem of each handle type: nls_thread *, nls_thread_retain, nls_thread_release, nls_drop_thread
HANDLE_C = {"thread": "thread", "chan": "chan", "mutex": "mutex", "atomic": "atomic", "task": "task"}
RUNTIME_TENSOR = os.path.join(RUNTIME_DIR, "nls_tensor.h")  # only for programs that use Tensor<D>


_CID = {
    ".": "_D",
    "_": "__",
    "<": "_L",
    ">": "_R",
    ",": "_C",
    " ": "",
    "[": "_Q",
    "]": "_E",
    "{": "_M",
    "}": "_N",
    ":": "_K",
    "(": "_P",
    ")": "_J",
    "-": "_T",
}


def cid(name: str) -> str:
    """A C identifier for a Neuralese name; generic instances like Pair<int, [str]> included (one-to-one)."""
    return "".join(_CID.get(c, c) for c in name)


def tag(t) -> str:
    if is_list(t):
        return "L" + tag(t[1])
    if is_map(t):
        return f"M{tag(t[1])}_{tag(t[2])}"
    if is_fn(t):
        return f"F{len(t[1])}" + "".join("_" + tag(p) for p in t[1]) + "_" + tag(t[2])
    if is_struct(t):
        return "S" + cid(t[1])
    if is_enum(t):
        return "E" + cid(t[1])
    if is_handle(t):
        return "H" + ("K" if t[0] == "task" else t[0][0].upper()) + "".join("_" + tag(x) for x in t[1:])
    if tensors.is_tensor(t):
        return "T" + t[1]
    return t


def str_hash(b: bytes) -> int:
    """nls_str_hash of a string literal, worked out here so the program never writes to a literal: literals are shared
    by every thread, and a string the program makes belongs to one thread."""
    m = (1 << 64) - 1
    h = 1469598103934665603
    for c in b:
        h = ((h ^ c) * 1099511628211) & m
    h ^= h >> 29
    h = (h * 0xBF58476D1CE4E5B9) & m
    h ^= h >> 32
    return h | 1


def is_simple(code: str) -> bool:
    """A C expression that reads nothing that can change: a name or a literal."""
    import re

    return re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|-?[0-9.eE+-]+|true|false", code) is not None


def str_pieces(e) -> list:
    """The operands of a tree of str + str, left to right (concatenation is associative, so this is their order)."""
    if isinstance(e, Binary) and e.op == "+" and e.ty == "str":
        return str_pieces(e.a) + str_pieces(e.b)
    return [e]


def append_parts(s) -> list | None:
    """For s += x and s = s + x on a str, the pieces to append to s in order; None for any other assignment.
    The pieces are evaluated first, in source order, as the concatenation would; only then is s changed."""
    if s.op == "+=":
        return str_pieces(s.value)
    if s.op == "=" and isinstance(s.target, Name):
        pieces = str_pieces(s.value)
        first = pieces[0]
        if len(pieces) > 1 and isinstance(first, Name) and first.id == s.target.id:
            return pieces[1:]
    return None


def has_index(e) -> bool:
    """Does a place go through a list or map element (storage that can move while a pointer to it is held)?"""
    if isinstance(e, Index):
        return True
    if isinstance(e, Field):
        return has_index(e.obj)
    return False


INT_FN = {"+": "nls_add", "-": "nls_sub", "*": "nls_mul", "/": "nls_div", "%": "nls_mod"}


def int_op(op: str, a: str, b: str, line: int, bnode) -> str:
    """C for `a op b` on ints. Arithmetic is checked for overflow; & | ^ never fail. A shift whose count is a number
    (already checked to be 0 to 63) needs no run-time check; any other count is checked by nls_shl/sar/shr."""
    if op in INT_FN:
        return f"{INT_FN[op]}({a}, {b}, {line})"
    if op in ("&", "|", "^"):
        return f"({a} {op} {b})"
    if isinstance(bnode, Lit):
        n = bnode.value
        return {
            "<<": f"((int64_t)((uint64_t)({a}) << {n}))",
            ">>": f"nls_sar_c({a}, {n})",
            ">>>": f"((int64_t)((uint64_t)({a}) >> {n}))",
        }[op]
    fn = {"<<": "nls_shl", ">>": "nls_sar", ">>>": "nls_shr"}[op]
    return f"{fn}({a}, {b}, {line})"


def bound_names(node) -> set:
    """Every name a statement list binds or assigns anywhere inside it (let, loop variables, match bindings, lambda
    parameters, x = ...)."""
    out = set()
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, (list, tuple)):
            stack.extend(n)
            continue
        if not hasattr(n, "__dataclass_fields__"):
            continue
        if isinstance(n, Let):
            out.add(n.name)
        elif isinstance(n, (ForEach, ForRange)):
            out.add(n.var)
        elif isinstance(n, Assign) and isinstance(n.target, Name):
            out.add(n.target.id)
        elif isinstance(n, PVariant):
            out.update(b for b in n.binds if isinstance(b, str))
        elif isinstance(n, Lambda):
            out.update(p[0] for p in n.params)
        for f in n.__dataclass_fields__:
            v = getattr(n, f, None)
            if isinstance(v, (list, tuple)) or hasattr(v, "__dataclass_fields__"):
                stack.append(v)
    return out


class Gen:
    def __init__(self, ck: Checker):
        self.ck = ck
        self.lines: list[str] = []
        self.ind = 1
        self.n = 0
        self.temps: list[list] = []  # frames of owned temporaries: (cname, type)
        self.scopes: list[dict] = []  # {"vars": [(cname, type)], "loop": bool}
        self.lits: dict[str, str] = {}
        self.fn: Func | None = None
        self.extra_protos: list[str] = []  # closures and functions used as values
        self.extra_bodies: list[str] = []
        self.fn_values: set = set()
        self.send_types: dict = {}  # tag -> type: values copied for another thread through a send_<tag> helper
        self.run_types: dict = {}  # tag -> type: what spawned threads return (one nls_run_<tag> each)
        self.task_types: dict = {}  # tag -> type: what tasks return (one nls_trun_<tag> each)

    # types ---------------------------------------------------------------------------------------------------------
    def ct(self, t) -> str:
        return {
            "int": "int64_t",
            "float": "double",
            "bool": "bool",
            "str": "nls_str *",
            "bytes": "nls_bytes *",
            "void": "void",
        }.get(t) or (
            "nls_list *"
            if is_list(t)
            else "nls_map *"
            if is_map(t)
            else "nls_fn *"
            if is_fn(t)
            else f"nls_{HANDLE_C[t[0]]} *"
            if is_handle(t)
            else "nls_tensor *"
            if tensors.is_tensor(t)
            else f"{tag(t)[0]}_{cid(t[1])}"
        )

    def rc(self, t) -> bool:
        if t in ("str", "bytes") or is_list(t) or is_map(t) or is_fn(t) or is_handle(t) or tensors.is_tensor(t):
            return True
        if is_struct(t):
            return any(self.rc(ft) for ft in self.ck.structs[t[1]].values())
        if is_enum(t):
            return any(self.rc(pt) for ts in self.ck.enums[t[1]].values() for pt in ts)
        return False

    def retain(self, t, x) -> str:
        if t == "str":
            return f"nls_str_retain({x})"
        if t == "bytes":
            return f"nls_bytes_retain({x})"
        if is_list(t):
            return f"nls_list_retain({x})"
        if is_map(t):
            return f"nls_map_retain({x})"
        if is_fn(t):
            return f"nls_fn_retain({x})"
        if is_handle(t):
            return f"nls_{HANDLE_C[t[0]]}_retain({x})"
        if tensors.is_tensor(t):
            return f"nls_t_retain({x})"
        return f"copy_{tag(t)}({x})"

    def release(self, t, x) -> str:
        if t == "str":
            return f"nls_str_release({x});"
        if t == "bytes":
            return f"nls_bytes_release({x});"
        if is_list(t):
            return f"nls_list_release({x});"
        if is_map(t):
            return f"nls_map_release({x});"
        if is_fn(t):
            return f"nls_fn_release({x});"
        if is_handle(t):
            return f"nls_{HANDLE_C[t[0]]}_release({x});"
        if tensors.is_tensor(t):
            return f"nls_t_release({x});"
        return f"drop_{tag(t)}(&{x});"

    def drop_fn(self, t) -> str:
        if t == "str":
            return "nls_drop_str"
        if t == "bytes":
            return "nls_drop_bytes"
        if is_list(t):
            return "nls_drop_list"
        if is_map(t):
            return "nls_drop_map"
        if is_fn(t):
            return "nls_drop_fn"
        if is_handle(t):
            return f"nls_drop_{HANDLE_C[t[0]]}"
        if tensors.is_tensor(t):
            return "nls_drop_tensor"
        if (is_struct(t) or is_enum(t)) and self.rc(t):
            return f"nls_dropv_{tag(t)}"
        return "NULL"

    def key(self, t, x) -> str:
        return f"((nls_key){{.s = {x}}})" if t == "str" else f"((nls_key){{.i = (int64_t)({x})}})"

    def repr(self, t, x) -> str:
        """An owned nls_str * showing x the way it appears inside a list or struct (strings quoted)."""
        return {
            "int": f"nls_str_from_int({x})",
            "float": f"nls_str_from_float({x})",
            "bool": f"nls_str_from_bool({x})",
            "str": f"nls_str_quote({x})",
            "bytes": f"nls_bytes_repr({x})",
        }.get(t) or (
            f'nls_str_make("<{show(t)}>", {len(show(t).encode()) + 2})'
            if is_fn(t) or is_handle(t)
            else f"nls_t_repr({x})"
            if tensors.is_tensor(t)
            else f"repr_{tag(t)}({x})"
        )

    def send(self, t, cx: str, x: str) -> str:
        """An owned copy of x for another thread (see nls_thread.h); handles are shared, so they are retained."""
        if not self.rc(t):
            return x
        if t == "str":
            return f"nls_str_send({cx}, {x})"
        if t == "bytes":
            return f"nls_bytes_send({cx}, {x})"
        if is_fn(t):
            return f"nls_fn_send({cx}, {x})"
        if is_handle(t) and t[0] == "task":
            return f"nls_task_send({x})"
        if is_handle(t):
            return self.retain(t, x)
        if tensors.is_tensor(t):
            return f"nls_t_send({cx}, {x})"
        self.send_types.setdefault(tag(t), t)
        return f"send_{tag(t)}({cx}, {x})"

    def send_helper(self, t) -> tuple:
        """(prototype, definition) of send_<tag>, the copy of one list, map, struct or enum type."""
        c, tg = self.ct(t), tag(t)
        head = f"static {c} send_{tg}(nls_sendcx *cx, {c} x)"
        if is_list(t):
            el = t[1]
            ec = self.ct(el)
            fill = (
                f"for (long i = 0; i < x->len; i++) (({ec} *)n->data)[i] = "
                f"{self.send(el, 'cx', f'(({ec} *)x->data)[i]')};"
                if self.rc(el)
                else "if (x->len) memcpy(n->data, x->data, (size_t)(x->len * x->esz));"
            )
            body = f"int done; nls_list *n = nls_list_send_begin(cx, x, &done); if (done) return n; {fill} n->len = x->len; return n;"
        elif is_map(t):
            kt, vt = t[1], t[2]
            vc = self.ct(vt)
            put = (
                "nls_str *k = nls_str_send(cx, x->keys[e].s); nls_map_set(n, (nls_key){.s = k}, &v); nls_str_release(k);"
                if kt == "str"
                else "nls_map_set(n, x->keys[e], &v);"
            )
            body = (
                "int done; nls_map *n = nls_map_send_begin(cx, x, &done); if (done) return n; "
                f"for (long e = 0; e < x->n; e++) {{ if (!x->live[e]) continue; "
                f"{vc} v = {self.send(vt, 'cx', f'(*({vc} *)(x->vals + e * x->vsz))')}; {put} }} return n;"
            )
        elif is_struct(t):
            fields = self.ck.structs[t[1]]
            body = "".join(
                f"x.f_{fn} = {self.send(ft, 'cx', f'x.f_{fn}')}; " for fn, ft in fields.items() if self.rc(ft)
            )
            body += "return x;"
        else:
            cases = []
            for k, ts in enumerate(self.ck.enums[t[1]].values()):
                sets = "".join(
                    f" x.u.v{k}.a{j} = {self.send(pt, 'cx', f'x.u.v{k}.a{j}')};"
                    for j, pt in enumerate(ts)
                    if self.rc(pt)
                )
                if sets:
                    cases.append(f"case {k}:{sets} break;")
            body = f"switch (x.tag) {{ {' '.join(cases)} default: break; }} return x;"
        return head + ";", head + " { " + body + " }"

    def thread_helpers(self) -> tuple:
        """Prototypes and definitions of the send_ copies and nls_run_ thread bodies the program asked for."""
        protos, defs, done = [], [], set()
        while len(done) < len(self.send_types):  # a helper can ask for more (a list of structs needs the struct's)
            for tg in sorted(set(self.send_types) - done):
                done.add(tg)
                p, d = self.send_helper(self.send_types[tg])
                protos.append(p)
                defs.append(d)
        for tg, rt in sorted(self.run_types.items()):
            call = f"(({self.ct(rt)} (*)(nls_fn *))t->f->code)(t->f)"
            keep = f"{call};" if rt == "void" else f"{self.ct(rt)} r = {call}; memcpy(t->result, &r, sizeof r);"
            protos.append(f"static void nls_run_{tg}(nls_thread *t) {{ {keep} }}")
        for tg, rt in sorted(self.task_types.items()):
            call = f"(({self.ct(rt)} (*)(nls_fn *))t->f->code)(t->f)"
            keep = f"{call};" if rt == "void" else f"{self.ct(rt)} r = {call}; memcpy(t->result, &r, sizeof r);"
            protos.append(f"static void nls_trun_{tg}(nls_task *t) {{ {keep} }}")
        return protos, defs

    def tostr(self, t, x) -> str:
        return self.retain("str", x) if t == "str" else self.repr(t, x)

    # emission helpers -------------------------------------------------------------------------------------------------
    def w(self, s: str):
        self.lines.append("    " * self.ind + s)

    def tmp(self, p="t") -> str:
        self.n += 1
        return f"{p}{self.n}"

    def owned(self, t, code: str) -> tuple:
        """Store an owned value in a temporary released at the end of the statement."""
        v = self.tmp()
        self.w(f"{self.ct(t)} {v} = {code};")
        self.temps[-1].append((v, t))
        return v, True

    def value(self, t, code: str) -> tuple:
        """Store a plain (uncounted) value in a temporary, to fix the order of evaluation."""
        v = self.tmp()
        self.w(f"{self.ct(t)} {v} = {code};")
        return v, False

    def move(self, t, res) -> str:
        """Take ownership of an expression result: steal an owned temporary, or retain a borrowed value."""
        code, own = res
        if not self.rc(t):
            return code
        if own:
            for k, (v, _) in enumerate(self.temps[-1]):
                if v == code:
                    del self.temps[-1][k]
                    return code
            raise AssertionError("owned value not in the current frame")
        return self.retain(t, code)

    def begin(self):
        self.temps.append([])

    def end(self):
        for v, t in reversed(self.temps.pop()):
            self.w(self.release(t, v))

    @staticmethod
    def c_bytes(b: bytes) -> str:
        return '"' + "".join(f"\\{c:03o}" if (c < 32 or c > 126 or c in (34, 63, 92)) else chr(c) for c in b) + '"'

    def lit(self, s: str) -> str:
        if s not in self.lits:
            self.lits[s] = f"nls_lit{len(self.lits)}"
        return f"((nls_str *)&{self.lits[s]})"

    # expressions ----------------------------------------------------------------------------------------------------
    def expr(self, e) -> tuple:
        """C code for e, and whether that code is an owned temporary."""
        t = e.ty
        if isinstance(e, Lit):
            if e.kind == "str":
                return self.lit(e.value), False
            if e.kind == "bytes":  # a new buffer each time: bytes can be changed
                return self.owned("bytes", f"nls_bytes_make({self.c_bytes(e.value)}, {len(e.value)})")
            if e.kind == "bool":
                return ("true" if e.value else "false"), False
            if e.kind == "int":
                return (f"INT64_C({e.value})" if e.value != -(2**63) else "INT64_MIN"), False
            return repr(float(e.value)), False
        if isinstance(e, Name):
            if e.id == "self" and self.fn.self_mode == "var":
                return "(*u_self)", False
            return f"u_{e.id}", False
        if isinstance(e, Unary):
            a, _ = self.expr(e.a)
            if e.op == "!":
                return f"(!{a})", False
            if e.op == "~":
                return f"(~{a})", False
            if tensors.is_tensor(t):
                return tensors.gen_neg(self, e, a)
            return (f"nls_neg({a}, {e.line})" if t == "int" else f"(-{a})"), False
        if isinstance(e, Binary):
            return self.binary(e)
        if isinstance(e, Call):
            return self.call(e)
        if isinstance(e, Method):
            return self.method(e)
        if isinstance(e, Try):
            return self.try_(e)
        if isinstance(e, Lambda):
            return self.lambda_(e)
        if isinstance(e, FuncRef):
            return self.func_value(e.name), False
        if isinstance(e, Invoke):
            return self.invoke(e)
        if isinstance(e, Field):
            o, _ = self.expr(e.obj)
            if e.name == "await" and is_handle(e.obj.ty) and e.obj.ty[0] in ("task", "thread"):
                return self.task_await(o, t, e.line, e.obj.ty[0])
            code = f"{o}.f_{e.name}"
            if self.rc(t) and self.borrowed_base(e.obj):  # the parameter keeps it alive: no count needed
                return code, False
            return self.owned(t, self.retain(t, code)) if self.rc(t) else self.value(t, code)
        if isinstance(e, Index):
            o, _ = self.expr(e.obj)
            i, _ = self.expr(e.idx)
            if e.obj.ty == "bytes":
                return self.value("int", f"nls_bytes_at({o}, {i}, {e.line})")
            if is_map(e.obj.ty):
                at = f"nls_map_at({o}, {self.key(e.obj.ty[1], i)}, {e.line})"
                loop = self.map_loop_of(e)
                if loop:  # the entry the loop is on, unless the loop had to copy its keys
                    it, itr = loop
                    at = f"({itr}.snap ? {at} : (void *)({it}->vals + {itr}.cur * {it}->vsz))"
                code = f"(*({self.ct(t)} *){at})"
            else:
                code = f"(*({self.ct(t)} *)nls_list_at_t({o}, {i}, {e.line}, sizeof({self.ct(t)})))"
            return self.owned(t, self.retain(t, code)) if self.rc(t) else self.value(t, code)
        if isinstance(e, ListLit):
            el = t[1]
            v, _ = self.owned(t, f"nls_list_new(sizeof({self.ct(el)}), {self.drop_fn(el)})")
            for x in e.items:
                item = self.move(el, self.expr(x))
                tv = self.tmp("e")
                self.w(f"{{ {self.ct(el)} {tv} = {item}; nls_list_push_t({v}, &{tv}, sizeof({self.ct(el)})); }}")
            return v, True
        if isinstance(e, MapLit):
            kt, vt = t[1], t[2]
            v, _ = self.owned(t, f"nls_map_new({1 if kt == 'str' else 0}, sizeof({self.ct(vt)}), {self.drop_fn(vt)})")
            for ke, ve in e.pairs:
                k, _ = self.expr(ke)
                val = self.move(vt, self.expr(ve))
                tv = self.tmp("e")
                self.w(f"{{ {self.ct(vt)} {tv} = {val}; nls_map_set({v}, {self.key(kt, k)}, &{tv}); }}")
            return v, True
        if isinstance(e, EnumLit):
            vs = self.ck.enums[e.enum]
            k = list(vs).index(e.variant)
            parts = [f".tag = {k}"]
            for j, (a, pt) in enumerate(zip(e.args, vs[e.variant])):
                parts.append(f".u.v{k}.a{j} = {self.move(pt, self.expr(a))}")
            code = f"({self.ct(t)}){{{', '.join(parts)}}}"
            return self.owned(t, code) if self.rc(t) else self.value(t, code)
        if isinstance(e, StructLit):
            parts = []
            for fname, fe in e.fields:
                parts.append(f".f_{fname} = {self.move(fe.ty, self.expr(fe))}")
            code = f"({self.ct(t)}){{{', '.join(parts)}}}"
            return self.owned(t, code) if self.rc(t) else self.value(t, code)
        raise AssertionError(f"no C for {type(e).__name__}")

    def binary(self, e) -> tuple:
        if e.op in ("&&", "||"):
            a, _ = self.expr(e.a)
            v = self.tmp("b")
            self.w(f"bool {v} = {a};")
            self.w(f"if ({'' if e.op == '&&' else '!'}{v}) {{")
            self.ind += 1
            self.begin()
            b, _ = self.expr(e.b)
            self.w(f"{v} = {b};")
            self.end()
            self.ind -= 1
            self.w("}")
            return v, False
        if tensors.is_tensor(e.ty):
            return tensors.gen_binary(self, e)
        a, _ = self.expr(e.a)
        b, _ = self.expr(e.b)
        at, t = e.a.ty, e.ty
        if e.op in ("+", "-", "*", "/", "%"):
            if t == "str":
                return self.owned("str", f"nls_str_concat({a}, {b})")
            if t == "int":
                return int_op(e.op, a, b, e.line, e.b), False
            if e.op == "%":
                return f"fmod({a}, {b})", False
            return f"({a} {e.op} {b})", False
        if e.op in ("&", "|", "^", "<<", ">>", ">>>"):
            return int_op(e.op, a, b, e.line, e.b), False
        if at == "str":
            if e.op in ("==", "!="):
                return f"({'' if e.op == '==' else '!'}nls_str_eq({a}, {b}))", False
            return f"(nls_str_cmp({a}, {b}) {e.op} 0)", False
        if at == "bytes":
            if e.op in ("==", "!="):
                return f"({'' if e.op == '==' else '!'}nls_bytes_eq({a}, {b}))", False
            return f"(nls_bytes_cmp({a}, {b}) {e.op} 0)", False
        return f"({a} {e.op} {b})", False

    def call(self, e: Call) -> tuple:
        args = [self.expr(a) for a in e.args]
        codes = [c for c, _ in args]
        t = e.ty
        if e.user:
            code = f"{e.fn if getattr(e, 'extern', False) else 'f_' + cid(e.fn)}({', '.join(codes)})"
            if t == "void":
                self.w(code + ";")
                return "", False
            return self.owned(t, code) if self.rc(t) else self.value(t, code)
        fn, ts = e.fn, [a.ty for a in e.args]
        if fn == "print":
            if self.ck.uses_threads:  # one print is one line, whatever other threads print
                self.w("flockfile(stdout);")
            for k, (c, at) in enumerate(zip(codes, ts)):
                if k:
                    self.w("fputc(' ', stdout);")
                if at == "int":
                    self.w(f'printf("%lld", (long long){c});')
                elif at == "bool":
                    self.w(f'fputs({c} ? "true" : "false", stdout);')
                elif at == "str":
                    self.w(f"fwrite({c}->data, 1, (size_t){c}->len, stdout);")
                else:
                    s = self.tmp("s")
                    self.w(
                        f"{{ nls_str *{s} = {self.repr(at, c)}; fwrite({s}->data, 1, (size_t){s}->len, stdout); "
                        f"nls_str_release({s}); }}"
                    )
            self.w("fputc('\\n', stdout);")
            if self.ck.uses_threads:
                self.w("funlockfile(stdout);")
            return "", False
        if fn == "spawn":
            rt = ts[0][2]
            self.run_types.setdefault(tag(rt), rt)
            cx, fc = self.tmp("cx"), self.tmp("fc")
            if self.ck.uses_tasks:
                self.w(f"nls_send_line = {e.line};")
            self.w(f"nls_sendcx {cx} = {{0}}; nls_fn *{fc} = nls_fn_send(&{cx}, {codes[0]}); nls_cx_done(&{cx});")
            size = "0" if rt == "void" else f"sizeof({self.ct(rt)})"
            return self.owned(t, f"nls_thread_start({fc}, nls_run_{tag(rt)}, {size}, {self.drop_fn(rt)}, {e.line})")
        if fn == "task":  # the task shares the closure with this thread: no copy
            rt = ts[0][2]
            self.task_types.setdefault(tag(rt), rt)
            size = "0" if rt == "void" else f"sizeof({self.ct(rt)})"
            f = self.retain(ts[0], codes[0])
            return self.owned(t, f"nls_task_start({f}, nls_trun_{tag(rt)}, {size}, {self.drop_fn(rt)}, {e.line})")
        if fn == "channel":
            el = t[1]
            bound = codes[0] if codes else "0"
            if codes:
                self.w(f'if ({bound} < 1) nls_panic({e.line}, "a channel\'s capacity must be at least 1");')
            return self.owned(t, f"nls_chan_new(sizeof({self.ct(el)}), {self.drop_fn(el)}, {bound}, {e.line})")
        if fn == "mutex":
            el = t[1]
            v = self.copied(el, codes[0], e.line)
            return self.owned(t, f"nls_mutex_new(sizeof({self.ct(el)}), {self.drop_fn(el)}, &{v})")
        if fn == "atomic":
            return self.owned(t, f"nls_atomic_new({codes[0]})")
        if fn == "len":
            if tensors.is_tensor(ts[0]):
                return self.value("int", f"nls_t_len({codes[0]}, {e.line})")
            return (f"((int64_t){codes[0]}->len)"), False
        if fn == "str":
            return self.owned("str", self.tostr(ts[0], codes[0]))
        if fn == "bytes":
            c = codes[0]
            if ts[0] == "str":
                return self.owned("bytes", f"nls_bytes_from_str({c})")
            if ts[0] == "bytes":
                return self.owned("bytes", f"nls_bytes_make({c}->data, {c}->len)")
            return self.owned("bytes", f"nls_bytes_from_list({c}, {e.line})")
        if fn == "int":
            c = codes[0]
            code = {
                "int": c,
                "float": f"nls_f2i({c}, {e.line})",
                "bool": f"((int64_t){c})",
                "str": f"nls_str_to_int({c}, {e.line})",
            }[ts[0]]
            return self.value("int", code)
        if fn == "float":
            c = codes[0]
            code = {"int": f"((double){c})", "float": c, "str": f"nls_str_to_float({c}, {e.line})"}[ts[0]]
            return (code, False) if ts[0] != "str" else self.value("float", code)
        if fn in ("sqrt", "exp", "log", "log1p", "sin", "cos", "tan", "floor", "ceil"):
            return f"{fn}({codes[0]})", False
        if fn == "pow":
            return f"pow({codes[0]}, {codes[1]})", False
        if fn == "abs":
            return (f"nls_iabs({codes[0]}, {e.line})" if t == "int" else f"fabs({codes[0]})"), False
        if fn in ("min", "max"):
            a, b = codes
            op = "<" if fn == "min" else ">"
            if t == "float":
                return f"f{fn}({a}, {b})", False
            return f"(({a}) {op} ({b}) ? ({a}) : ({b}))", False
        if fn == "input":
            return self.owned("str", "nls_input()")
        if fn == "exit":
            self.w(f"nls_run_at_exit(); fflush(stdout); fflush(stderr); _Exit((int){codes[0]});")
            return "", False
        if fn == "ord":
            return self.value("int", f"nls_ord({codes[0]}, {e.line})")
        if fn == "chr":
            return self.owned("str", f"nls_chr({codes[0]}, {e.line})")
        if fn == "panic":
            self.w(f"nls_panic({e.line}, {codes[0]}->data);")
            return "", False
        raise AssertionError(fn)

    def user_method(self, e: Method) -> tuple:
        f, t = e.func, e.ty
        name = f"m_{cid(f.owner)}_{cid(f.name)}"
        if e.static:
            args = [self.expr(a)[0] for a in e.args]
            return self.result(t, f"{name}({', '.join(args)})")
        if f.self_mode == "let":
            o, _ = self.expr(e.obj)
            args = [self.expr(a)[0] for a in e.args]
            return self.result(t, f"{name}({', '.join([o] + args)})")
        st = e.obj.ty
        if has_index(e.obj):  # copy in, call, copy back: the element may move while the call runs
            args = [self.expr(a)[0] for a in e.args]
            cp = self.tmp("self")
            self.w(f"{self.ct(st)} {cp} = {self.retain(st, self.place(e.obj)) if self.rc(st) else self.place(e.obj)};")
            res = self.result(t, f"{name}({', '.join(['&' + cp] + args)})")
            pp = self.tmp("p")
            self.w(f"{self.ct(st)} *{pp} = &{self.place(e.obj)};")
            if self.rc(st):
                self.w(self.release(st, f"*{pp}"))
            self.w(f"*{pp} = {cp};")
            return res
        pl = self.place(e.obj)
        args = [self.expr(a)[0] for a in e.args]
        return self.result(t, f"{name}({', '.join(['&' + pl] + args)})")

    def copied(self, t, x, line=0) -> str:
        """A variable holding an owned copy of x, made for another thread (see send)."""
        v = self.tmp("cp")
        if not self.rc(t):
            self.w(f"{self.ct(t)} {v} = {x};")
            return v
        if self.ck.uses_tasks and line:  # for the error a Task found in the copy gives
            self.w(f"nls_send_line = {line};")
        cx = self.tmp("cx")
        self.w(f"nls_sendcx {cx} = {{0}}; {self.ct(t)} {v} = {self.send(t, '&' + cx, x)}; nls_cx_done(&{cx});")
        return v

    def task_await(self, o: str, t, line, kind: str = "task") -> tuple:
        if t == "void":
            self.w(f"nls_{kind}_await({o}, NULL, 0, {line});")
            return "", False
        v = self.tmp()
        self.w(f"{self.ct(t)} {v}; nls_{kind}_await({o}, &{v}, sizeof {v}, {line});")
        if self.rc(t):
            self.temps[-1].append((v, t))
            return v, True
        return v, False

    def handle_method(self, e: Method, o: str, ot, t) -> tuple:
        n, line = e.name, e.line
        if ot[0] == "task":
            return self.value("bool", f"nls_task_is_done({o})")
        if ot[0] == "thread":
            if n == "is_done":
                return self.value("bool", f"nls_thread_is_done({o})")
            if t == "void":
                self.w(f"nls_thread_join({o}, NULL, 0, {line});")
                return "", False
            v = self.tmp()
            self.w(f"{self.ct(t)} {v}; nls_thread_join({o}, &{v}, sizeof {v}, {line});")
            if self.rc(t):
                self.temps[-1].append((v, t))
                return v, True
            return v, False
        if ot[0] == "atomic":
            args = [self.expr(a)[0] for a in e.args]
            if n == "get":
                return self.value("int", f"nls_atomic_get({o})")
            if n == "set":
                self.w(f"nls_atomic_set({o}, {args[0]});")
                return "", False
            if n == "add":
                return self.value("int", f"nls_atomic_add({o}, {args[0]}, {line})")
            if n == "swap":
                return self.value("int", f"nls_atomic_swap({o}, {args[0]})")
            return self.value("bool", f"nls_atomic_cas({o}, {args[0]}, {args[1]})")
        el = ot[1]
        ec = self.ct(el)
        if ot[0] == "chan":
            if n == "send":
                v = self.copied(el, self.expr(e.args[0])[0], line)
                self.w(f"nls_chan_send({o}, &{v}, {line});")
                return "", False
            if n in ("recv", "try_recv"):
                v, ok = self.tmp("rv"), self.tmp("ok")
                self.w(f"{ec} {v}; bool {ok} = nls_chan_recv({o}, &{v}, {1 if n == 'recv' else 0});")
                code = f"({ok} ? ({self.ct(t)}){{.tag = 0, .u.v0.a0 = {v}}} : ({self.ct(t)}){{.tag = 1}})"
                return self.owned(t, code) if self.rc(t) else self.value(t, code)
            if n == "close":
                self.w(f"nls_chan_close({o});")
                return "", False
            if n == "len":
                return self.value("int", f"nls_chan_len({o})")
            return self.value("bool", f"nls_chan_is_closed({o})")
        # Mutex: the guarded value is reached only between lock and unlock, and nothing of it leaves without a copy
        slot = f"(*({ec} *){o}->val)"
        if n == "set":
            v = self.copied(el, self.expr(e.args[0])[0], line)
            old = self.tmp("old")
            self.w(f"nls_mutex_lock({o}, {line}); {ec} {old} = {slot}; {slot} = {v}; nls_mutex_unlock({o});")
            if self.rc(el):
                self.w(self.release(el, old))
            return "", False
        if n == "get":
            self.w(f"nls_mutex_lock({o}, {line});")
            v = self.copied(el, slot, line)
            self.w(f"nls_mutex_unlock({o});")
            if self.rc(el):
                self.temps[-1].append((v, el))
                return v, True
            return v, False
        a = e.args[0]
        ft = a.ty
        f, _ = self.expr(a)
        if self.rc(el) and any(self.rc(ct) for _, ct in getattr(a, "captures", [])):
            # what it captured is copied, so nothing it puts into the guarded value is also held outside
            fc = self.tmp("fc")
            cx = self.tmp("cx")
            self.w(f"nls_sendcx {cx} = {{0}}; nls_fn *{fc} = nls_fn_send(&{cx}, {f}); nls_cx_done(&{cx});")
            drop_f = f"nls_fn_release({fc});"
            f = fc
        else:
            drop_f = ""
        call = f"(({self.fn_cast(ft)}{f}->code)({f}, {slot}))"
        self.w(f"nls_mutex_lock({o}, {line});")
        if n == "update":
            nv = self.tmp("nv")
            self.w(f"{ec} {nv} = {call};")
            if self.rc(el):
                self.w(self.release(el, slot))
            self.w(f"{slot} = {nv};")
            if drop_f:
                self.w(drop_f)
            self.w(f"nls_mutex_unlock({o});")
            return "", False
        if t == "void":
            self.w(f"{call};")
            if drop_f:
                self.w(drop_f)
            self.w(f"nls_mutex_unlock({o});")
            return "", False
        r = self.tmp("r")
        self.w(f"{self.ct(t)} {r} = {call};")
        out = self.copied(t, r, line)
        if self.rc(t):
            self.w(self.release(t, r))
        if drop_f:
            self.w(drop_f)
        self.w(f"nls_mutex_unlock({o});")
        if self.rc(t):
            self.temps[-1].append((out, t))
            return out, True
        return out, False

    def result(self, t, code) -> tuple:
        if t == "void":
            self.w(code + ";")
            return "", False
        return self.owned(t, code) if self.rc(t) else self.value(t, code)

    # closures ---------------------------------------------------------------------------------------------------------
    def fn_cast(self, t) -> str:
        return f"({self.ct(t[2])} (*)(nls_fn *{''.join(', ' + self.ct(p) for p in t[1])}))"

    def invoke(self, e: Invoke) -> tuple:
        t = e.f.ty
        f = self.hold(t, self.expr(e.f)[0])
        args = [self.expr(a)[0] for a in e.args]
        return self.result(e.ty, f"(({self.fn_cast(t)}{f}->code)({', '.join([f] + args)}))")

    def func_value(self, name) -> str:
        """A named function as a value: a static nls_fn whose code forwards to the function."""
        c = cid(name)
        if name not in self.fn_values:
            self.fn_values.add(name)
            f = self.ck.funcs[name]
            ps = [f"{self.ct(pt)} a{k}" for k, pt in enumerate(f.param_types)]
            call = f"f_{c}({', '.join(f'a{k}' for k in range(len(ps)))})"
            rt = self.ct(f.ret_type)
            self.extra_protos.append(f"static {rt} fw_{c}({', '.join(['nls_fn *self'] + ps)});")
            self.extra_protos.append(f"static nls_fn fo_{c} = {{-1, (void *)fw_{c}, NULL}};")
            self.extra_bodies.append(
                f"static {rt} fw_{c}({', '.join(['nls_fn *self'] + ps)}) {{ "
                f"{'' if rt == 'void' else 'return '}{call}; }}"
            )
        return f"(&fo_{c})"

    def borrowed_base(self, e) -> bool:
        """Whether e is a parameter (self that the method only reads included), or a field of one, with no local of
        the same name: parameters cannot be reassigned and the caller keeps them alive, so a field read from one can
        be borrowed instead of counted."""
        if isinstance(e, Name):
            names = [p[0] for p in self.fn.params]
            if self.fn.self_mode == "let":
                names.append("self")
            if e.id not in names:
                return False
            return not any(v == f"u_{e.id}" for sc in self.scopes for v, _ in sc["vars"])
        if isinstance(e, Field):
            return e.name != "await" and self.borrowed_base(e.obj)
        return False

    def lambda_(self, e: Lambda) -> tuple:
        lf, caps = e.func, e.captures
        k = self.tmp("lam")
        env = f"env_{k}"
        fields = "".join(f" {self.ct(t)} c_{n};" for n, t in caps)
        threads = self.ck.uses_threads
        copy_field = " nls_fn *(*copy)(void *, nls_fn *);" if threads else ""
        self.extra_protos.append(
            f"typedef struct {env} {{ long rc; void *code; void (*drop)(nls_fn *);{copy_field}{fields} }} {env};"
        )
        rt = self.ct(lf.ret_type)
        params = ", ".join(
            ["nls_fn *nls_self"] + [f"{self.ct(pt)} u_{pn}" for (pn, _), pt in zip(lf.params, lf.param_types)]
        )
        self.extra_protos.append(f"static {rt} {k}({params});")
        counted = [(n, t) for n, t in caps if self.rc(t)]
        if counted:
            self.extra_protos.append(
                f"static void drop_{env}(nls_fn *f) {{ {env} *e = ({env} *)f;"
                + "".join(f" {self.release(t, 'e->c_' + n)}" for n, t in counted)
                + " }"
            )
        # the body, generated as a function of its own
        saved = (self.fn, self.lines, self.ind, self.scopes, self.temps, self.map_loops)
        self.fn, self.lines, self.ind, self.scopes, self.temps = lf, [], 1, [{"vars": [], "loop": False}], []
        self.map_loops = []
        if self.ck.uses_tasks:
            self.w(f"NLS_STACK_CHECK({e.line});")
        for n, t in caps:  # borrowed from the closure while it runs
            self.w(f"{self.ct(t)} u_{n} = (({env} *)nls_self)->c_{n};")
        self.block(lf.body)
        body = self.lines
        self.fn, self.lines, self.ind, self.scopes, self.temps, self.map_loops = saved
        self.extra_bodies.append(f"static {rt} {k}({params}) {{\n" + "\n".join(body) + "\n}")
        if not caps:  # nothing captured: one static value, no allocation
            self.extra_protos.append(f"static {env} obj_{k} = {{-1, (void *){k}, NULL}};")
            return f"((nls_fn *)&obj_{k})", False
        if threads:  # the copy made when the closure goes to another thread, with everything it captured
            self.extra_protos.append(f"static nls_fn *copy_{env}(void *cxv, nls_fn *f);")
            self.extra_bodies.append(
                f"static nls_fn *copy_{env}(void *cxv, nls_fn *f) {{ nls_sendcx *cx = (nls_sendcx *)cxv; "
                f"{env} *e = ({env} *)f, *n = ({env} *)nls_alloc(sizeof({env})); "
                "n->rc = 1; n->code = e->code; n->drop = e->drop; n->copy = e->copy; "
                "if (f->rc > 1) nls_cx_put(cx, f, n);"
                + "".join(f" n->c_{n} = {self.send(t, 'cx', f'e->c_{n}')};" for n, t in caps)
                + " return (nls_fn *)n; }"
            )
        v = self.tmp("clo")
        self.w(f"{env} *{v} = ({env} *)nls_alloc(sizeof({env}));")
        self.w(f"{v}->rc = 1; {v}->code = (void *){k}; {v}->drop = {f'drop_{env}' if counted else 'NULL'};")
        if threads:
            self.w(f"{v}->copy = copy_{env};")
        for n, t in caps:
            src = "(*u_self)" if n == "self" and self.fn.self_mode == "var" else f"u_{n}"
            self.w(f"{v}->c_{n} = {self.retain(t, src) if self.rc(t) else src};")
        return self.owned(e.ty, f"(nls_fn *){v}")

    def hold(self, t, code) -> str:
        """code as a name that can be read more than once (a borrowed copy; nothing is retained)."""
        if is_simple(code):
            return code
        v = self.tmp("h")
        self.w(f"{self.ct(t)} {v} = {code};")
        return v

    def payload(self, t, code) -> tuple:
        return self.owned(t, self.retain(t, code)) if self.rc(t) else self.value(t, code)

    def try_(self, e: Try) -> tuple:
        """v? : the Some/Ok payload, or return None/Err(e) from the function, releasing everything held."""
        t, rt = e.a.ty, e.ret
        res = self.expr(e.a)
        # A fresh Option or Result (a call's result, say) is taken apart instead of copied: the payload or the
        # error moves out of it, so nothing is retained here and nothing is released at the end of the statement.
        stolen = res[1] and self.rc(t)
        sv = self.move(t, res) if stolen else self.hold(t, res[0])
        targs = self.ck.inst[t[1]][1]
        self.w(f"if ({sv}.tag == 1) {{")
        self.ind += 1
        rv = self.tmp("ret")
        if len(targs) == 1:  # Option: None
            self.w(f"{self.ct(rt)} {rv} = ({self.ct(rt)}){{.tag = 1}};")
        else:  # Result: the same Err, retained for the caller
            et = targs[1]
            err = f"{sv}.u.v1.a0"
            self.w(
                f"{self.ct(rt)} {rv} = ({self.ct(rt)}){{.tag = 1, .u.v1.a0 = "
                f"{self.retain(et, err) if self.rc(et) and not stolen else err}}};"
            )
        for frame in reversed(self.temps):
            for v, vt in reversed(frame):
                self.w(self.release(vt, v))
        for sc in reversed(self.scopes):
            self.release_scope(sc)
        self.w(f"return {rv};")
        self.ind -= 1
        self.w("}")
        if stolen:
            return self.owned(e.ty, f"{sv}.u.v0.a0") if self.rc(e.ty) else self.value(e.ty, f"{sv}.u.v0.a0")
        return self.payload(e.ty, f"{sv}.u.v0.a0")

    def option_method(self, e: Method) -> tuple:
        t = e.obj.ty
        o = self.hold(t, self.expr(e.obj)[0])
        targs = self.ck.inst[t[1]][1]
        n = e.name
        if n in ("is_some", "is_ok"):
            return f"({o}.tag == 0)", False
        if n in ("is_none", "is_err"):
            return f"({o}.tag == 1)", False
        if n == "unwrap_or":
            d, _ = self.expr(e.args[0])
            vt = targs[0]
            slot = f"{o}.u.v0.a0"
            if self.rc(vt):
                return self.owned(vt, f"{o}.tag == 0 ? {self.retain(vt, slot)} : {self.retain(vt, d)}")
            return self.value(vt, f"{o}.tag == 0 ? {slot} : {d}")
        want_tag = 1 if n == "unwrap_err" else 0
        msg = self.expr(e.args[0])[0] if n == "expect" else None
        self.w(f"if ({o}.tag != {want_tag}) {{")
        self.ind += 1
        if len(targs) == 1:  # Option
            text = f"{msg}->data" if msg else '"unwrap on None"'
            self.w(f"nls_panic({e.line}, {text});")
        else:
            other = f"{o}.u.v{1 - want_tag}.a0"
            shown = self.repr(targs[1 - want_tag], other)
            label = "Ok" if want_tag else "Err"
            self.w("nls_sb b = {0};")
            if msg:
                self.w(f'nls_sb_take(&b, nls_str_retain({msg})); nls_sb_cstr(&b, ": ");')
            else:
                self.w(f'nls_sb_cstr(&b, "{n} on {label}(");')
            self.w(f"nls_sb_take(&b, {shown});")
            if not msg:
                self.w('nls_sb_cstr(&b, ")");')
            self.w(f"nls_str *m = nls_sb_done(&b); nls_panic({e.line}, m->data);")
        self.ind -= 1
        self.w("}")
        return self.payload(e.ty, f"{o}.u.v{want_tag}.a0")

    def method(self, e: Method) -> tuple:
        if getattr(e, "tensor_op", None) is not None or getattr(e, "tensor_static", None):
            return tensors.gen_method(self, e)
        if getattr(e, "builtin", None):
            return self.option_method(e)
        if getattr(e, "func", None) is not None:
            return self.user_method(e)
        if getattr(e, "bytes_static", False):
            return self.bytes_method(e, None)
        o, _ = self.expr(e.obj)
        if e.obj.ty == "bytes" and e.name not in ("eq", "cmp"):
            return self.bytes_method(e, o)
        ot, t = e.obj.ty, e.ty
        if is_handle(ot):
            return self.handle_method(e, o, ot, t)
        if is_map(ot):
            kt, vt = ot[1], ot[2]
            if e.name in ("has", "remove", "get"):
                k, _ = self.expr(e.args[0])
                key = self.key(kt, k)
                if e.name == "has":
                    return f"(nls_map_find({o}, {key}) >= 0)", False
                if e.name == "remove":
                    return self.value("bool", f"nls_map_remove({o}, {key})")
                d, _ = self.expr(e.args[1])
                ix = self.tmp("ix")
                self.w(f"long {ix} = nls_map_find({o}, {key});")
                slot = f"(*({self.ct(vt)} *)({o}->vals + {ix} * {o}->vsz))"
                if self.rc(vt):
                    return self.owned(vt, f"{ix} >= 0 ? {self.retain(vt, slot)} : {self.retain(vt, d)}")
                return self.value(vt, f"{ix} >= 0 ? {slot} : {d}")
            if e.name == "keys":
                return self.owned(t, f"nls_map_keys({o}, {dict(int=0, str=1, bool=2)[kt]})")
            if e.name == "values":
                dup = f"nls_dupv_{tag(vt)}" if self.rc(vt) else "NULL"
                return self.owned(t, f"nls_map_values({o}, {dup})")
            if e.name == "len":
                return f"((int64_t){o}->len)", False
            if e.name == "clear":
                self.w(f"nls_map_clear({o});")
                return "", False
        if is_list(ot):
            el = ot[1]
            if e.name == "push":
                item = self.move(el, self.expr(e.args[0]))
                tv = self.tmp("e")
                self.w(f"{{ {self.ct(el)} {tv} = {item}; nls_list_push_t({o}, &{tv}, sizeof({self.ct(el)})); }}")
                return "", False
            if e.name == "pop":
                v = self.tmp()
                self.w(f"{self.ct(el)} {v}; nls_list_pop({o}, &{v}, {e.line});")
                if self.rc(el):
                    self.temps[-1].append((v, el))
                    return v, True
                return v, False
            if e.name == "len":
                return f"((int64_t){o}->len)", False
            if e.name == "clear":
                self.w(f"nls_list_clear({o});")
                return "", False
        args = [self.expr(a)[0] for a in e.args]
        if e.name in ("eq", "cmp") and ot in (
            "int",
            "float",
            "bool",
            "str",
            "bytes",
        ):  # the built-in Eq and Ord methods
            if ot in ("str", "bytes"):
                return (f"nls_{ot}_eq({o}, {args[0]})" if e.name == "eq" else f"nls_{ot}_cmp({o}, {args[0]})"), False
            if e.name == "eq":
                return f"({o} == {args[0]})", False
            return f"nls_cmp_{'i' if ot == 'int' else 'f'}({o}, {args[0]})", False
        if e.name == "len":
            return f"((int64_t){o}->len)", False
        if e.name == "contains":
            return f"nls_str_contains({o}, {args[0]})", False
        if e.name == "starts_with":
            return f"nls_str_starts({o}, {args[0]})", False
        if e.name == "ends_with":
            return f"nls_str_ends({o}, {args[0]})", False
        if e.name == "split":
            return self.owned(t, f"nls_str_split({o}, {args[0]}, {e.line})")
        if e.name == "trim":
            return self.owned("str", f"nls_str_trim({o})")
        if e.name in ("upper", "lower"):
            return self.owned("str", f"nls_str_case({o}, {1 if e.name == 'upper' else 0})")
        if e.name == "replace":
            return self.owned("str", f"nls_str_replace({o}, {args[0]}, {args[1]}, {e.line})")
        if e.name == "find":
            ix = self.tmp("ix")
            self.w(f"long {ix} = nls_find({o}, {args[0]}, 0);")
            return self.value(t, f"({self.ct(t)}){{.tag = {ix} >= 0 ? 0 : 1, .u.v0.a0 = {ix}}}")
        if e.name == "slice":
            return self.owned("str", f"nls_str_slice({o}, {args[0]}, {args[1]}, {e.line})")
        if e.name == "chars":
            return self.owned(t, f"nls_str_chars({o})")
        if e.name == "bytes":
            return self.owned(t, f"nls_str_bytes({o})")
        raise AssertionError(e.name)

    def bytes_method(self, e: Method, o) -> tuple:
        """The built-in methods of bytes, and bytes.zeros, bytes.with_capacity and bytes.from_hex (o is None)."""
        args = [self.expr(a)[0] for a in e.args]
        n, t, ln = e.name, e.ty, e.line
        if o is None:
            if n == "from_hex":
                p = self.tmp("hx")
                self.w(f"nls_bytes *{p} = nls_bytes_from_hex({args[0]});")
                return self.owned(t, f"({self.ct(t)}){{.tag = {p} ? 0 : 1, .u.v0.a0 = {p}}}")
            return self.owned("bytes", f"nls_bytes_{n}({args[0]}, {ln})")
        if n == "len":
            return f"((int64_t){o}->len)", False
        if n in ("push", "fill", "resize", "remove_front"):
            self.w(f"nls_bytes_{n}({o}, {args[0]}, {ln});")
            return "", False
        if n == "pop":
            return self.value("int", f"nls_bytes_pop({o}, {ln})")
        if n == "clear":
            self.w(f"{o}->len = 0;")
            return "", False
        if n in ("extend", "extend_str"):
            self.w(f"nls_bytes_{n}({o}, {args[0]});")
            return "", False
        if n == "copy_from":
            self.w(f"nls_bytes_copy_from({o}, {args[0]}, {args[1]}, {ln});")
            return "", False
        if n == "slice":
            return self.owned("bytes", f"nls_bytes_slice({o}, {args[0]}, {args[1]}, {ln})")
        if n == "copy":
            return self.owned("bytes", f"nls_bytes_make({o}->data, {o}->len)")
        if n in ("find", "find_byte"):
            ix = self.tmp("ix")
            self.w(f"long {ix} = nls_bytes_{n}({o}, {args[0]});")
            return self.value(t, f"({self.ct(t)}){{.tag = {ix} >= 0 ? 0 : 1, .u.v0.a0 = {ix}}}")
        if n in ("starts_with", "ends_with"):
            return self.value("bool", f"nls_bytes_{'starts' if n == 'starts_with' else 'ends'}({o}, {args[0]})")
        if n == "ct_eq":
            return self.value("bool", f"nls_bytes_ct_eq({o}, {args[0]})")
        if n == "hex":
            return self.owned("str", f"nls_bytes_hex({o})")
        if n == "to_list":
            return self.owned(t, f"nls_bytes_to_list({o})")
        if n == "to_str":
            p = self.tmp("us")
            self.w(f"nls_str *{p} = nls_bytes_to_str({o});")
            return self.owned(t, f"({self.ct(t)}){{.tag = {p} ? 0 : 1, .u.v0.a0 = {p}}}")
        if n in ("uint_be", "uint_le"):
            return self.value("int", f"nls_bytes_uint({o}, {args[0]}, {args[1]}, {int(n.endswith('be'))}, {ln})")
        if n in ("put_uint_be", "put_uint_le"):
            big = int(n.endswith("be"))
            self.w(f"nls_bytes_put_uint({o}, {args[0]}, {args[1]}, {args[2]}, {big}, {ln});")
            return "", False
        if n in ("push_uint_be", "push_uint_le"):
            self.w(f"nls_bytes_push_uint({o}, {args[0]}, {args[1]}, {int(n.endswith('be'))}, {ln});")
            return "", False
        raise AssertionError(n)

    # statements -----------------------------------------------------------------------------------------------------
    def declare(self, name: str, t):
        self.scopes[-1]["vars"].append((f"u_{name}", t))

    def release_scope(self, sc):
        for v, t in reversed(sc["vars"]):
            if t == "mapiter":
                self.w(f"nls_map_iter_done(&{v});")
            elif self.rc(t):
                self.w(self.release(t, v))

    def for_map(self, s: ForEach):
        """for k in m: walks the map's entries in place (nls_map_iter), with the snapshot behaviour the language
        promises. Inside the loop, m[k] with this loop's own map variable and key reads the current entry directly,
        unless the body could make either name mean something else."""
        el = s.seq.ty[1]
        it = self.tmp("it")
        self.w(f"nls_map *{it} = {self.move(s.seq.ty, self.expr(s.seq))};")  # the loop keeps the map alive
        itr = self.tmp("itr")
        self.w(f"nls_map_iter {itr}; nls_map_iter_begin(&{itr}, {it});")
        self.scopes.append({"vars": [(it, s.seq.ty), (itr, "mapiter")], "loop": False})
        kk = self.tmp("key")
        self.w(f"for (nls_key {kk}; nls_map_iter_next(&{itr}, &{kk});) {{")
        self.ind += 1
        item = {"str": f"{kk}.s", "bool": f"({kk}.i != 0)"}.get(el, f"{kk}.i")
        self.w(f"{self.ct(el)} u_{s.var} = {self.retain(el, item) if self.rc(el) else item};")
        fast = isinstance(s.seq, Name) and not ({s.seq.id, s.var} & bound_names(s.body))
        if fast:
            self.map_loops.append((s.seq.id, s.var, it, itr))
        self.block(s.body, loop=True, pre_vars=[(f"u_{s.var}", el)])
        if fast:
            self.map_loops.pop()
        self.ind -= 1
        self.w("}")
        self.release_scope(self.scopes.pop())

    def map_loop_of(self, e: Index):
        """(map, iterator) C names when e is m[k] for the innermost loop running over m with key k."""
        if not (isinstance(e.obj, Name) and isinstance(e.idx, Name)):
            return None
        for m, k, it, itr in reversed(self.map_loops):
            if e.obj.id == m and e.idx.id == k:
                return it, itr
            if e.obj.id == m or e.idx.id in (m, k):
                return None
        return None

    def block(self, body, loop=False, pre_vars=()):
        self.scopes.append({"vars": list(pre_vars), "loop": loop})
        for s in body:
            self.stmt(s)
        self.release_scope(self.scopes.pop())

    def stmt(self, s):
        self.begin()
        if isinstance(s, Let):
            v = self.move(s.ty, self.expr(s.value))
            self.w(f"{self.ct(s.ty)} u_{s.name} = {v};")
            self.declare(s.name, s.ty)
        elif isinstance(s, Assign):
            self.assign(s)
        elif isinstance(s, ExprStmt):
            self.expr(s.expr)
        elif isinstance(s, If):
            c, _ = self.expr(s.cond)
            cv = self.tmp("c")
            self.w(f"bool {cv} = {c};")
            self.end()
            self.begin()
            self.w(f"if ({cv}) {{")
            self.ind += 1
            self.block(s.then)
            self.ind -= 1
            if s.other:
                self.w("} else {")
                self.ind += 1
                self.block(s.other)
                self.ind -= 1
            self.w("}")
        elif isinstance(s, While):
            self.w("for (;;) {")
            self.ind += 1
            self.begin()
            c, _ = self.expr(s.cond)
            cv = self.tmp("c")
            self.w(f"bool {cv} = {c};")
            self.end()
            self.w(f"if (!{cv}) break;")
            self.block(s.body, loop=True)
            self.ind -= 1
            self.w("}")
        elif isinstance(s, ForRange):
            lo, _ = self.expr(s.lo)
            hi, _ = self.expr(s.hi)
            hv = self.tmp("hi")
            self.w(f"int64_t {hv} = {hi};")
            self.w(f"for (int64_t u_{s.var} = {lo}; u_{s.var} < {hv}; u_{s.var}++) {{")
            self.ind += 1
            self.block(s.body, loop=True, pre_vars=[(f"u_{s.var}", "int")])
            self.ind -= 1
            self.w("}")
        elif isinstance(s, Match):
            self.match(s)
        elif isinstance(s, ForEach) and s.seq.ty == "bytes":
            seq = self.move("bytes", self.expr(s.seq))
            it = self.tmp("it")
            self.w(f"nls_bytes *{it} = {seq};")  # the loop keeps the bytes alive
            self.scopes.append({"vars": [(it, "bytes")], "loop": False})
            k = self.tmp("k")
            self.w(f"for (long {k} = 0; {k} < {it}->len; {k}++) {{")
            self.ind += 1
            self.w(f"int64_t u_{s.var} = {it}->data[{k}];")
            self.block(s.body, loop=True, pre_vars=[(f"u_{s.var}", "int")])
            self.ind -= 1
            self.w("}")
            self.release_scope(self.scopes.pop())
        elif isinstance(s, ForEach) and is_map(s.seq.ty):
            self.for_map(s)
        elif isinstance(s, ForEach) and s.seq.ty[0] == "chan":
            el = s.seq.ty[1]
            seq = self.move(s.seq.ty, self.expr(s.seq))
            it = self.tmp("it")
            self.w(f"nls_chan *{it} = {seq};")  # the loop keeps the channel alive
            self.scopes.append({"vars": [(it, s.seq.ty)], "loop": False})
            self.w("for (;;) {")
            self.ind += 1
            self.w(f"{self.ct(el)} u_{s.var}; if (!nls_chan_recv({it}, &u_{s.var}, 1)) break;")
            self.block(s.body, loop=True, pre_vars=[(f"u_{s.var}", el)])
            self.ind -= 1
            self.w("}")
            self.release_scope(self.scopes.pop())
        elif isinstance(s, ForEach):
            el = s.seq.ty[1]
            seq = self.move(s.seq.ty, self.expr(s.seq))
            seq_ty = s.seq.ty
            it = self.tmp("it")
            self.w(f"nls_list *{it} = {seq};")  # the loop keeps the list alive
            self.scopes.append({"vars": [(it, seq_ty)], "loop": False})
            k = self.tmp("k")
            self.w(f"for (long {k} = 0; {k} < {it}->len; {k}++) {{")
            self.ind += 1
            item = f"(*({self.ct(el)} *)({it}->data + {k} * (long)sizeof({self.ct(el)})))"
            self.w(f"{self.ct(el)} u_{s.var} = {self.retain(el, item) if self.rc(el) else item};")
            self.block(s.body, loop=True, pre_vars=[(f"u_{s.var}", el)])
            self.ind -= 1
            self.w("}")
            self.release_scope(self.scopes.pop())
        elif isinstance(s, Return):
            rt = self.fn.ret_type
            if s.value is not None:
                v = self.move(rt, self.expr(s.value))
                rv = self.tmp("ret")
                self.w(f"{self.ct(rt)} {rv} = {v};")
            self.end()
            self.begin()
            for sc in reversed(self.scopes):
                self.release_scope(sc)
            if self.fn.name == "main" and not self.fn.owner:
                self.w(f"return {'(int)' + rv if s.value is not None else '0'};")
            else:
                self.w(f"return {rv};" if s.value is not None else "return;")
        elif isinstance(s, (Break, Continue)):
            self.end()
            self.begin()
            for sc in reversed(self.scopes):
                self.release_scope(sc)
                if sc["loop"]:
                    break
            self.w("break;" if isinstance(s, Break) else "continue;")
        else:
            raise AssertionError(type(s).__name__)
        self.end()

    def match(self, s: Match):
        st = s.subject.ty
        sv = self.tmp("m")
        # The match owns its subject, so a return, break or continue inside an arm releases it with the arm's
        # scopes, and the temporaries that built it are released before any arm runs.
        self.w(f"{self.ct(st)} {sv} = {self.move(st, self.expr(s.subject))};")
        self.end()
        self.begin()
        self.scopes.append({"vars": [(sv, st)], "loop": False})
        first = True
        for pat, body in s.arms:
            if isinstance(pat, PWild):
                cond = None
            elif isinstance(pat, PVariant):
                k = list(self.ck.enums[st[1]]).index(pat.name)
                cond = f"{sv}.tag == {k}"
            else:
                lit, _ = self.expr(pat.lit)
                cond = f"nls_str_eq({sv}, {lit})" if st == "str" else f"{sv} == {lit}"
            if cond is None:
                self.w("{" if first else "} else {")
            else:
                self.w(f"if ({cond}) {{" if first else f"}} else if ({cond}) {{")
            first = False
            self.ind += 1
            pre = []
            if isinstance(pat, PVariant):
                payload = self.ck.enums[st[1]][pat.name]
                for j, (b, bt) in enumerate(zip(pat.binds, payload)):
                    if b == "_":
                        continue
                    src = f"{sv}.u.v{k}.a{j}"
                    self.w(f"{self.ct(bt)} u_{b} = {self.retain(bt, src) if self.rc(bt) else src};")
                    pre.append((f"u_{b}", bt))
            self.block(body, pre_vars=pre)
            self.ind -= 1
        self.w("}")
        self.release_scope(self.scopes.pop())

    def place(self, t) -> str:
        if isinstance(t, Name):
            if t.id == "self" and self.fn.self_mode == "var":
                return "(*u_self)"
            return f"u_{t.id}"
        if isinstance(t, Field):
            if isinstance(t.obj, (Name, Field, Index)):
                return f"{self.place(t.obj)}.f_{t.name}"
            raise AssertionError("field of a temporary")
        if isinstance(t, Index):
            o, _ = self.expr(t.obj)
            i, _ = self.expr(t.idx)
            if is_map(t.obj.ty):
                return f"(*({self.ct(t.ty)} *)nls_map_at({o}, {self.key(t.obj.ty[1], i)}, {t.line}))"
            return f"(*({self.ct(t.ty)} *)nls_list_at_t({o}, {i}, {t.line}, sizeof({self.ct(t.ty)})))"
        raise AssertionError(type(t).__name__)

    def assign(self, s: Assign):
        tt = s.target.ty
        if isinstance(s.target, Index) and s.target.obj.ty == "bytes":  # b[i] = v and b[i] += v
            v, _ = self.expr(s.value)
            held = self.tmp("v")
            self.w(f"int64_t {held} = {v};")
            o, _ = self.expr(s.target.obj)
            i, _ = self.expr(s.target.idx)
            if s.op != "=":
                held = int_op(s.op[:-1], f"nls_bytes_at({o}, {i}, {s.line})", held, s.line, s.value)
            self.w(f"nls_bytes_set({o}, {i}, {held}, {s.line});")
            return
        if isinstance(s.target, Index) and is_map(s.target.obj.ty) and s.op == "=":  # insert or replace
            m, _ = self.expr(s.target.obj)
            k, _ = self.expr(s.target.idx)
            nv = self.move(tt, self.expr(s.value))
            tv = self.tmp("e")
            self.w(f"{{ {self.ct(tt)} {tv} = {nv}; nls_map_set({m}, {self.key(s.target.obj.ty[1], k)}, &{tv}); }}")
            return
        parts = append_parts(s) if tt == "str" else None
        if parts is not None:  # s += a + b and s = s + a + b: append each piece to s, in place when s is not shared
            held = []
            for part in parts:
                b, _ = self.expr(part)
                if not is_simple(b):
                    v = self.tmp("v")
                    self.w(f"nls_str *{v} = {b};")
                    b = v
                held.append(b)
            p = self.tmp("p")
            self.w(f"nls_str **{p} = &{self.place(s.target)};")
            for b in held:
                self.w(f"nls_str_append({p}, {b});")
            return
        # The right side runs first: it may grow the list or map the target lives in, so the pointer to the
        # target is taken only once nothing else can run.
        if s.op == "=":
            nv = self.move(tt, self.expr(s.value))
            if self.rc(tt) or not is_simple(nv):
                held = self.tmp("v")
                self.w(f"{self.ct(tt)} {held} = {nv};")
                nv = held
        else:
            b, _ = self.expr(s.value)
            if not is_simple(b):
                held = self.tmp("v")
                self.w(f"{self.ct(s.value.ty)} {held} = {b};")
                b = held
        p = self.tmp("p")
        self.w(f"{self.ct(tt)} *{p} = &{self.place(s.target)};")
        if s.op != "=":
            op = s.op[:-1]
            if tt == "str":
                nv = self.move("str", self.owned("str", f"nls_str_concat(*{p}, {b})"))
            elif tt == "int":
                nv = int_op(op, f"*{p}", b, s.line, s.value)
            elif tensors.is_tensor(tt):
                nv = self.move(tt, tensors.gen_binop(self, op, f"*{p}", tt, b, s.value.ty, tt, s.line))
            else:
                nv = f"fmod(*{p}, {b})" if op == "%" else f"(*{p} {op} {b})"
        if self.rc(tt):
            nvv = self.tmp("nv")
            self.w(f"{self.ct(tt)} {nvv} = {nv};")
            self.w(self.release(tt, f"*{p}"))
            self.w(f"*{p} = {nvv};")
        else:
            self.w(f"*{p} = {nv};")

    def func(self, f: Func) -> list[str]:
        self.fn, self.lines, self.ind = f, [], 1
        self.map_loops = []
        self.scopes = [{"vars": [], "loop": False}]  # parameters are borrowed: never released here
        if self.ck.uses_tasks:  # room on a task's stack (see nls_task.h)
            self.w(f"NLS_STACK_CHECK({f.line});")
        self.block(f.body)
        self.scopes.pop()
        if f.name == "main" and not f.owner:
            self.w("return 0;")
        return self.lines

    def signature(self, f: Func) -> str:
        params = [f"{self.ct(pt)} u_{pn}" for (pn, _), pt in zip(f.params, f.param_types)]
        if f.self_mode == "let":
            params.insert(0, f"{self.ct(f.self_type)} u_self")
        elif f.self_mode == "var":
            params.insert(0, f"{self.ct(f.self_type)} *u_self")
        rt = "int" if (f.name == "main" and not f.owner) else self.ct(f.ret_type)
        name = f"m_{cid(f.owner)}_{cid(f.name)}" if f.owner else f"f_{cid(f.name)}"
        return f"static {rt} {name}({', '.join(params) or 'void'})"

    # whole program --------------------------------------------------------------------------------------------------
    def program(self) -> str:
        ck = self.ck
        files = ", ".join(
            '"'
            + "".join(f"\\{c:03o}" if (c < 32 or c > 126 or c in (34, 63, 92)) else chr(c) for c in f.encode())
            + '"'
            for f in FILES
        )
        out = [f"static const char *nls_files[] = {{{files}}};", open(RUNTIME, encoding="utf-8").read()]
        if ck.uses_threads:
            out.insert(0, "#define NLS_THREADS 1")
        if ck.uses_tasks:
            out.insert(0, "#define NLS_TASKS 1")
        if ck.externs:
            out.append(open(RUNTIME_SYS, encoding="utf-8").read())
        if any(f.name.startswith("nls_crypto_") for f in ck.externs):
            out.append(open(RUNTIME_CRYPTO, encoding="utf-8").read())
        uses_data = any(f.name.startswith("nls_data_") for f in ck.externs)
        uses_kernels = any(f.name.startswith("nls_kernels_") for f in ck.externs)
        uses_dist = uses_kernels or any(f.name.startswith("nls_dist_") for f in ck.externs)
        if ck.uses_threads:
            out.append(open(RUNTIME_THREAD, encoding="utf-8").read())
        if ck.uses_tensors or uses_data or uses_dist:  # std.data hands out batches as tensors
            out.append(open(RUNTIME_TENSOR, encoding="utf-8").read())
        if uses_dist:
            out.append(open(RUNTIME_DIST_PLUGIN, encoding="utf-8").read())
            out.append(open(RUNTIME_DIST, encoding="utf-8").read())
        if uses_kernels:
            out.append(open(RUNTIME_KERNELS, encoding="utf-8").read())
        if uses_data:
            out.append(open(RUNTIME_DATA, encoding="utf-8").read())
        if ck.uses_tasks:
            out.append(open(RUNTIME_TASK, encoding="utf-8").read())
        for f in ck.externs:  # C functions from outside the runtime
            if not f.name.startswith("nls_"):
                ps = ", ".join(self.ct(t) for t in f.param_types) or "void"
                out.append(f"{self.ct(f.ret_type)} {f.name}({ps});")
        out.append("/* -- program -- */")
        order, seen = [], set()

        def visit(name):  # value types used inside others come first
            if name in seen:
                return
            seen.add(name)
            for ft in ck._children(name):
                if is_struct(ft) or is_enum(ft):
                    visit(ft[1])
            order.append(name)

        for name in list(ck.structs) + list(ck.enums):
            visit(name)
        for name in order:
            if name in ck.structs:
                fields = "".join(f" {self.ct(ft)} f_{fn};" for fn, ft in ck.structs[name].items())
                out.append(f"typedef struct S_{cid(name)} {{{fields or ' char nls_empty;'} }} S_{cid(name)};")
            else:
                arms = []
                for k, ts in enumerate(ck.enums[name].values()):
                    if ts:
                        arms.append(f" struct {{{''.join(f' {self.ct(t)} a{j};' for j, t in enumerate(ts))} }} v{k};")
                out.append(
                    f"typedef struct E_{cid(name)} {{ int tag; union {{{''.join(arms)} char nls_none; }} u; }} "
                    f"E_{cid(name)};"
                )
        protos = []
        for name in order:
            st = ("struct", name) if name in ck.structs else ("enum", name)
            c, tg = self.ct(st), tag(st)
            protos.append(f"static nls_str *repr_{tg}({c} x);")
            if self.rc(st):
                protos.append(f"static void drop_{tg}({c} *p);")
                protos.append(f"static {c} copy_{tg}({c} x);")
                protos.append(f"static void nls_dropv_{tg}(void *p) {{ drop_{tg}(({c} *)p); }}")
        for mt in sorted(ck.map_types, key=tag):
            protos.append(f"static nls_str *repr_{tag(mt)}(nls_map *m);")
        dups = {mt[2] for mt in ck.map_types if self.rc(mt[2])}
        for vt in sorted(dups, key=tag):
            protos.append(
                f"static void nls_dupv_{tag(vt)}(void *p) {{ {self.ct(vt)} *q = ({self.ct(vt)} *)p; "
                f"*q = {self.retain(vt, '*q')}; }}"
            )
        for lt in sorted(ck.list_types, key=tag):
            protos.append(f"static nls_str *repr_{tag(lt)}(nls_list *l);")
        for f in ck.all_funcs:
            protos.append(self.signature(f) + ";")
        helpers = []
        for name in order:
            if name in ck.enums:
                helpers += self.enum_helpers(name)
                continue
            st, fields = ("struct", name), ck.structs[name]
            c, tg, shown = self.ct(st), tag(st), name.split("<")[0].rsplit(".", 1)[-1]
            if self.rc(st):
                helpers.append(
                    f"static void drop_{tg}({c} *p) {{"
                    + "".join(f" {self.release(ft, f'p->f_{fn}')}" for fn, ft in fields.items() if self.rc(ft))
                    + " }"
                )
                helpers.append(
                    f"static {c} copy_{tg}({c} x) {{"
                    + "".join(
                        f" x.f_{fn} = {self.retain(ft, f'x.f_{fn}')};" for fn, ft in fields.items() if self.rc(ft)
                    )
                    + " return x; }"
                )
            body = [f'nls_sb b = {{0}}; nls_sb_cstr(&b, "{shown} {{");']
            for k, (fn, ft) in enumerate(fields.items()):
                body.append(
                    f'nls_sb_cstr(&b, "{"," if k else ""} {fn}: "); nls_sb_take(&b, {self.repr(ft, "x.f_" + fn)});'
                )
            body.append('nls_sb_cstr(&b, " }"); return nls_sb_done(&b);')
            helpers.append(f"static nls_str *repr_{tg}({c} x) {{ " + " ".join(body) + " }")
        for lt in sorted(ck.list_types, key=tag):
            el = lt[1]
            helpers.append(
                f'static nls_str *repr_{tag(lt)}(nls_list *l) {{ nls_sb b = {{0}}; nls_sb_cstr(&b, "["); '
                f'for (long i = 0; i < l->len; i++) {{ if (i) nls_sb_cstr(&b, ", "); '
                f"nls_sb_take(&b, {self.repr(el, f'(*({self.ct(el)} *)(l->data + i * l->esz))')}); }} "
                f'nls_sb_cstr(&b, "]"); return nls_sb_done(&b); }}'
            )
        for mt in sorted(ck.map_types, key=tag):
            kt, vt = mt[1], mt[2]
            kx = "m->keys[e].s" if kt == "str" else ("(m->keys[e].i != 0)" if kt == "bool" else "m->keys[e].i")
            vx = f"(*({self.ct(vt)} *)(m->vals + e * m->vsz))"
            helpers.append(
                f'static nls_str *repr_{tag(mt)}(nls_map *m) {{ nls_sb b = {{0}}; nls_sb_cstr(&b, "{{"); int first = 1; '
                f'for (long e = 0; e < m->n; e++) {{ if (!m->live[e]) continue; if (!first) nls_sb_cstr(&b, ", "); '
                f'first = 0; nls_sb_take(&b, {self.repr(kt, kx)}); nls_sb_cstr(&b, ": "); '
                f'nls_sb_take(&b, {self.repr(vt, vx)}); }} nls_sb_cstr(&b, "}}"); return nls_sb_done(&b); }}'
            )
        bodies = []
        for f in ck.all_funcs:
            bodies.append(self.signature(f) + " {")
            bodies += self.func(f)
            bodies.append("}")
        lits = []
        for s, name in self.lits.items():
            b = s.encode("utf-8")
            esc = "".join(f"\\{c:03o}" if (c < 32 or c > 126 or c in (34, 63, 92)) else chr(c) for c in b)
            lits.append(
                f"static struct {{ long rc; long len; uint64_t hash; char data[{len(b) + 1}]; }} {name} = "
                f'{{-1, {len(b)}, {str_hash(b)}ULL, "{esc}"}};'
            )
        main = [
            "int main(int argc, char **argv) {",
            "    nls_argc = argc; nls_argv = argv;",
            "    nls_stack_watch();",
            "    int code = f_main();",
            *(["    nls_tasks_drain();"] if ck.uses_tasks else []),
            "    nls_run_at_exit();",
            "    fflush(stdout);",
            "    return code;",
            "}",
        ]
        send_protos, send_defs = self.thread_helpers()
        return (
            "\n".join(
                out
                + protos
                + send_protos
                + self.extra_protos
                + lits
                + helpers
                + send_defs
                + bodies
                + self.extra_bodies
                + main
            )
            + "\n"
        )


def _enum_helpers(self, name) -> list:
    vs, st = self.ck.enums[name], ("enum", name)
    c, out = self.ct(st), []
    if self.rc(st):
        drop, copy = [], []
        for k, ts in enumerate(vs.values()):
            rel = "".join(f" {self.release(t, f'p->u.v{k}.a{j}')}" for j, t in enumerate(ts) if self.rc(t))
            ret = "".join(
                f" x.u.v{k}.a{j} = {self.retain(t, f'x.u.v{k}.a{j}')};" for j, t in enumerate(ts) if self.rc(t)
            )
            if rel:
                drop.append(f"case {k}:{rel} break;")
                copy.append(f"case {k}:{ret} break;")
        out.append(f"static void drop_{tag(st)}({c} *p) {{ switch (p->tag) {{ {' '.join(drop)} default: break; }} }}")
        out.append(
            f"static {c} copy_{tag(st)}({c} x) {{ switch (x.tag) {{ {' '.join(copy)} default: break; }} return x; }}"
        )
    cases = []
    for k, (vn, ts) in enumerate(vs.items()):
        base = name.split("<")[0].rsplit(".", 1)[-1]
        parts = [f'nls_sb_cstr(&b, "{vn if base in ("Option", "Result") else base + "." + vn}");']
        if ts:
            parts.append('nls_sb_cstr(&b, "(");')
            for j, t in enumerate(ts):
                if j:
                    parts.append('nls_sb_cstr(&b, ", ");')
                parts.append(f"nls_sb_take(&b, {self.repr(t, f'x.u.v{k}.a{j}')});")
            parts.append('nls_sb_cstr(&b, ")");')
        cases.append(f"case {k}: {' '.join(parts)} break;")
    out.append(
        f"static nls_str *repr_{tag(st)}({c} x) {{ nls_sb b = {{0}}; switch (x.tag) {{ {' '.join(cases)} "
        f"default: break; }} return nls_sb_done(&b); }}"
    )
    return out


Gen.enum_helpers = _enum_helpers


def generate(ck: Checker) -> str:
    return Gen(ck).program()
