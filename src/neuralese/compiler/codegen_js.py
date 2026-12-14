"""JavaScript code generator: the same checked program as codegen.py, written as one JavaScript file for Node.js and,
later, the browser (docs/decisions/0006-front-end-programs.md, stage 1).

The program's behaviour is the native build's: the same output, the same panics with the same lines, the same exit
codes. The representation of each type is described at the top of runtime/nls_core.js. Two rules carry the value
semantics of structs, which JavaScript does not have:

  1. every place that holds a struct (a variable, a field, a list element, a map value, a closure's capture) holds
     its own object: a struct is copied when it is stored, unless the expression made a new one;
  2. a struct read out of a list or map element is copied at once, since another reference to the same list can
     change the element before the read value is used.

Enums are never changed in place (a `var self` method on an enum returns the new value to its caller), so copies of
an enum share one object. Lists, maps and bytes are shared by design, as natively.

Where JavaScript cannot give the native result, the compiler says so instead of producing a different program:
`Unsupported` names the construct (a function of the operating system, for now).
"""

from __future__ import annotations

import json
import os

from .codegen import cid, tag
from .syntax import (
    FILE_STRIDE,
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
from .typecheck import Checker, EnumLit, FuncRef, is_enum, is_fn, is_list, is_map, is_struct, show

RUNTIME_JS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime", "nls_core.js")
INT_MAX = 2**53 - 1
NL = '"\\n"'
EMPTY = '""'
# extern functions the standard library declares that the JavaScript runtime provides
JS_EXTERNS = {
    "nls_str_join",
    "nls_byte_at",
    "nls_json_scan",
    "nls_json_quote",
    "nls_find_from",
    "nls_os_time_ms",
    "nls_os_clock_ns",
    "nls_json_ws",
    "nls_json_int",
    "nls_json_float",
    "nls_json_key",
    "nls_json_put_str",
    "nls_json_put_int",
    "nls_json_put_float",
    "nls_json_put_raw",
    "nls_json_text",
}


# & | ^ << >> >>> on ints (the only type they take): the runtime works on the 64-bit form, as natively
BIT_FN = {"&": "nls_band", "|": "nls_bor", "^": "nls_bxor", "<<": "nls_shl", ">>": "nls_sar", ">>>": "nls_shr"}


def bit_op(op: str, a: str, b: str, line: int) -> str:
    if op in ("&", "|", "^"):
        return f"{BIT_FN[op]}({a}, {b})"
    return f"{BIT_FN[op]}({a}, {b}, {line})"


class Unsupported(Exception):
    """The program uses something the JavaScript target cannot do with the native meaning."""

    def __init__(self, msg: str, line: int = 0):
        from .syntax.source import where

        super().__init__(f"{where(line)}: {msg}" if line else msg)
        self.msg, self.line = msg, line


def js_str(s: str) -> str:
    """A JavaScript literal for a Neuralese string: one code unit per UTF-8 byte."""
    return byte_lit(s.encode("utf-8"))


def byte_lit(b: bytes) -> str:
    out = []
    for c in b:
        if c == 34:
            out.append('\\"')
        elif c == 92:
            out.append("\\\\")
        elif 32 <= c < 127:
            out.append(chr(c))
        else:
            out.append(f"\\x{c:02x}")
    return '"' + "".join(out) + '"'


class JsGen:
    def __init__(self, ck: Checker):
        self.ck = ck
        self.lines: list[str] = []
        self.ind = 1
        self.n = 0
        self.fn: Func | None = None
        self.uses_try = False
        self.owned_names: list[set] = []  # per block: variables whose object no one else holds
        self.reprs: dict = {}  # type tag -> repr function name, made on first use
        self.repr_bodies: list[str] = []

    # helpers ---------------------------------------------------------------------------------------------------------
    def w(self, s: str):
        self.lines.append("  " * self.ind + s)

    def tmp(self, p="t") -> str:
        self.n += 1
        return f"${p}{self.n}"

    def copy(self, t, code: str) -> str:
        return f"cp_{tag(t)}({code})" if is_struct(t) else code

    def move(self, t, res) -> str:
        """The value of an expression, ready to be stored: a borrowed struct is copied."""
        code, own = res
        return code if own or not is_struct(t) else self.copy(t, code)

    def fname(self, f: Func) -> str:
        return f"m_{cid(f.owner)}_{cid(f.name)}" if f.owner else f"f_{cid(f.name)}"

    def is_owned_name(self, name: str) -> bool:
        for sc in reversed(self.owned_names):
            if name in sc:
                return sc[name]
        return False

    def declare(self, name: str, owned: bool):
        self.owned_names[-1][name] = owned

    # repr: how a value shows inside a list, a struct or print ----------------------------------------------------------
    def repr(self, t, x: str) -> str:
        if t == "int":
            return f"String({x})"
        if t == "float":
            return f"nls_float({x})"
        if t == "bool":
            return f'({x} ? "true" : "false")'
        if t == "str":
            return f"nls_quote({x})"
        if t == "bytes":
            return f"nls_bytes_repr({x})"
        if is_fn(t):
            return js_str(f"<{show(t)}>")
        return f"{self.repr_fn(t)}({x})"

    def repr_fn(self, t) -> str:
        tg = tag(t)
        if tg in self.reprs:
            return self.reprs[tg]
        name = f"r_{tg}"
        self.reprs[tg] = name
        if is_list(t):
            body = f"return nls_seq_repr(x, (v) => {self.repr(t[1], 'v')});"
        elif is_map(t):
            body = f"return nls_map_repr(x, (k) => {self.repr(t[1], 'k')}, (v) => {self.repr(t[2], 'v')});"
        elif is_struct(t):
            fields = self.ck.structs[t[1]]
            shown = t[1].split("<")[0].rsplit(".", 1)[-1]
            parts = [js_str(shown + " {")]
            for k, (fn, ft) in enumerate(fields.items()):
                parts.append(js_str(("," if k else "") + f" {fn}: "))
                parts.append(self.repr(ft, f"x.f_{fn}"))
            parts.append(js_str(" }"))
            body = f"return {' + '.join(parts)};"
        else:
            base = t[1].split("<")[0].rsplit(".", 1)[-1]
            cases = []
            for k, (vn, ts) in enumerate(self.ck.enums[t[1]].items()):
                label = vn if base in ("Option", "Result") else f"{base}.{vn}"
                if ts:
                    inner = ' + ", " + '.join(self.repr(pt, f"x.a{j}") for j, pt in enumerate(ts))
                    cases.append(f"case {k}: return {js_str(label + '(')} + {inner} + {js_str(')')};")
                else:
                    cases.append(f"case {k}: return {js_str(label)};")
            body = f'switch (x.tag) {{ {" ".join(cases)} }} return "";'
        self.repr_bodies.append(f"function {name}(x) {{ {body} }}")
        return name

    def tostr(self, t, x: str) -> str:
        return x if t == "str" else self.repr(t, x)

    # expressions -------------------------------------------------------------------------------------------------------
    def expr(self, e) -> tuple:
        """JavaScript code for e, and whether it makes a new value (so storing it needs no copy)."""
        t = e.ty
        if isinstance(e, Lit):
            if e.kind == "str":
                return js_str(e.value), True
            if e.kind == "bytes":
                return f"nls_bytes_make([{', '.join(str(c) for c in e.value)}])", True
            if e.kind == "bool":
                return ("true" if e.value else "false"), True
            if e.kind == "int":
                v = int(e.value)
                return (f"{v}n" if abs(v) > INT_MAX else str(v)), True
            v = float(e.value)
            return (repr(v) if v == v and v not in (float("inf"), float("-inf")) else "NaN"), True
        if isinstance(e, Name):
            return f"u_{e.id}", False
        if isinstance(e, Unary):
            a, _ = self.expr(e.a)
            if e.op == "!":
                return f"(!{a})", True
            if e.op == "~":
                return f"nls_bnot({a})", True
            return (f"nls_neg({a}, {e.line})" if t == "int" else f"(-{a})"), True
        if isinstance(e, Binary):
            return self.binary(e), True
        if isinstance(e, Call):
            return self.call(e)
        if isinstance(e, Method):
            return self.method(e)
        if isinstance(e, Try):
            self.uses_try = True
            return f"nls_q({self.expr(e.a)[0]})", False
        if isinstance(e, Lambda):
            return self.lambda_(e), True
        if isinstance(e, FuncRef):
            return f"f_{cid(e.name)}", True
        if isinstance(e, Invoke):
            f, _ = self.expr(e.f)
            args = [self.expr(a)[0] for a in e.args]
            return f"({f})({', '.join(args)})", True
        if isinstance(e, Field):
            o, _ = self.expr(e.obj)
            code = f"{o}.f_{e.name}"
            if is_struct(t) and self.through_index(e.obj):
                return self.copy(t, code), True
            return code, False
        if isinstance(e, Index):
            o, _ = self.expr(e.obj)
            i, _ = self.expr(e.idx)
            ot = e.obj.ty
            if ot == "bytes":
                return f"nls_bytes_at({o}, {i}, {e.line})", True
            if is_map(ot):
                code = f"nls_map_at({o}, {i}, {e.line})"
            else:
                code = f"nls_at({o}, {i}, {e.line})"
            return (self.copy(t, code), True) if is_struct(t) else (code, False)
        if isinstance(e, ListLit):
            items = [self.move(t[1], self.expr(x)) for x in e.items]
            return f"[{', '.join(items)}]", True
        if isinstance(e, MapLit):
            pairs = [f"[{self.expr(k)[0]}, {self.move(t[2], self.expr(v))}]" for k, v in e.pairs]
            return f"new Map([{', '.join(pairs)}])", True
        if isinstance(e, EnumLit):
            vs = self.ck.enums[e.enum]
            k = list(vs).index(e.variant)
            parts = [f"tag: {k}"] + [
                f"a{j}: {self.move(pt, self.expr(a))}" for j, (a, pt) in enumerate(zip(e.args, vs[e.variant]))
            ]
            return f"{{{', '.join(parts)}}}", True
        if isinstance(e, StructLit):
            return self.struct_lit(e), True
        raise AssertionError(f"no JavaScript for {type(e).__name__}")

    @staticmethod
    def through_index(e) -> bool:
        """Does a field path pass through a list or map element (shared storage)?"""
        while isinstance(e, Field):
            e = e.obj
        return isinstance(e, Index) or not isinstance(e, Name)

    def struct_lit(self, e: StructLit) -> str:
        t = e.ty
        decl = list(self.ck.structs[t[1]])
        vals = {fname: self.move(fe.ty, self.expr(fe)) for fname, fe in e.fields}
        written = [fname for fname, _ in e.fields]
        if written == decl or all(_pure(fe) for _, fe in e.fields):
            return f"new S_{tag(t)[1:]}({', '.join(vals[f] for f in decl)})"
        # keep the written order of evaluation
        ps = [self.tmp("f") for _ in written]
        by = dict(zip(written, ps))
        return f"(({', '.join(ps)}) => new S_{tag(t)[1:]}({', '.join(by[f] for f in decl)}))({', '.join(vals[f] for f in written)})"

    def binary(self, e) -> str:
        a, _ = self.expr(e.a)
        b, _ = self.expr(e.b)
        at, t, op = e.a.ty, e.ty, e.op
        if op in ("&&", "||"):
            return f"({a} {op} {b})"
        if op in ("+", "-", "*", "/", "%"):
            if t == "int":
                fn = {"+": "nls_add", "-": "nls_sub", "*": "nls_mul", "/": "nls_div", "%": "nls_mod"}[op]
                return f"{fn}({a}, {b}, {e.line})"
            return f"({a} {op} {b})"
        if op in BIT_FN:
            return bit_op(op, a, b, e.line)
        if at == "bytes":
            if op in ("==", "!="):
                return f"({'' if op == '==' else '!'}nls_bytes_eq({a}, {b}))"
            return f"(nls_bytes_cmp({a}, {b}) {op} 0)"
        op = {"==": "===", "!=": "!=="}.get(op, op)
        return f"({a} {op} {b})"

    def call(self, e: Call) -> tuple:
        if e.user:
            args = [self.expr(a)[0] for a in e.args]
            if getattr(e, "extern", False):
                if e.fn not in JS_EXTERNS:
                    k = e.line // FILE_STRIDE
                    f = FILES[k] if 0 < k < len(FILES) else ""
                    if f.startswith("std/"):
                        mod = "std." + f[4:].removesuffix(".nls")
                        msg = f"{mod} needs the operating system and has no JavaScript version (it calls {e.fn})"
                    else:
                        msg = f"{e.fn} is a native function with no JavaScript version"
                    raise Unsupported(msg, e.line)
                return f"{e.fn}({', '.join(args)})", True
            return f"f_{cid(e.fn)}({', '.join(args)})", True
        fn, ts = e.fn, [a.ty for a in e.args]
        codes = [self.expr(a)[0] for a in e.args]
        c = codes[0] if codes else ""
        if fn == "print":
            # every argument is evaluated before any is shown, as natively: print(b, b.pop(), b) shows b twice after
            # the pop
            names = codes
            if len(codes) > 1 and not all(_pure(a) for a in e.args):
                names = [self.tmp("p") for _ in codes]
            parts = []
            for x, at in zip(names, ts):
                if at == "int":
                    parts.append(f"String({x})")
                elif at == "bool":
                    parts.append(f'({x} ? "true" : "false")')
                else:
                    parts.append(self.tostr(at, x))
            sep = ' + " " + '
            write = f"nls_write({sep.join(parts) or EMPTY} + {NL})"
            if names is not codes:
                return f"(({', '.join(names)}) => {write})({', '.join(codes)})", True
            return write, True
        if fn == "len":
            return (f"{c}.size" if is_map(ts[0]) else f"{c}.len" if ts[0] == "bytes" else f"{c}.length"), True
        if fn == "str":
            return self.tostr(ts[0], c), True
        if fn == "bytes":
            if ts[0] == "str":
                return f"nls_bytes_from_str({c})", True
            if ts[0] == "bytes":
                return f"nls_bytes_copy({c})", True
            return f"nls_bytes_from_list({c}, {e.line})", True
        if fn == "int":
            return {
                "int": c,
                "float": f"nls_f2i({c}, {e.line})",
                "bool": f"({c} ? 1 : 0)",
                "str": f"nls_str_to_int({c}, {e.line})",
            }[ts[0]], True
        if fn == "float":
            if ts[0] == "int":
                return f"Number({c})", True
            return (f"nls_str_to_float({c}, {e.line})" if ts[0] == "str" else c), True
        if fn in ("sqrt", "exp", "log", "log1p", "sin", "cos", "tan", "floor", "ceil"):
            return f"Math.{fn}({c})", True
        if fn == "pow":
            return f"nls_pow({codes[0]}, {codes[1]})", True
        if fn == "abs":
            return (f"nls_iabs({c}, {e.line})" if e.ty == "int" else f"Math.abs({c})"), True
        if fn in ("min", "max"):
            if e.ty == "float":
                return f"nls_f{fn}({codes[0]}, {codes[1]})", True
            return f"nls_i{fn}({codes[0]}, {codes[1]})", True
        if fn == "input":
            return "nls_input()", True
        if fn == "exit":
            return f"nls_exit({c})", True
        if fn == "ord":
            return f"nls_ord({c}, {e.line})", True
        if fn == "chr":
            return f"nls_chr({c}, {e.line})", True
        if fn == "panic":
            return f"nls_panic({e.line}, {c})", True
        if fn in ("spawn", "channel", "mutex", "atomic"):
            raise Unsupported(f"threads ({fn}) have no JavaScript version yet", e.line)
        if fn == "task":
            raise Unsupported("tasks have no JavaScript version yet (decision 0009, stage 4)", e.line)
        raise AssertionError(fn)

    # methods ---------------------------------------------------------------------------------------------------------
    def place(self, t) -> str:
        """A reference to the object or slot an assignment or `var self` call changes."""
        if isinstance(t, Name):
            return f"u_{t.id}"
        if isinstance(t, Field):
            return f"{self.place(t.obj)}.f_{t.name}"
        if isinstance(t, Index):
            o, _ = self.expr(t.obj)
            i, _ = self.expr(t.idx)
            if is_map(t.obj.ty):
                return f"nls_map_at({o}, {i}, {t.line})"
            return f"nls_at({o}, {i}, {t.line})"
        raise AssertionError(type(t).__name__)

    def store(self, t, value: str) -> str:
        """A statement that puts value in place t (a Name, Field or list or map Index)."""
        if isinstance(t, Index):
            o, _ = self.expr(t.obj)
            i, _ = self.expr(t.idx)
            if is_map(t.obj.ty):
                return f"{o}.set({i}, {value});"
            return f"nls_set({o}, {i}, {value}, {t.line});"
        if isinstance(t, Name) and t.id == "self" and self.fn.self_mode == "var" and is_struct(t.ty):
            v = self.tmp("v")
            fields = "".join(f" u_self.f_{f} = {v}.f_{f};" for f in self.ck.structs[t.ty[1]])
            return f"{{ const {v} = {value};{fields} }}"
        return f"{self.place(t)} = {value};"

    def user_method(self, e: Method) -> tuple:
        f = e.func
        name = self.fname(f)
        if e.static:
            return f"{name}({', '.join(self.expr(a)[0] for a in e.args)})", True
        if f.self_mode == "let":
            o, _ = self.expr(e.obj)
            args = [self.expr(a)[0] for a in e.args]
            return f"{name}({', '.join([o] + args)})", True
        # var self: a struct is changed in place; an enum's method returns the new value with its result
        args = [self.move(a.ty, self.expr(a)) for a in e.args]
        if is_struct(e.obj.ty):
            return f"{name}({', '.join([self.place(e.obj)] + args)})", True
        getter = self.place(e.obj)
        r = self.tmp("r")
        setter = self.store(e.obj, f"{r}[1]" if e.ty != "void" else r).rstrip(";")
        if e.ty == "void":
            return f"(({r}) => {{ {setter}; }})({name}({', '.join([getter] + args)}))", True
        return f"(({r}) => {{ {setter}; return {r}[0]; }})({name}({', '.join([getter] + args)}))", True

    def option_method(self, e: Method) -> tuple:
        t = e.obj.ty
        o, _ = self.expr(e.obj)
        targs = self.ck.inst[t[1]][1]
        n = e.name
        if n in ("is_some", "is_ok"):
            return f"({o}.tag === 0)", True
        if n in ("is_none", "is_err"):
            return f"({o}.tag === 1)", True
        if n == "unwrap_or":
            d, _ = self.expr(e.args[0])
            return f"nls_or({o}, {d})", False
        want = 1 if n == "unwrap_err" else 0
        msg = self.expr(e.args[0])[0] if n == "expect" else "null"
        if len(targs) == 1:
            return f"nls_unwrap({o}, {e.line}, {msg})", False
        other = targs[1 - want]
        shown = f"(v) => {self.repr(other, 'v')}"
        label = js_str(f"{n} on {'Ok' if want else 'Err'}(")
        return f"nls_unwrap_res({o}, {want}, {e.line}, {msg}, {label}, {shown})", False

    def method(self, e: Method) -> tuple:
        if getattr(e, "builtin", None):
            return self.option_method(e)
        if getattr(e, "func", None) is not None:
            return self.user_method(e)
        if getattr(e, "bytes_static", False):
            return self.bytes_method(e, None)
        o, _ = self.expr(e.obj)
        ot, n = e.obj.ty, e.name
        if ot == "bytes" and n not in ("eq", "cmp"):
            return self.bytes_method(e, o)
        if is_map(ot):
            vt = ot[2]
            if n == "has":
                return f"{o}.has({self.expr(e.args[0])[0]})", True
            if n == "remove":
                return f"{o}.delete({self.expr(e.args[0])[0]})", True
            if n == "get":
                k, _ = self.expr(e.args[0])
                d, _ = self.expr(e.args[1])
                return f"nls_map_get({o}, {k}, {d})", False
            if n == "keys":
                return f"Array.from({o}.keys())", True
            if n == "values":
                return (
                    f"Array.from({o}.values(), cp_{tag(vt)})" if is_struct(vt) else f"Array.from({o}.values())"
                ), True
            if n == "len":
                return f"{o}.size", True
            if n == "clear":
                return f"{o}.clear()", True
        if is_list(ot):
            if n == "push":
                return f"{o}.push({self.move(ot[1], self.expr(e.args[0]))})", True
            if n == "pop":
                return f"nls_pop({o}, {e.line})", True
            if n == "len":
                return f"{o}.length", True
            if n == "clear":
                return f"({o}.length = 0)", True
        args = [self.expr(a)[0] for a in e.args]
        if n in ("eq", "cmp") and ot in ("int", "float", "bool", "str", "bytes"):
            if ot == "bytes":
                return f"nls_bytes_{n}({o}, {args[0]})", True
            return (f"({o} === {args[0]})" if n == "eq" else f"nls_cmp({o}, {args[0]})"), True
        if n == "len":
            return f"{o}.length", True
        simple = {
            "contains": "includes",
            "starts_with": "startsWith",
            "ends_with": "endsWith",
        }
        if n in simple:
            return f"{o}.{simple[n]}({args[0]})", True
        if n == "split":
            return f"nls_split({o}, {args[0]}, {e.line})", True
        if n == "trim":
            return f"nls_trim({o})", True
        if n in ("upper", "lower"):
            return f"nls_case({o}, {'true' if n == 'upper' else 'false'})", True
        if n == "replace":
            return f"nls_replace({o}, {args[0]}, {args[1]}, {e.line})", True
        if n == "find":
            return f"nls_find({o}, {args[0]})", True
        if n == "slice":
            return f"nls_slice({o}, {args[0]}, {args[1]}, {e.line})", True
        if n == "chars":
            return f"nls_chars({o})", True
        if n == "bytes":
            return f"nls_str_bytes({o})", True
        raise AssertionError(n)

    def bytes_method(self, e: Method, o) -> tuple:
        args = [self.expr(a)[0] for a in e.args]
        n, ln = e.name, e.line
        if o is None:
            if n == "from_hex":
                return f"nls_bytes_from_hex({args[0]})", True
            return f"nls_bytes_{n}({args[0]}, {ln})", True
        if n == "len":
            return f"{o}.len", True
        if n in ("push", "fill", "resize", "remove_front"):
            return f"nls_bytes_{n}({o}, {args[0]}, {ln})", True
        if n == "pop":
            return f"nls_bytes_pop({o}, {ln})", True
        if n == "clear":
            return f"({o}.len = 0)", True
        if n in ("extend", "extend_str"):
            return f"nls_bytes_{n}({o}, {args[0]})", True
        if n == "copy_from":
            return f"nls_bytes_copy_from({o}, {args[0]}, {args[1]}, {ln})", True
        if n == "slice":
            return f"nls_bytes_slice({o}, {args[0]}, {args[1]}, {ln})", True
        if n == "copy":
            return f"nls_bytes_copy({o})", True
        if n in ("find", "find_byte"):
            return f"nls_bytes_{n}({o}, {args[0]})", True
        if n in ("starts_with", "ends_with"):
            return f"nls_bytes_{'starts' if n == 'starts_with' else 'ends'}({o}, {args[0]})", True
        if n in ("ct_eq", "hex", "to_list", "to_str"):
            return f"nls_bytes_{n}({o}{''.join(', ' + a for a in args)})", True
        if n in ("uint_be", "uint_le"):
            return f"nls_bytes_uint({o}, {args[0]}, {args[1]}, {int(n.endswith('be'))}, {ln})", True
        if n in ("put_uint_be", "put_uint_le"):
            return f"nls_bytes_put_uint({o}, {args[0]}, {args[1]}, {args[2]}, {int(n.endswith('be'))}, {ln})", True
        if n in ("push_uint_be", "push_uint_le"):
            return f"nls_bytes_push_uint({o}, {args[0]}, {args[1]}, {int(n.endswith('be'))}, {ln})", True
        raise AssertionError(n)

    # closures --------------------------------------------------------------------------------------------------------
    def lambda_(self, e: Lambda) -> str:
        lf, caps = e.func, e.captures
        params = [f"u_{pn}" for pn, _ in lf.params]
        body = self.function_body(lf, params)
        fn = f"function ({', '.join(params)}) {{\n" + "\n".join(body) + "\n" + "  " * self.ind + "}"
        if not caps:
            return fn
        # captured values are copied when the closure is made, as natively
        names = ", ".join(f"u_{n}" for n, _ in caps)
        vals = ", ".join(self.copy(t, f"u_{n}") for n, t in caps)
        return f"(({names}) => {fn})({vals})"

    # statements ------------------------------------------------------------------------------------------------------
    def block(self, body, pre=()):
        self.owned_names.append(dict(pre))
        for s in body:
            self.stmt(s)
        self.owned_names.pop()

    def stmt(self, s):
        if isinstance(s, Let):
            v = self.move(s.ty, self.expr(s.value))
            self.w(f"let u_{s.name} = {v};")
            self.declare(s.name, True)
        elif isinstance(s, Assign):
            self.assign(s)
        elif isinstance(s, ExprStmt):
            c, _ = self.expr(s.expr)
            if c:
                self.w(c + ";")
        elif isinstance(s, If):
            c, _ = self.expr(s.cond)
            self.w(f"if ({c}) {{")
            self.nested(s.then)
            if s.other:
                self.w("} else {")
                self.nested(s.other)
            self.w("}")
        elif isinstance(s, While):
            c, _ = self.expr(s.cond)
            self.w(f"while ({c}) {{")
            self.nested(s.body)
            self.w("}")
        elif isinstance(s, ForRange):
            lo, _ = self.expr(s.lo)
            hi, _ = self.expr(s.hi)
            h = self.tmp("hi")
            self.w(f"for (let u_{s.var} = {lo}, {h} = {hi}; u_{s.var} < {h}; u_{s.var}++) {{")
            self.nested(s.body, pre=[(s.var, True)])
            self.w("}")
        elif isinstance(s, ForEach):
            seq, _ = self.expr(s.seq)
            it, k = self.tmp("it"), self.tmp("k")
            st = s.seq.ty
            if st == "bytes":
                self.w(f"for (let {it} = {seq}, {k} = 0; {k} < {it}.len; {k}++) {{")
                self.ind += 1
                self.w(f"let u_{s.var} = {it}.data[{k}];")
            elif is_map(st):
                self.w(f"for (let u_{s.var} of Array.from({seq}.keys())) {{")
                self.ind += 1
            else:
                self.w(f"for (let {it} = {seq}, {k} = 0; {k} < {it}.length; {k}++) {{")
                self.ind += 1
                self.w(f"let u_{s.var} = {self.copy(st[1], f'{it}[{k}]')};")
            self.block(s.body, pre=[(s.var, True)])
            self.ind -= 1
            self.w("}")
        elif isinstance(s, Match):
            self.match(s)
        elif isinstance(s, Return):
            self.w(self.ret(s.value))
        elif isinstance(s, Break):
            self.w("break;")
        elif isinstance(s, Continue):
            self.w("continue;")
        else:
            raise AssertionError(type(s).__name__)

    def nested(self, body, pre=()):
        self.ind += 1
        self.block(body, pre)
        self.ind -= 1

    def ret(self, value) -> str:
        enum_var = self.fn.self_mode == "var" and is_enum(self.fn.self_type)
        if value is None:
            return "return u_self;" if enum_var else "return;"
        rt = self.fn.ret_type
        res = self.expr(value)
        if isinstance(value, Name) and self.is_owned_name(value.id):
            res = (res[0], True)  # the variable ends here: its object can go to the caller as it is
        v = self.move(rt, res)
        return f"return [{v}, u_self];" if enum_var else f"return {v};"

    def match(self, s: Match):
        st = s.subject.ty
        sv = self.tmp("m")
        self.w(f"{{ const {sv} = {self.expr(s.subject)[0]};")
        self.ind += 1
        first = True
        for pat, body in s.arms:
            if isinstance(pat, PWild):
                cond = None
            elif isinstance(pat, PVariant):
                k = list(self.ck.enums[st[1]]).index(pat.name)
                cond = f"{sv}.tag === {k}"
            else:
                lit, _ = self.expr(pat.lit)
                cond = f"{sv} === {lit}"
            if cond is None:
                self.w("{" if first else "} else {")
            else:
                self.w(f"if ({cond}) {{" if first else f"}} else if ({cond}) {{")
            first = False
            self.ind += 1
            pre = []
            if isinstance(pat, PVariant):
                for j, b in enumerate(pat.binds):
                    if b != "_":
                        self.w(f"let u_{b} = {sv}.a{j};")  # an enum is never changed, so its payload can be shared
                        pre.append((b, False))
            self.block(body, pre)
            self.ind -= 1
        if not first:
            self.w("}")
        self.ind -= 1
        self.w("}")

    def assign(self, s: Assign):
        tt, t = s.target.ty, s.target
        if s.op == "=":
            v = self.move(tt, self.expr(s.value))
            if isinstance(t, Index) and t.obj.ty == "bytes":
                o, _ = self.expr(t.obj)
                i, _ = self.expr(t.idx)
                vv = self.tmp("v")
                self.w(f"{{ const {vv} = {v}; nls_bytes_set({o}, {i}, {vv}, {s.line}); }}")
                return
            if not _pure(s.value) and not isinstance(t, Name):
                vv = self.tmp("v")  # the right side first: it may change the list or map the target lives in
                self.w(f"{{ const {vv} = {v}; {self.store(t, vv)} }}")
            else:
                self.w(self.store(t, v))
            return
        # x op= y: y first, then the target, read and written once
        op = s.op[:-1]
        b, _ = self.expr(s.value)
        bv = self.tmp("b")
        if isinstance(t, Index):
            o, _ = self.expr(t.obj)
            i, _ = self.expr(t.idx)
            ov, iv = self.tmp("o"), self.tmp("i")
            if t.obj.ty == "bytes":
                cur = f"nls_bytes_at({ov}, {iv}, {s.line})"
                new = self.combine(op, "int", cur, bv, s.line)
                self.w(f"{{ const {bv} = {b}, {ov} = {o}, {iv} = {i}; nls_bytes_set({ov}, {iv}, {new}, {s.line}); }}")
            elif is_map(t.obj.ty):
                cur = f"nls_map_at({ov}, {iv}, {s.line})"
                new = self.combine(op, tt, cur, bv, s.line)
                self.w(f"{{ const {bv} = {b}, {ov} = {o}, {iv} = {i}; {ov}.set({iv}, {new}); }}")
            else:
                cur = f"nls_at({ov}, {iv}, {s.line})"
                new = self.combine(op, tt, cur, bv, s.line)
                self.w(f"{{ const {bv} = {b}, {ov} = {o}, {iv} = {i}; {ov}[{iv}] = {new}; }}")
            return
        if isinstance(t, Field):
            ov = self.tmp("o")
            self.w(
                f"{{ const {bv} = {b}, {ov} = {self.place(t.obj)}; "
                f"{ov}.f_{t.name} = {self.combine(op, tt, f'{ov}.f_{t.name}', bv, s.line)}; }}"
            )
            return
        p = self.place(t)
        self.w(f"{{ const {bv} = {b}; {p} = {self.combine(op, tt, p, bv, s.line)}; }}")

    def combine(self, op, t, a, b, line) -> str:
        if op in BIT_FN:
            return bit_op(op, a, b, line)
        if t == "int":
            fn = {"+": "nls_add", "-": "nls_sub", "*": "nls_mul", "/": "nls_div", "%": "nls_mod"}[op]
            return f"{fn}({a}, {b}, {line})"
        return f"({a} {op} {b})"

    # functions and the whole program ---------------------------------------------------------------------------------
    def function_body(self, f: Func, params: list) -> list:
        saved = (self.fn, self.lines, self.ind, self.uses_try, self.owned_names)
        self.fn, self.lines, self.uses_try, self.owned_names = f, [], False, []
        self.ind = saved[2] + 1
        self.block(f.body, pre=[(pn, False) for pn, _ in f.params])
        lines = self.lines
        enum_var = f.self_mode == "var" and is_enum(f.self_type)
        if enum_var:
            lines.append("  " * self.ind + "return u_self;")
        if self.uses_try:
            pad = "  " * self.ind
            ret = "return [e.v, u_self];" if enum_var else "return e.v;"
            lines = (
                [pad + "try {"]
                + ["  " + x for x in lines]
                + [pad + f"}} catch (e) {{ if (e instanceof NlsRet) {ret} throw e; }}"]
            )
        self.fn, self.lines, self.ind, self.uses_try, self.owned_names = saved
        return lines

    def func(self, f: Func) -> str:
        params = [f"u_{pn}" for pn, _ in f.params]
        if f.self_mode:
            params.insert(0, "u_self")
        self.ind = 0
        body = self.function_body(f, params)
        return f"function {self.fname(f)}({', '.join(params)}) {{\n" + "\n".join(body) + "\n}"

    def program(self) -> str:
        out = ['"use strict";', *self.prelude()]
        bodies = [self.func(f) for f in self.ck.all_funcs]
        out += self.repr_bodies + bodies
        out.append("const nls_code = f_main();")
        out.append('nls_exit(typeof nls_code === "number" ? nls_code : 0);')
        return "\n".join(out) + "\n"

    def prelude(self) -> list:
        """The runtime, the file names panics report, and a class and a copy function for each struct."""
        ck = self.ck
        with open(RUNTIME_JS, encoding="utf-8") as f:
            out = [f.read()]
        out.append(f"const nls_files = {json.dumps(list(FILES))};")
        for name, fields in ck.structs.items():
            st = ("struct", name)
            c, ps = tag(st)[1:], [f"f_{f}" for f in fields]
            out.append(
                f"class S_{c} {{ constructor({', '.join(ps)}) {{ {' '.join(f'this.{p} = {p};' for p in ps)} }} }}"
            )
            copies = [self.copy(ft, f"x.f_{fn}") for fn, ft in fields.items()]
            out.append(f"function cp_S{c}(x) {{ return new S_{c}({', '.join(copies)}); }}")
        return out


def _pure(e) -> bool:
    """An expression that cannot change anything or panic: a literal or a variable."""
    return isinstance(e, (Lit, Name, FuncRef))


def generate_js(ck: Checker) -> str:
    if ck.uses_tensors:
        raise Unsupported("tensors have no JavaScript version yet", ck.tensor_line)
    return JsGen(ck).program()


def to_js(src: str, path: str | None = None, packages=None) -> str:
    """Neuralese source -> one JavaScript file (raises SyntaxErr, TypeErr or Unsupported). `path` and `packages` work
    as in compiler.to_c."""
    from .resolve import load
    from .typecheck import check

    return generate_js(check(load(src, path, packages)))
