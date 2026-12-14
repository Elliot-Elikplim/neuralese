"""Text dumps of the Python compiler's passes, in the formats the self-hosted compiler (compiler/main.nls) prints, so
the two can be compared line by line. See docs/decisions/0007-self-hosted-compiler.md.

    python tests/selfhost/dump.py tokens FILE
    python tests/selfhost/dump.py tree FILE
    python tests/selfhost/dump.py resolved FILE PATH   # PATH: where the program was compiled, or - for none
    python tests/selfhost/dump.py checked FILE PATH
"""

from __future__ import annotations

import dataclasses
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from neuralese.compiler.codegen import generate  # noqa: E402
from neuralese.compiler.resolve import load  # noqa: E402
from neuralese.compiler.syntax import SyntaxErr, lex  # noqa: E402
from neuralese.compiler.syntax import nodes as N  # noqa: E402
from neuralese.compiler.syntax.parser import parse  # noqa: E402
from neuralese.compiler.typecheck import EnumLit, FuncRef, TypeErr, check  # noqa: E402


def esc(s: str) -> str:
    """Backslash, tab, newline, carriage return and other control characters as escapes; everything else as is."""
    out = []
    for c in s:
        n = ord(c)
        if c == "\\":
            out.append("\\\\")
        elif c == "\t":
            out.append("\\t")
        elif c == "\n":
            out.append("\\n")
        elif c == "\r":
            out.append("\\r")
        elif n < 32 or n == 127:
            out.append(f"\\x{n:02x}")
        else:
            out.append(c)
    return "".join(out)


def show_val(kind: str, v) -> str:
    if v is None:
        return "-"
    if kind == "int":
        return f"i:{v}"
    if kind == "float":
        return f"f:{v!r}"
    if isinstance(v, str):  # a string literal, or the name or text of a markup token
        return "s:" + esc(v)
    return "b:" + v.hex()


def tokens(src: str, path: str | None = None) -> str:
    try:
        toks = lex(src)
    except SyntaxErr as e:
        return f"error\t{e.line}\t{e.col}\t{e}"
    return "\n".join(f"{t.kind}\t{t.line}\t{t.col}\t{esc(t.text)}\t{show_val(t.kind, t.value)}" for t in toks)


def sx(v) -> str:
    """A syntax tree as one S-expression: (Class field ...) with the fields in dataclass order (line first), lists
    as [...], tuples as <...>, dicts as {key value ...}, strings quoted, None as nil."""
    if v is None:
        return "nil"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, str):
        return '"' + esc(v).replace('"', '\\"') + '"'
    if isinstance(v, bytes):
        return "b:" + v.hex()
    if isinstance(v, list):
        return "[" + " ".join(sx(x) for x in v) + "]"
    if isinstance(v, tuple):
        return "<" + " ".join(sx(x) for x in v) + ">"
    if isinstance(v, dict):
        return "{" + " ".join(sx(k) + " " + sx(x) for k, x in v.items()) + "}"
    parts = [type(v).__name__] + [sx(getattr(v, f.name)) for f in dataclasses.fields(v)]
    if "module" in vars(v):  # set on every function by name resolution
        parts.append(sx(v.module))
    return "(" + " ".join(parts) + ")"


def tree(src: str, path: str | None = None) -> str:
    try:
        prog = parse(src)
    except SyntaxErr as e:
        return f"error\t{e.line}\t{e.col}\t{e}"
    return sx(prog)


def resolved(src: str, path: str | None = None) -> str:
    """The program after module loading and name resolution: every module merged into one program, names given
    their program-wide form, and each function's module."""
    try:
        prog = load(src, path)
    except SyntaxErr as e:
        return f"error\t{e.line}\t{e.col}\t{e}"
    return sx(prog)


def tyk(t) -> str:
    """A checker type as text: int, [T], {K:V}, fn(A,B)->R, %Struct, #Enum, 'T(bounds), Thread<T>, Task<T>, Tensor<f32>, Atomic; nil for none."""
    if t is None:
        return "nil"
    if isinstance(t, str):
        return t
    k = t[0]
    if k == "list":
        return "[" + tyk(t[1]) + "]"
    if k == "map":
        return "{" + tyk(t[1]) + ":" + tyk(t[2]) + "}"
    if k == "fn":
        return "fn(" + ",".join(tyk(p) for p in t[1]) + ")->" + tyk(t[2])
    if k == "struct":
        return "%" + t[1]
    if k == "enum":
        return "#" + t[1]
    if k == "param":
        return "'" + t[1] + "(" + ",".join(t[2]) + ")"
    if k == "tensor":
        return "Tensor<" + t[1] + ">"
    name = {"thread": "Thread", "chan": "Channel", "mutex": "Mutex", "atomic": "Atomic", "task": "Task"}[k]
    return name + ("<" + tyk(t[1]) + ">" if len(t) > 1 else "")


def q(s: str) -> str:
    return sx(s)


def xs(items) -> str:
    return "[" + " ".join(cx(x) for x in items) + "]"


def ss(body) -> str:
    return "[" + " ".join(cs(s) for s in body) + "]"


def fref(f) -> str:
    if f is None:
        return "nil"
    pts = " ".join(tyk(t) for t in f.param_types)
    return f"(F {q(f.owner or '')} {q(f.name)} {q(f.self_mode or '')} [{pts}] {tyk(f.ret_type)})"


def tensor_info(e) -> str:
    """What a tensor method or Tensor.name(...) call does (the form matched, or the element type made); nil else."""
    op = getattr(e, "tensor_op", None)
    if op is not None:
        return q(
            f"op {op.c} {op.ret} {sx(op.float_only)} [{' '.join(op.params)}] [{' '.join(op.lead)}] "
            f"[{' '.join(op.extra)}]"
        )
    d = getattr(e, "tensor_static", None)
    if d:
        out = f"static {d}"
        tf = getattr(e, "tensor_from", None)
        if tf:
            out += f" from {tf[0]} {int(tf[1])}"
        return q(out)
    return "nil"


def cx(e) -> str:
    """A checked expression: (Kind line type ...)."""
    h = f"{e.line} {tyk(getattr(e, 'ty', None))}"
    if isinstance(e, N.Lit):
        return f"(Lit {h} {sx(e.value)})"
    if isinstance(e, N.Name):
        comp = getattr(e, "comp", None)  # a component's own prop, state, let or fn
        return f"(Name {h} {q(e.id)}" + (f" {q(comp)})" if comp else ")")
    if isinstance(e, FuncRef):
        return f"(FuncRef {h} {q(e.name)})"
    if isinstance(e, EnumLit):
        return f"(EnumLit {h} {q(e.enum)} {q(e.variant)} {xs(e.args)})"
    if isinstance(e, N.Unary):
        return f"(Unary {h} {q(e.op)} {cx(e.a)})"
    if isinstance(e, N.Binary):
        return f"(Binary {h} {q(e.op)} {cx(e.a)} {cx(e.b)})"
    if isinstance(e, N.Call):
        return f"(Call {h} {q(e.fn)} {sx(e.user)} {sx(getattr(e, 'extern', False))} {xs(e.args)})"
    if isinstance(e, N.Method):
        static = getattr(e, "static", False)
        obj = q(e.obj.id) if static else cx(e.obj)
        return (
            f"(Method {h} {q(e.name)} {sx(static)} {obj} {xs(e.args)} {fref(getattr(e, 'func', None))} "
            f"{sx(getattr(e, 'builtin', None))} {sx(getattr(e, 'bytes_static', False))} {tensor_info(e)})"
        )
    if isinstance(e, N.Field):
        return f"(Field {h} {cx(e.obj)} {q(e.name)})"
    if isinstance(e, N.Index):
        return f"(Index {h} {cx(e.obj)} {cx(e.idx)})"
    if isinstance(e, N.Lambda):
        caps = " ".join(f"<{q(n)} {tyk(t)}>" for n, t in e.captures)
        return f"(Lambda {h} [{' '.join(q(n) for n, _ in e.params)}] [{caps}] {ss(e.body)})"
    if isinstance(e, N.Invoke):
        return f"(Invoke {h} {cx(e.f)} {xs(e.args)})"
    if isinstance(e, N.Try):
        return f"(Try {h} {cx(e.a)} {tyk(e.ret)})"
    if isinstance(e, N.ListLit):
        return f"(List {h} {xs(e.items)})"
    if isinstance(e, N.MapLit):
        return f"(Map {h} [{' '.join(f'<{cx(k)} {cx(v)}>' for k, v in e.pairs)}])"
    if isinstance(e, N.StructLit):
        return f"(StructLit {h} {q(e.name)} [{' '.join(f'<{q(n)} {cx(v)}>' for n, v in e.fields)}])"
    raise TypeError(type(e).__name__)


def cs(s) -> str:
    """A checked statement."""
    if isinstance(s, N.Let):
        return f"(Let {s.line} {q(s.name)} {sx(s.mutable)} {tyk(s.ty)} {cx(s.value)})"
    if isinstance(s, N.Assign):
        return f"(Assign {s.line} {q(s.op)} {cx(s.target)} {cx(s.value)})"
    if isinstance(s, N.If):
        return f"(If {s.line} {cx(s.cond)} {ss(s.then)} {ss(s.other)})"
    if isinstance(s, N.While):
        return f"(While {s.line} {cx(s.cond)} {ss(s.body)})"
    if isinstance(s, N.ForRange):
        return f"(ForRange {s.line} {q(s.var)} {cx(s.lo)} {cx(s.hi)} {ss(s.body)})"
    if isinstance(s, N.ForEach):
        return f"(ForEach {s.line} {q(s.var)} {cx(s.seq)} {ss(s.body)})"
    if isinstance(s, N.Return):
        return f"(Return {s.line} {cx(s.value) if s.value is not None else 'nil'})"
    if isinstance(s, N.Break):
        return f"(Break {s.line})"
    if isinstance(s, N.Continue):
        return f"(Continue {s.line})"
    if isinstance(s, N.ExprStmt):
        return f"(Expr {s.line} {cx(s.expr)})"
    if isinstance(s, N.Match):
        arms = []
        for p, b in s.arms:
            if isinstance(p, N.PVariant):
                pt = f"(PVariant {p.line} {q(p.name)} {sx(p.binds)})"
            elif isinstance(p, N.PLit):
                pt = f"(PLit {p.line} {cx(p.lit)})"
            else:
                pt = f"(PWild {p.line})"
            arms.append(f"<{pt} {ss(b)}>")
        return f"(Match {s.line} {cx(s.subject)} [{' '.join(arms)}])"
    raise TypeError(type(s).__name__)


def cf(f, body: bool = True) -> str:
    """A checked function: name, owner, self, self type, parameters, result, module and body."""
    ps = " ".join(f"<{q(n)} {tyk(t)}>" for (n, _), t in zip(f.params, f.param_types))
    out = (
        f"(Func {f.line} {q(f.name)} {q(f.owner or '')} {q(f.self_mode or '')} "
        f"{tyk(getattr(f, 'self_type', None))} [{ps}] {tyk(f.ret_type)} {q(getattr(f, 'module', ''))}"
    )
    return out + (f" {ss(f.body)})" if body else ")")


def markup(nodes, ck) -> str:
    """A component's checked view."""
    out = []
    for n in nodes:
        if isinstance(n, N.Text):
            out.append(f"(Text {n.line} {q(n.value)})")
        elif isinstance(n, N.Embed):
            out.append(f"(Embed {n.line} {cx(n.expr)})")
        elif isinstance(n, N.MIf):
            out.append(f"(MIf {n.line} {cx(n.cond)} {markup(n.then, ck)} {markup(n.other, ck)})")
        elif isinstance(n, N.MFor):
            parts = [n.seq] if n.hi is None else [n.seq, n.hi]
            out.append(f"(MFor {n.line} {q(n.var)} {xs(parts)} {markup(n.body, ck)})")
        else:
            attrs = " ".join(f"<{q(a)} {cx(v)}>" for a, v, _ in n.attrs)
            out.append(f"(Element {n.line} {q(n.tag)} {sx(n.tag in ck.components)} [{attrs}] {markup(n.children, ck)})")
    return "[" + " ".join(out) + "]"


def component(c, ck) -> str:
    """A checked component: props (type and default), state, lets, functions, handlers and the view."""
    props = " ".join(
        f"<{q(n)} {tyk(c.prop_types[n])} {cx(c.defaults[n]) if n in c.defaults else 'nil'}>" for n, _, _, _ in c.params
    )
    states = " ".join(f"<{q(st.name)} {tyk(st.ty)} {cx(st.value)}>" for st in c.states)
    funcs = " ".join(cf(f) for f in c.funcs)
    handlers = " ".join(
        f"(On {h.line} {q(h.event)} {q(h.target) if h.target is not None else 'nil'} {ss(h.body)})" for h in c.handlers
    )
    return (
        f"(Component {c.line} {q(c.name)} {q(c.module)} [{props}] [{states}] {ss(c.lets)} [{funcs}] [{handlers}] "
        f"{markup(c.view, ck)})"
    )


def checked(src: str, path: str | None = None) -> str:
    """The program after type checking: the types the C output needs (structs, enums and their instances, the list
    and map types), whether threads are used, the extern functions, every function to compile with each
    expression's type, and the components."""
    try:
        ck = check(load(src, path))
    except SyntaxErr as e:
        return f"error\t{e.line}\t{e.col}\t{e}"
    except TypeErr as e:
        return f"error\t{e.line}\t0\t{e}"
    out = []
    for name, fields in ck.structs.items():
        out.append(f"struct {q(name)} [{' '.join(f'<{q(n)} {tyk(t)}>' for n, t in fields.items())}]")
    for name, vs in ck.enums.items():
        out.append(
            f"enum {q(name)} [{' '.join(f'<{q(n)} [{chr(32).join(tyk(t) for t in ts)}]>' for n, ts in vs.items())}]"
        )
    for name, (base, args) in ck.inst.items():
        out.append(f"inst {q(name)} {q(base)} [{' '.join(tyk(t) for t in args)}]")
    out += sorted(f"list {tyk(t)}" for t in ck.list_types)
    out += sorted(f"map {tyk(t)}" for t in ck.map_types)
    out.append(f"threads {sx(ck.uses_threads)}")
    out.append(f"tasks {sx(ck.uses_tasks)}")
    out.append(f"tensors {sx(ck.uses_tensors)}")
    out += [f"extern {cf(f, False)}" for f in ck.externs]
    out += [f"func {cf(f)}" for f in ck.all_funcs]
    out += [f"component {component(c, ck)}" for c in ck.prog.components]
    return "\n".join(out)


def c(src: str, path: str | None = None) -> str:
    """The C program, as codegen.generate gives it (errors as in checked)."""
    try:
        ck = check(load(src, path))
    except SyntaxErr as e:
        return f"error\t{e.line}\t{e.col}\t{e}"
    except TypeErr as e:
        return f"error\t{e.line}\t0\t{e}"
    return generate(ck)


STAGES = {"tokens": tokens, "tree": tree, "resolved": resolved, "checked": checked, "c": c}


def main(argv: list) -> int:
    if len(argv) not in (3, 4) or argv[1] not in STAGES:
        print("usage: dump.py tokens|tree|resolved FILE [PATH]", file=sys.stderr)
        return 2
    path = argv[3] if len(argv) == 4 and argv[3] != "-" else None
    with open(argv[2], encoding="utf-8", newline="") as f:
        print(STAGES[argv[1]](f.read(), path))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
