"""@derive(json.Encode, json.Decode): std.json's typed traits written from a struct's fields or an enum's variants.

A struct is a JSON object with a member per field, in declaration order. Field attributes:

  @json("name")  or  @json(rename = "name")   the member's name in the JSON text
  @json(skip)                                 neither written nor read; the field gets its empty value
  @json(default)                              may be missing when read; the field then gets its empty value

Reading skips members the struct does not have, keeps the last of a repeated member, and stops with "missing field"
when a member is absent, except for Option fields (None) and @json(default) ones. An enum follows serde's default
form: a variant with no values is its name as a string, a variant with one value is {"Name": value}, and one with
more is {"Name": [a, b]}. @json("name") on a variant renames it.

Field types can be int, float, bool, str, anything with the trait, and lists, maps with str keys and Options of
those, which the derive writes out element by element (each list, map and Option type gets a helper function).
"""

from __future__ import annotations

from .derive import Code, Ctx, is_option, register, show
from .syntax import TFn, TList, TMap, TName

PRIM = {"int", "float", "bool", "str"}
ZERO = {"int": "0", "float": "0.0", "bool": "false", "str": '""'}


class Opts:
    def __init__(self, name: str, skip=False, default=False):
        self.name, self.skip, self.default = name, skip, default


def member_opts(ctx: Ctx, member: str, attrs: dict, allow_flags: bool) -> Opts:
    """The JSON name and flags of a field or variant, from its @json attributes."""
    o = Opts(member)
    for a in attrs.get(member, []):
        if a.name != "json":
            continue
        if not a.args:
            ctx.err(f'@json on {member} needs a name or a flag, as in @json("{member}") or @json(skip)', a.line)
        for key, kind, value in a.args:
            if (key is None and kind == "str") or (key == "rename" and kind == "str"):
                if not value:
                    ctx.err(f"@json on {member}: the name cannot be empty", a.line)
                o.name = value
            elif key is None and kind == "name" and value in ("skip", "default") and allow_flags:
                setattr(o, value, True)
            else:
                flags = ", skip or default" if allow_flags else ""
                ctx.err(f'@json on {member} takes a name ("{member}" or rename = "{member}"){flags}', a.line)
    if o.skip and o.default:
        ctx.err(f"@json on {member}: skip already means default; use one", attrs[member][0].line)
    return o


def check_type(ctx: Ctx, t, what: str, line: int):
    """Refuse field types JSON has no form for."""
    if isinstance(t, TFn):
        ctx.err(f"{what} is a function, which JSON cannot hold", line)
    if isinstance(t, TList):
        check_type(ctx, t.elem, what, line)
    elif isinstance(t, TMap):
        if not (isinstance(t.key, TName) and t.key.name == "str" and not t.key.args):
            ctx.err(f"{what} is a map from {show(t.key)}, and JSON object keys are strings; use {{str: ...}}", line)
        check_type(ctx, t.value, what, line)
    elif isinstance(t, TName):
        if t.name == "bytes":
            ctx.err(f"{what} is bytes, which has no JSON form here yet; use [int] or a str", line)
        for a in t.args:
            check_type(ctx, a, what, line)


def zero(ctx: Ctx, t, what: str, line: int) -> str:
    """The empty value of a type, for skipped and defaulted fields."""
    if isinstance(t, TName) and t.name in ZERO and not t.args:
        return ZERO[t.name]
    if isinstance(t, TList):
        return "[]"
    if isinstance(t, TMap):
        return "{}"
    if is_option(t):
        return "None"
    ctx.err(
        f"{what} has type {show(t)}, which has no empty value for @json(skip) or @json(default) "
        "(a number, bool, str, list, map or Option has one)",
        line,
    )


# writing


class Writer:
    def __init__(self, ctx: Ctx, c: Code):
        self.ctx, self.c, self.n = ctx, c, 0

    def var(self, base: str) -> str:
        self.n += 1
        return f"{base}{self.n}"

    def value(self, t, x: str, line: int):
        """Statements that write x, of type t, to e."""
        c = self.c
        if isinstance(t, TName) and t.name in PRIM and not t.args:
            c(f"e.{t.name}({x})", line)
        elif isinstance(t, TList):
            v = self.var("v")
            c("e.begin_array()", line)
            c.open(f"for {v} in {x}", line)
            self.value(t.elem, v, line)
            c.close(line)
            c("e.end_array()", line)
        elif isinstance(t, TMap):
            k = self.var("k")
            c("e.begin_object()", line)
            c.open(f"for {k} in {x}", line)
            c(f"e.key({k})", line)
            self.value(t.value, f"{x}[{k}]", line)
            c.close(line)
            c("e.end_object()", line)
        elif is_option(t):
            v = self.var("v")
            c.open(f"match {x}", line)
            c.open(f"Some({v}) =>", line)
            self.value(t.args[0], v, line)
            c.close(line)
            c("None => e.null()", line)
            c.close(line)
        else:
            c(f"{x}.encode(e)", line)


def derive_encode(ctx: Ctx, c: Code):
    d, q = ctx.decl, ctx.q
    c.open(ctx.impl_head(ctx.trait), ctx.line)
    c.open(f"fn encode(self, e: {q}Encoder)", ctx.line)
    w = Writer(ctx, c)
    if hasattr(d, "fields"):
        names: dict = {}
        c("e.begin_object()", ctx.line)
        for name, t, line in d.fields:
            o = member_opts(ctx, name, d.field_attrs, True)
            check_type(ctx, t, f"field {name}", line)
            if o.skip:
                continue
            if o.name in names:
                ctx.err(f"fields {names[o.name]} and {name} are both {quote(o.name)} in JSON", line)
            names[o.name] = name
            c(f"e.key({quote(o.name)})", line)
            w.value(t, f"self.{name}", line)
        c("e.end_object()", ctx.line)
    else:
        names = {}
        c.open("match self", ctx.line)
        for name, types, line in d.variants:
            o = member_opts(ctx, name, d.variant_attrs, False)
            if o.name in names:
                ctx.err(f"variants {names[o.name]} and {name} are both {quote(o.name)} in JSON", line)
            names[o.name] = name
            for i, t in enumerate(types):
                check_type(ctx, t, f"value {i + 1} of {name}", line)
            if not types:
                c(f"{name} => e.str({quote(o.name)})", line)
                continue
            c.open(f"{name}({', '.join(f'a{i}' for i in range(len(types)))}) =>", line)
            c("e.begin_object()", line)
            c(f"e.key({quote(o.name)})", line)
            if len(types) == 1:
                w.value(types[0], "a0", line)
            else:
                c("e.begin_array()", line)
                for i, t in enumerate(types):
                    w.value(t, f"a{i}", line)
                c("e.end_array()", line)
            c("e.end_object()", line)
            c.close(line)
        c.close(ctx.line)
    c.close(ctx.line)
    c.close(ctx.line)


# reading


class Reader:
    """Reading values of each field type. Primitives are read in place; every other type gets a helper function
    that returns it (made once per type), called through a typed let so generic types need no type arguments."""

    def __init__(self, ctx: Ctx, out: Code):
        self.ctx, self.out = ctx, out
        self.made: dict = {}

    def expr(self, t, line: int) -> tuple[str, bool]:
        """An expression that reads a t from d, and whether it can stand anywhere (False: only as `let x: T = ...`,
        where the declared type gives a generic call its type argument)."""
        if isinstance(t, TName) and t.name in PRIM and not t.args:
            return f"d.{t.name}()", True
        if isinstance(t, (TList, TMap)) or is_option(t):
            return f"{self.helper(t, line)}(d)", not self.ctx.params_in(t)
        if isinstance(t, TName) and not t.args and "." not in t.name:
            return f"{t.name}.decode(d)", True  # a type of this module, or a type parameter
        return f"{self.ctx.q}read(d)", False

    def let(self, c: Code, var: str, t, line: int) -> str:
        """An expression for a read t: the read itself when it can stand anywhere, else a typed let first."""
        e, direct = self.expr(t, line)
        if direct:
            return e
        c(f"let {var}: {show(t)} = {e}", line)
        return var

    def read_into(self, c: Code, t, target: str, line: int, wrap: str = ""):
        """Statements that read a t and store it in target (inside wrap(...) when wrap is given)."""
        v = self.let(c, "got", t, line)
        c(f"{target} = {wrap}({v})" if wrap else f"{target} = {v}", line)

    def fill(self, t, line: int) -> str:
        """A helper that empties a list or map and reads the JSON array or object into it, so a struct field can be
        read in place without making a new one."""
        key = ("fill", show(t))
        if key in self.made:
            return self.made[key]
        ctx, q = self.ctx, self.ctx.q
        name = ctx.fresh("fill")
        self.made[key] = name
        c = Code()
        ps = ctx.params_in(t)
        tps = f"<{', '.join(f'{p}: {q}Decode' for p in ps)}>" if ps else ""
        c.open(f"fn {name}{tps}(d: {q}Decoder, into: {show(t)})", line)
        c("into.clear()", line)
        if isinstance(t, TList):
            c("d.begin_array()", line)
            c.open("while d.more_in_array()", line)
            c(f"into.push({self.let(c, 'x', t.elem, line)})", line)
        else:
            c("d.begin_object()", line)
            c.open("while d.more_in_object()", line)
            c("let k = d.key()", line)
            c(f"into[k] = {self.let(c, 'x', t.value, line)}", line)
        c.close(line)
        c.close(line)
        self.out.lines += c.lines
        return name

    def helper(self, t, line: int) -> str:
        key = show(t)
        if key in self.made:
            return self.made[key]
        ctx, q = self.ctx, self.ctx.q
        name = ctx.fresh("read")
        self.made[key] = name
        c = Code()
        c.open(ctx.helper_head(name, t, f"{q}Decode", f"d: {q}Decoder", key), line)
        if isinstance(t, (TList, TMap)):
            c(f"var xs: {key} = {'[]' if isinstance(t, TList) else '{}'}", line)
            c(f"{self.fill(t, line)}(d, xs)", line)
            c("return xs", line)
        else:  # Option: null is None
            inner = t.args[0]
            c("if d.null() { return None }", line)
            c(f"return Some({self.let(c, 'x', inner, line)})", line)
        c.close(line)
        self.out.lines += c.lines
        return name


def derive_decode(ctx: Ctx, c: Code):
    d, q = ctx.decl, ctx.q
    helpers = Code()
    r = Reader(ctx, helpers)
    t = ctx.self_type()
    c.open(ctx.impl_head(ctx.trait), ctx.line)
    c.open(f"fn decode(d: {q}Decoder) -> {t}", ctx.line)
    if hasattr(d, "fields"):
        decode_struct(ctx, c, r)
    else:
        decode_enum(ctx, c, r)
    c.close(ctx.line)
    c.close(ctx.line)
    c.lines += helpers.lines


def decode_struct(ctx: Ctx, c: Code, r: Reader):
    """When every field has an empty value, the struct is made empty first and its fields set as members are read,
    as one would write it by hand; otherwise each field is read into a local (an Option for a struct, enum or type
    parameter field) and the struct is made at the end. Required members seen are bits of one int, checked once."""
    d = ctx.decl
    members = []  # (field, type, line, opts, empty value or None, bit or None)
    names: dict = {}
    bits = 0
    for name, t, line in d.fields:
        o = member_opts(ctx, name, d.field_attrs, True)
        check_type(ctx, t, f"field {name}", line)
        if not o.skip:
            if o.name in names:
                ctx.err(f"fields {names[o.name]} and {name} are both {quote(o.name)} in JSON", line)
            names[o.name] = name
        if o.skip or o.default or is_option(t) or isinstance(t, (TList, TMap)):
            empty = zero(ctx, t, f"field {name}", line)
        elif isinstance(t, TName) and t.name in ZERO and not t.args:
            empty = ZERO[t.name]
        else:  # a struct, an enum or a type parameter: no empty value to start from
            empty = None
        bit = None
        if not (o.skip or o.default or is_option(t)):
            bit, bits = bits, bits + 1
        members.append((name, t, line, o, empty, bit))
    whole = all(m[4] is not None for m in members)
    if whole:
        init = ", ".join(f"{name}: {empty}" for name, _, _, _, empty, _ in members)
        c(f"var r = {ctx.self_type() if d.tparams else d.name} {{ {init} }}", ctx.line)
    else:
        for name, t, line, _o, empty, _bit in members:
            if empty is not None:
                c(f"var f_{name}: {show(t)} = {empty}", line)
            else:
                c(f"var f_{name}: Option<{show(t)}> = None", line)
    words = (bits + 62) // 63  # one int per 63 required members
    for w in range(words):
        c(f"var seen{w} = 0", ctx.line)
    c("d.begin_object()", ctx.line)
    c.open("while d.more_in_object()", ctx.line)
    c("let k = d.key()", ctx.line)
    first = True
    for name, t, line, o, empty, bit in members:
        if o.skip:
            continue
        c.open(f"{'if' if first else '} else if'} k == {quote(o.name)}", line)
        first = False
        target = f"r.{name}" if whole else f"f_{name}"
        if isinstance(t, (TList, TMap)):
            c(f"{r.fill(t, line)}(d, {target})", line)
        else:
            r.read_into(c, t, target, line, "Some" if empty is None else "")
        if bit is not None:
            c(f"seen{bit // 63} = seen{bit // 63} | {1 << (bit % 63)}", line)
        c.depth -= 1
    if first:
        c("d.skip()", ctx.line)
    else:
        c.open("} else", ctx.line)
        c("d.skip()", ctx.line)
        c.close(ctx.line)
    c.close(ctx.line)
    for w in range(words):
        n = min(63, bits - 63 * w)
        c.open(f"if seen{w} != {(1 << n) - 1}", ctx.line)
        for _name, _t, line, o, _empty, bit in members:
            if bit is not None and bit // 63 == w:
                c(f"if seen{w} & {1 << (bit % 63)} == 0 {{ d.missing({quote(o.name)}) }}", line)
        c.close(ctx.line)
    if whole:
        c("return r", ctx.line)
        return
    parts = []
    for name, t, line, _o, empty, _bit in members:
        if empty is None:
            parts.append(f"{name}: {r_take(ctx, r, t, line)}(f_{name}, d)")
        else:
            parts.append(f"{name}: f_{name}")
    c(f"return {d.name} {{ {', '.join(parts)} }}", ctx.line)


def r_take(ctx: Ctx, r: Reader, t, line: int) -> str:
    """A helper that unwraps a field read as an Option; when it was missing, the decoder has already failed, and
    reading from it gives the type's empty value."""
    key = ("take", show(t))
    if key in r.made:
        return r.made[key]
    name = ctx.fresh("take")
    r.made[key] = name
    q, ty = ctx.q, show(t)
    c = Code()
    c.open(ctx.helper_head(name, t, f"{q}Decode", f"o: Option<{ty}>, d: {q}Decoder", ty), line)
    c.open("match o", line)
    c("Some(v) => return v", line)
    c("None => { }", line)
    c.close(line)
    c(f"let z: {ty} = {q}read(d)", line)
    c("return z", line)
    c.close(line)
    r.out.lines += c.lines
    return name


def decode_enum(ctx: Ctx, c: Code, r: Reader):
    d = ctx.decl
    if not d.variants:
        ctx.err(f"{d.name} has no variants, so there is nothing to read")
    vs = []
    names: dict = {}
    for name, types, line in d.variants:
        o = member_opts(ctx, name, d.variant_attrs, False)
        if o.name in names:
            ctx.err(f"variants {names[o.name]} and {name} are both {quote(o.name)} in JSON", line)
        names[o.name] = name
        for i, t in enumerate(types):
            check_type(ctx, t, f"value {i + 1} of {name}", line)
        vs.append((name, types, line, o))
    every = ", ".join(quote(o.name) for _, _, _, o in vs)
    c.open("if d.peek() == 34", ctx.line)
    c("let name = d.str()", ctx.line)
    for name, types, line, o in vs:
        if not types:
            c(f"if name == {quote(o.name)} {{ return {d.name}.{name} }}", line)
    c(
        f'd.fail("unknown variant " + {q_json(ctx)}quote(name) + " of {d.name} (expected one of {esc(every)})")',
        ctx.line,
    )
    c.close(ctx.line, " else {")
    c.depth += 1
    c("d.begin_object()", ctx.line)
    c.open("if d.more_in_object()", ctx.line)
    c("let name = d.key()", ctx.line)
    for name, types, line, o in vs:
        if not types:
            continue
        c.open(f"if name == {quote(o.name)}", line)
        if len(types) == 1:
            c(f"let a0: {show(types[0])} = {r.expr(types[0], line)[0]}", line)
        else:
            c("d.begin_array()", line)
            for i, t in enumerate(types):
                c(f'if !d.more_in_array() {{ d.fail("{d.name}.{name} needs {len(types)} values") }}', line)
                c(f"let a{i}: {show(t)} = {r.expr(t, line)[0]}", line)
            c(f'if d.more_in_array() {{ d.fail("{d.name}.{name} takes {len(types)} values") }}', line)
        c(f'if d.more_in_object() {{ d.fail("expected }} after the value of {name}") }}', line)
        c(f"return {d.name}.{name}({', '.join(f'a{i}' for i in range(len(types)))})", line)
        c.close(line)
    c(
        f'd.fail("unknown variant " + {q_json(ctx)}quote(name) + " of {d.name} (expected one of {esc(every)})")',
        ctx.line,
    )
    c.close(ctx.line, " else {")
    c.depth += 1
    c(f'd.fail("expected a variant of {d.name}")', ctx.line)
    c.close(ctx.line)
    c.close(ctx.line)
    # only after an error: the first variant, with empty values read from the failed decoder
    name, types, line, o = vs[0]
    for i, t in enumerate(types):
        c(f"let z{i}: {show(t)} = {r.expr(t, line)[0]}", line)
    c(f"return {d.name}.{name}" + (f"({', '.join(f'z{i}' for i in range(len(types)))})" if types else ""), ctx.line)


def q_json(ctx: Ctx) -> str:
    return ctx.q


def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def quote(s: str) -> str:
    """s as a Neuralese string literal."""
    out = []
    for ch in s:
        if ch in ('"', "\\"):
            out.append("\\" + ch)
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20:
            out.append(f"\\u{{{ord(ch):x}}}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


register("std.json.Encode", derive_encode, attrs=("json",))
register("std.json.Decode", derive_decode, attrs=("json",))
