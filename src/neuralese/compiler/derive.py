"""@derive: impls the compiler writes from a struct's fields or an enum's variants.

  @derive(Eq, Ord)
  struct Version { major: int, minor: int }

Each derive is a function from the declaration to Neuralese source for an `impl Trait for Type` and any helper
functions it needs. The source is parsed like any other and added to the module before names are resolved, so the
checker and both back ends see ordinary code. Every generated line carries the line of the field, variant or
@derive it came from, so a type error in derived code points at the declaration that caused it.

A derive is registered under the program-wide name of its trait ("Eq", "std.json.Encode") and says which field and
variant attributes it reads (@json(...) for the JSON derives). An attribute no derive on the declaration reads is an
error, so a misspelled one is not silently ignored.
"""

from __future__ import annotations

from dataclasses import fields as dc_fields

from .syntax import Node, SyntaxErr, TFn, TList, TMap, TName, parse

PRELUDE_TRAITS = ("Eq", "Ord")


class DeriveErr(SyntaxErr):
    pass


class Code:
    """Generated source, one line at a time, each line tagged with the source line it came from."""

    def __init__(self):
        self.lines: list[tuple[str, int]] = []
        self.depth = 0

    def __call__(self, text: str, origin: int):
        self.lines.append(("    " * self.depth + text, origin))

    def open(self, text: str, origin: int):
        self(text + " {", origin)
        self.depth += 1

    def close(self, origin: int, after: str = ""):
        self.depth -= 1
        self("}" + after, origin)


class Ctx:
    """What a derive needs to know about where it runs.

    q: the prefix that names the trait's module from the module being expanded ("json." after `import std.json`,
    "" inside std.json itself or for a prelude trait). decl: the struct or enum. trait: the trait as written in the
    @derive. line: the line of the @derive."""

    def __init__(self, q: str, decl, trait: str, line: int):
        self.q, self.decl, self.trait, self.line = q, decl, trait, line
        self.helpers = 0

    def fresh(self, what: str) -> str:
        self.helpers += 1
        return f"__derive_{self.decl.name}_{what}_{self.helpers}"

    def self_type(self) -> str:
        d = self.decl
        return d.name + (f"<{', '.join(d.tparams)}>" if d.tparams else "")

    def impl_head(self, trait: str) -> str:
        """impl Trait for Type<T: Trait + its own bounds>."""
        d = self.decl
        if not d.tparams:
            return f"impl {trait} for {d.name}"
        ps = []
        for p in d.tparams:
            bs = list(d.bounds.get(p, []))
            if trait not in bs:
                bs.append(trait)
            ps.append(f"{p}: {' + '.join(bs)}")
        return f"impl {trait} for {d.name}<{', '.join(ps)}>"

    def params_in(self, t) -> list:
        """The declaration's type parameters that type t mentions, in declaration order."""
        seen: set = set()

        def walk(t):
            if isinstance(t, TName):
                if t.name in self.decl.tparams and not t.args:
                    seen.add(t.name)
                for a in t.args:
                    walk(a)
            elif isinstance(t, TList):
                walk(t.elem)
            elif isinstance(t, TMap):
                walk(t.key)
                walk(t.value)
            elif isinstance(t, TFn):
                for p in t.params:
                    walk(p)
                if t.ret is not None:
                    walk(t.ret)

        walk(t)
        return [p for p in self.decl.tparams if p in seen]

    def helper_head(self, name: str, t, bound: str, params: str, ret: str) -> str:
        """fn name<T: bound, ...>(params) -> ret, with the type parameters that t mentions."""
        ps = self.params_in(t)
        tps = f"<{', '.join(f'{p}: {bound}' for p in ps)}>" if ps else ""
        return f"fn {name}{tps}({params}) -> {ret}"

    def err(self, msg: str, line: int | None = None):
        raise DeriveErr(msg, line if line is not None else self.line)


def show(t) -> str:
    """A type as source text."""
    if isinstance(t, TName):
        return t.name + (f"<{', '.join(show(a) for a in t.args)}>" if t.args else "")
    if isinstance(t, TList):
        return f"[{show(t.elem)}]"
    if isinstance(t, TMap):
        return f"{{{show(t.key)}: {show(t.value)}}}"
    if isinstance(t, TFn):
        ret = f" -> {show(t.ret)}" if t.ret is not None else ""
        return f"fn({', '.join(show(p) for p in t.params)}){ret}"
    raise AssertionError(t)


def variant_pattern(name: str, n: int, prefix: str) -> str:
    return name + (f"({', '.join(f'{prefix}{i}' for i in range(n))})" if n else "")


# Eq and Ord


def is_option(t) -> bool:
    return isinstance(t, TName) and t.name == "Option" and len(t.args) == 1


class Compare:
    """Equality and ordering of values of any field type: == and cmp where the language has them, and helper
    functions, made once per type, for lists, maps and Option, which have neither."""

    def __init__(self, ctx: Ctx, out: Code):
        self.ctx, self.out = ctx, out
        self.made: dict = {}

    def eq(self, t, a: str, b: str, line: int) -> str:
        """An expression that is true when a and b of type t are equal."""
        if not (isinstance(t, (TList, TMap)) or is_option(t)):
            return f"{a} == {b}"
        return f"{self.helper('eq', t, line)}({a}, {b})"

    def cmp(self, t, a: str, b: str, line: int) -> str:
        """An int expression: negative, zero or positive as a is below, equal to or above b."""
        if not (isinstance(t, TList) or is_option(t)):
            return f"{a}.cmp({b})"
        return f"{self.helper('cmp', t, line)}({a}, {b})"

    def helper(self, kind: str, t, line: int) -> str:
        key = (kind, show(t))
        if key in self.made:
            return self.made[key]
        name = self.ctx.fresh(kind)
        self.made[key] = name
        c = Code()
        ty = show(t)
        bound = "Eq" if kind == "eq" else "Ord"
        c.open(self.ctx.helper_head(name, t, bound, f"a: {ty}, b: {ty}", "bool" if kind == "eq" else "int"), line)
        if isinstance(t, TList):
            if kind == "eq":
                c("if a.len() != b.len() { return false }", line)
                c.open("for i in 0..a.len()", line)
                c(f"if !({self.eq(t.elem, 'a[i]', 'b[i]', line)}) {{ return false }}", line)
                c.close(line)
                c("return true", line)
            else:
                c("var n = a.len()", line)
                c("if b.len() < n { n = b.len() }", line)
                c.open("for i in 0..n", line)
                c(f"let c = {self.cmp(t.elem, 'a[i]', 'b[i]', line)}", line)
                c("if c != 0 { return c }", line)
                c.close(line)
                c("return a.len().cmp(b.len())", line)
        elif isinstance(t, TMap):
            c("if a.len() != b.len() { return false }", line)
            c.open("for k in a", line)
            c("if !b.has(k) { return false }", line)
            c(f"if !({self.eq(t.value, 'a[k]', 'b[k]', line)}) {{ return false }}", line)
            c.close(line)
            c("return true", line)
        else:  # Option: None is below every Some
            inner = t.args[0]
            c.open("match a", line)
            c.open("Some(x) =>", line)
            c.open("match b", line)
            if kind == "eq":
                c(f"Some(y) => return {self.eq(inner, 'x', 'y', line)}", line)
                c("None => return false", line)
            else:
                c(f"Some(y) => return {self.cmp(inner, 'x', 'y', line)}", line)
                c("None => return 1", line)
            c.close(line)
            c.close(line)
            c.open("None =>", line)
            c.open("match b", line)
            if kind == "eq":
                c("Some(_) => return false", line)
                c("None => return true", line)
            else:
                c("Some(_) => return -1", line)
                c("None => return 0", line)
            c.close(line)
            c.close(line)
            c.close(line)
            c("return " + ("false" if kind == "eq" else "0"), line)
        c.close(line)
        self.out.lines += c.lines
        return name


def derive_eq(ctx: Ctx, c: Code):
    d, t = ctx.decl, ctx.self_type()
    helpers = Code()
    cmp = Compare(ctx, helpers)
    c.open(ctx.impl_head("Eq"), ctx.line)
    c.open(f"fn eq(self, other: {t}) -> bool", ctx.line)
    if hasattr(d, "fields"):
        for name, ft, line in d.fields:
            c(f"if !({cmp.eq(ft, f'self.{name}', f'other.{name}', line)}) {{ return false }}", line)
        c("return true", ctx.line)
    else:
        c.open("match self", ctx.line)
        for name, types, line in d.variants:
            c.open(f"{variant_pattern(name, len(types), 'a')} =>", line)
            c.open("match other", line)
            if types:
                cond = " && ".join(f"({cmp.eq(ty, f'a{i}', f'b{i}', line)})" for i, ty in enumerate(types))
                c(f"{variant_pattern(name, len(types), 'b')} => return {cond}", line)
            else:
                c(f"{name} => return true", line)
            if len(d.variants) > 1:
                c("_ => return false", line)
            c.close(line)
            c.close(line)
        c.close(ctx.line)
        c("return false", ctx.line)
    c.close(ctx.line)
    c.close(ctx.line)
    c.lines += helpers.lines


def derive_ord(ctx: Ctx, c: Code):
    d, t = ctx.decl, ctx.self_type()
    helpers = Code()
    cmps = Compare(ctx, helpers)
    c.open(ctx.impl_head("Ord"), ctx.line)
    c.open(f"fn cmp(self, other: {t}) -> int", ctx.line)
    n = [0]

    def compare(ty, a: str, b: str, line: int):
        n[0] += 1
        c(f"let c{n[0]} = {cmps.cmp(ty, a, b, line)}", line)
        c(f"if c{n[0]} != 0 {{ return c{n[0]} }}", line)

    if hasattr(d, "fields"):
        for name, ft, line in d.fields:
            compare(ft, f"self.{name}", f"other.{name}", line)
        c("return 0", ctx.line)
    else:
        rank = ctx.fresh("rank")
        c("let ra = " + rank + "(self)", ctx.line)
        c("let rb = " + rank + "(other)", ctx.line)
        c("if ra != rb { return ra - rb }", ctx.line)
        c.open("match self", ctx.line)
        for name, types, line in d.variants:
            if not types:
                continue
            c.open(f"{variant_pattern(name, len(types), 'a')} =>", line)
            c.open("match other", line)
            c.open(f"{variant_pattern(name, len(types), 'b')} =>", line)
            for i, ty in enumerate(types):
                compare(ty, f"a{i}", f"b{i}", line)
            c.close(line)
            if len(d.variants) > 1:
                c("_ => return 0", line)
            c.close(line)
            c.close(line)
        if any(not types for _, types, _ in d.variants):
            c("_ => return 0", ctx.line)
        c.close(ctx.line)
        c("return 0", ctx.line)
        c.close(ctx.line)
        c.close(ctx.line)
        # the variant's position, for ordering different variants
        tps = f"<{', '.join(d.tparams)}>" if d.tparams else ""
        c.open(f"fn {rank}{tps}(v: {t}) -> int", ctx.line)
        c.open("match v", ctx.line)
        for i, (name, types, line) in enumerate(d.variants):
            pat = name + (f"({', '.join('_' for _ in types)})" if types else "")
            c(f"{pat} => return {i}", line)
        c.close(ctx.line)
        c("return 0", ctx.line)
        c.close(ctx.line)
        c.lines += helpers.lines
        return
    c.close(ctx.line)
    c.close(ctx.line)
    c.lines += helpers.lines


class Derive:
    def __init__(self, gen, attrs=(), structs=True, enums=True):
        self.gen, self.attrs, self.structs, self.enums = gen, set(attrs), structs, enums


DERIVES: dict[str, Derive] = {
    "Eq": Derive(derive_eq),
    "Ord": Derive(derive_ord),
}


def register(trait: str, gen, attrs=(), structs=True, enums=True):
    """Add a derive for the trait with this program-wide name."""
    DERIVES[trait] = Derive(gen, attrs, structs, enums)


def _remap(node, origins: list[int]):
    """Give every node of generated code the source line its generated line came from."""
    seen = set()

    def walk(x):
        if isinstance(x, Node):
            if id(x) in seen:
                return
            seen.add(id(x))
            if 0 < x.line <= len(origins):
                x.line = origins[x.line - 1]
            for f in dc_fields(x):
                walk(getattr(x, f.name))
        elif isinstance(x, (list, tuple)):
            for y in x:
                walk(y)
        elif isinstance(x, dict):
            for y in x.values():
                walk(y)

    walk(node)


def expand(m):
    """Add the impls every @derive in module m asks for, and check its attributes."""
    prog = m.prog
    for d in prog.structs + prog.enums:
        derives = []
        for a in d.attrs:
            if a.name != "derive":
                raise DeriveErr(
                    f"unknown attribute @{a.name} on {d.name} (a struct or enum takes @derive(...))", a.line
                )
            if not a.args:
                raise DeriveErr("@derive needs the traits to derive, as in @derive(Eq)", a.line)
            for key, kind, value in a.args:
                if kind != "name" or key is not None:
                    raise DeriveErr("@derive takes trait names, as in @derive(Eq, json.Encode)", a.line)
                derives.append((value, a.line))
        is_struct = hasattr(d, "fields")
        member_attrs = d.field_attrs if is_struct else d.variant_attrs
        if not derives:
            for name, attrs in member_attrs.items():
                raise DeriveErr(
                    f"@{attrs[0].name} on {name} is read by a derive, and {d.name} has no @derive", attrs[0].line
                )
            continue
        read: set = set()
        done: set = set()
        code = Code()
        for written, line in derives:
            key, q = _trait_key(m, written, line)
            if key in done:
                raise DeriveErr(f"{written} is derived twice for {d.name}", line)
            done.add(key)
            dv = DERIVES.get(key)
            if dv is None:
                known = ", ".join(sorted(_shown(k) for k in DERIVES))
                raise DeriveErr(f"{written} cannot be derived (derivable traits: {known})", line)
            if (is_struct and not dv.structs) or (not is_struct and not dv.enums):
                raise DeriveErr(f"{written} can be derived for {'enums' if is_struct else 'structs'} only", line)
            read |= dv.attrs
            dv.gen(Ctx(q, d, written, line), code)
        for name, attrs in member_attrs.items():
            for a in attrs:
                if a.name not in read:
                    raise DeriveErr(
                        f"no derive on {d.name} reads @{a.name} (on {name}); derive a trait that uses it or remove it",
                        a.line,
                    )
        text = "\n".join(t for t, _ in code.lines)
        try:
            got = parse(text)
        except SyntaxErr as e:  # a bug in a derive; show the generated code
            raise DeriveErr(f"derived code for {d.name} does not parse ({e.msg}):\n{text}", d.line) from None
        _remap(got, [o for _, o in code.lines])
        prog.funcs += got.funcs
        prog.methods += got.methods
        prog.trait_impls += got.trait_impls
        for f in got.funcs:
            m.funcs[f.name] = f


def _shown(key: str) -> str:
    return key.rsplit(".", 2)[-2] + "." + key.rsplit(".", 1)[-1] if key.startswith("std.") else key


def _trait_key(m, written: str, line: int) -> tuple[str, str]:
    """A trait as written in @derive -> (its program-wide name, the prefix that reaches its module from m)."""
    if "." in written:
        alias, name = written.rsplit(".", 1)
        target = m.aliases.get(alias)
        if target is None:
            raise DeriveErr(f"unknown module {alias!r} in @derive({written}) (add import {alias})", line)
        return f"{target.prefix}.{name}", alias + "."
    if written in m.traits:
        return (f"{m.prefix}.{written}" if m.prefix else written), ""
    return written, ""


from . import derive_json  # noqa: E402, F401  (registers std.json's derives)
