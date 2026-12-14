"""Modules: one .nls file is one module.

  import geometry               # geometry.nls next to the importing file (or in std/)
  import util.text as t         # util/text.nls, used as t.join(...)

Only declarations marked `pub` can be used from another module; inside a module everything is visible. Every
module's names are given its path as a prefix ("util.text.join") and all modules are merged into one program, so
the checker and the C generator see one program and generics, methods and memory work across modules unchanged.
The main file keeps its names as written.
"""

from __future__ import annotations

import os

from . import syntax
from .derive import expand
from .syntax import (
    Assign,
    Binary,
    Call,
    Element,
    Embed,
    ExprStmt,
    Field,
    ForEach,
    ForRange,
    If,
    Index,
    Invoke,
    Lambda,
    Let,
    ListLit,
    MapLit,
    Match,
    Method,
    MFor,
    MIf,
    Name,
    Program,
    PVariant,
    Return,
    StructLit,
    SyntaxErr,
    TFn,
    TList,
    TMap,
    Try,
    Unary,
    While,
    parse,
)


def _std_dir() -> str:
    """The standard library: NEURALESE_STD if set, else lib/std shipped inside the installed package, else lib/std
    at the root of a source checkout."""
    if os.environ.get("NEURALESE_STD"):
        return os.path.abspath(os.environ["NEURALESE_STD"])
    pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    shipped = os.path.join(pkg, "lib", "std")
    return shipped if os.path.isdir(shipped) else os.path.normpath(os.path.join(pkg, "..", "..", "lib", "std"))


STD = _std_dir()


class ModuleErr(SyntaxErr):
    pass


class Module:
    def __init__(self, prefix: str, path: str, prog: Program, pkg=None):
        self.prefix, self.path, self.prog = prefix, path, prog
        self.pkg = pkg  # the package this module belongs to (None outside a project)
        self.types = {d.name: d for d in prog.structs + prog.enums}
        self.funcs = {f.name: f for f in prog.funcs}
        self.traits = {t.name: t for t in prog.traits}
        self.components = {c.name: c for c in prog.components}
        self.aliases: dict[str, Module] = {}

    def full(self, name: str) -> str:
        f = self.funcs.get(name)
        if f is not None and f.extern:  # C functions keep their C name
            return name
        return f"{self.prefix}.{name}" if self.prefix else name


def _package_prefix(pkg, found: str) -> str:
    """A dependency's module is named after its package and its path under src/: jsonx/src/jsonx.nls is jsonx,
    jsonx/src/parse.nls is jsonx.parse."""
    rel = os.path.splitext(os.path.relpath(found, pkg.src))[0].split(os.sep)
    return pkg.name if rel == [pkg.name] else ".".join([pkg.name, *rel])


def load(src: str, path: str | None = None, packages=None) -> Program:
    """Parse the main source and every module it imports (transitively) into one program. `packages` (from
    neuralese.pkg) is the project and the packages it builds with; without it, imports are found next to the
    importing file and in std."""
    syntax.FILES[:] = [os.path.basename(path) if path else "<main>"]
    root = os.path.dirname(os.path.abspath(path)) if path else os.getcwd()
    project = packages.root if packages else None
    main = Module("", os.path.abspath(path) if path else "<main>", parse(src), project)
    by_path: dict[str, Module] = {}
    order = [main]
    todo = [main]
    while todo:
        m = todo.pop()
        here = os.path.dirname(m.path) if m.prefix or path else root
        for dotted, alias, line in m.prog.imports:
            parts = dotted.split(".")
            rel = os.path.join(*parts) + ".nls"
            pkg = m.pkg
            if pkg is None or pkg is project:
                cands = [os.path.join(here, rel), os.path.join(root, rel)]
                if pkg is not None:
                    cands.append(os.path.join(pkg.src, rel))
            else:
                cands = [os.path.join(here, rel), os.path.join(pkg.src, rel)]
            if dotted.startswith("std."):
                cands.append(os.path.join(STD, *parts[1:]) + ".nls")
            local = next((os.path.abspath(c) for c in cands if os.path.isfile(c)), None)
            owner = pkg
            if pkg is not None and parts[0] in pkg.deps:
                if local is not None:
                    raise ModuleErr(
                        f"import {dotted}: {os.path.relpath(local, root)} has the same name as the dependency "
                        f"{parts[0]}; rename the file",
                        line,
                    )
                owner = packages.by_name[parts[0]]
                rel = os.path.join(*(parts[1:] or parts[:1])) + ".nls"
                local = os.path.join(owner.src, rel)
                if not os.path.isfile(local):
                    raise ModuleErr(f"cannot find module {dotted} (package {owner.name} has no src/{rel})", line)
                local = os.path.abspath(local)
            found = local
            if found is None:
                if pkg is not None and parts[0] in packages.by_name and parts[0] != pkg.name:
                    raise ModuleErr(
                        f"cannot import {dotted}: {parts[0]} is not a dependency of {pkg.name}; add it to "
                        f"[dependencies] in {pkg.name}'s neuralese.toml",
                        line,
                    )
                raise ModuleErr(f"cannot find module {dotted} (looked for {rel})", line)
            if alias in m.aliases:
                raise ModuleErr(f"two imports are named {alias}; use import ... as another_name", line)
            if found.startswith(STD + os.sep):
                owner = None
            if found not in by_path:
                if owner is not None and owner is not project:
                    prefix = _package_prefix(owner, found)
                    shown = f"{owner.name}/" + os.path.relpath(found, owner.root)
                else:
                    prefix = dotted
                    if packages and owner is project and parts[0] in packages.by_name:
                        raise ModuleErr(
                            f"module {dotted} has the same name as the package {parts[0]} this project builds with; "
                            "rename the file",
                            line,
                        )
                    shown = (
                        os.path.relpath(found, root)
                        if not found.startswith(STD)
                        else "std/" + os.path.relpath(found, STD)
                    )
                syntax.FILES.append(shown)
                base = (len(syntax.FILES) - 1) * syntax.FILE_STRIDE
                with open(found, encoding="utf-8") as f:
                    prog = parse(f.read(), base)
                by_path[found] = Module(prefix, found, prog, owner)
                order.append(by_path[found])
                todo.append(by_path[found])
            m.aliases[alias] = by_path[found]
    for m in order:
        expand(m)
    for m in order:
        Resolver(m).run()
    out = Program([], [], line=1)
    externs = {}
    for m in order:
        out.structs += m.prog.structs
        out.enums += m.prog.enums
        for f in m.prog.funcs:
            if f.extern:  # one C function, however many modules declare it
                if f.name in externs:
                    continue
                externs[f.name] = f
            out.funcs.append(f)
        out.methods += m.prog.methods
        out.traits += m.prog.traits
        out.trait_impls += m.prog.trait_impls
        out.components += m.prog.components
    return out


class Resolver:
    """Rewrites one module's names to their program-wide form and checks pub across modules."""

    def __init__(self, m: Module):
        self.m = m
        self.tparams: set = set()
        self.vars: set = set()

    def err(self, msg, line):
        raise ModuleErr(msg, line)

    def run(self):
        m = self.m
        for d in m.prog.structs + m.prog.enums:
            self.tparams = set(d.tparams)
            d.bounds = self.bounds(d.bounds, d.line)
            if d in m.prog.structs:
                d.fields = [(n, self.type(t), ln) for n, t, ln in d.fields]
            else:
                d.variants = [(n, [self.type(t) for t in ts], ln) for n, ts, ln in d.variants]
        for f in m.prog.funcs + m.prog.methods:
            if f.owner is not None:
                if f.owner in ("int", "float", "bool", "str", "bytes"):
                    self.err(
                        f"methods cannot be added to {f.owner} directly; declare a trait and write impl Trait for "
                        f"{f.owner}",
                        f.line,
                    )
                if f.owner not in m.types:
                    self.err(
                        f"impl for {f.owner}: methods can only be added in the module that declares the type", f.line
                    )
                self.tparams = set(f.owner_params)
            else:
                self.tparams = set(f.tparams)
            self.function(f)
        for t in m.prog.traits:
            self.tparams = set()
            t.supers = [self.trait_name(s, t.line) for s in t.supers]
            for f in t.methods:
                self.function(f)
        for ti in m.prog.trait_impls:
            trait_local, owner_local = ti.trait in m.traits, ti.owner in m.types
            ti.trait = self.trait_name(ti.trait, ti.line)
            if not trait_local and not owner_local and ti.owner not in ("int", "float", "bool", "str", "bytes"):
                self.err(
                    f"impl {ti.trait} for {ti.owner}: a trait can only be implemented in the module that declares "
                    "the trait or the type",
                    ti.line,
                )
            if not trait_local and ti.owner in ("int", "float", "bool", "str", "bytes"):
                self.err(
                    f"impl {ti.trait} for {ti.owner}: only traits declared in this module can be added to {ti.owner}",
                    ti.line,
                )
            self.tparams = set(ti.owner_params)
            ti.owner_bounds = self.bounds(ti.owner_bounds, ti.line)
            for f in ti.methods:
                self.function(f)
            ti.owner = self.type_name(ti.owner, ti.line)
            for f in ti.methods:
                f.owner, f.trait, f.owner_bounds = ti.owner, ti.trait, ti.owner_bounds
        for d in m.prog.structs + m.prog.enums:
            d.name = m.full(d.name)
        for f in m.prog.funcs:
            f.name = m.full(f.name)  # (unchanged for extern functions)
        for f in m.prog.methods:
            f.owner = m.full(f.owner)
        for t in m.prog.traits:
            t.name = m.full(t.name)
            for f in t.methods:
                f.trait = t.name
        for c in m.prog.components:
            self.component(c)
        for c in m.prog.components:
            c.name = m.full(c.name)

    def component(self, c):
        """Resolve one component in place: its props, state, lets, functions, handlers and view."""
        m = self.m
        self.tparams = set()
        base = (
            {n for n, _, _, _ in c.params}
            | {s.name for s in c.states}
            | {s.name for s in c.lets}
            | {f.name for f in c.funcs}
        )
        for alias in m.aliases:
            if alias in base:
                self.err(f"{alias!r} is the name of an imported module; give it another name", c.line)
        self.vars = set()
        c.params = [(n, self.type(t), self.expr(d) if d is not None else None, ln) for n, t, d, ln in c.params]
        self.vars = base
        for s in c.states:
            s.type = self.type(s.type)
            s.value = self.expr(s.value)
        c.lets = [self.stmt(s) for s in c.lets]
        for f in c.funcs:
            self.vars = base | self.declared(f)
            f.params = [(n, self.type(t)) for n, t in f.params]
            f.ret = self.type(f.ret) if f.ret is not None else None
            f.body = self.body(f.body)
            f.module = m.prefix
        for h in c.handlers:
            self.vars = base | self.declared_in(h.body)
            h.body = self.body(h.body)
        self.vars = base
        c.view = self.markup(c.view)
        c.module = m.prefix

    def markup(self, nodes):
        for n in nodes:
            if isinstance(n, Element):
                if n.tag[:1].isupper() or "." in n.tag:
                    n.tag = self.component_name(n.tag, n.line)
                n.attrs = [(a, self.expr(v), ln) for a, v, ln in n.attrs]
                self.markup(n.children)
            elif isinstance(n, Embed):
                n.expr = self.expr(n.expr)
            elif isinstance(n, MIf):
                n.cond = self.expr(n.cond)
                self.markup(n.then)
                self.markup(n.other)
            elif isinstance(n, MFor):
                n.seq = self.expr(n.seq)
                n.hi = self.expr(n.hi) if n.hi is not None else None
                saved = self.vars
                self.vars = self.vars | {n.var}
                self.markup(n.body)
                self.vars = saved
        return nodes

    def component_name(self, name: str, line: int) -> str:
        """<Card> or <ui.Card> -> the component's program-wide name."""
        if "." in name:
            alias, rest = name.rsplit(".", 1)
            if alias not in self.m.aliases:
                self.err(f"unknown module {alias!r} in <{name}> (add import {alias})", line)
            mod = self.m.aliases[alias]
            d = mod.components.get(rest)
            if d is None:
                self.err(f"module {alias} has no component {rest!r}", line)
            if not d.pub:
                self.err(f"{alias}.{rest} is private to {alias}; mark it pub to use it here", line)
            return mod.full(rest)
        return self.m.full(name) if name in self.m.components else name

    def function(self, f):
        """Resolve one function, method or trait method in place."""
        m = self.m
        f.bounds = self.bounds(f.bounds, f.line)
        f.owner_bounds = self.bounds(f.owner_bounds, f.line)
        self.tparams = self.tparams | set(f.tparams)
        self.vars = self.declared(f)
        for alias in m.aliases:
            if alias in self.vars:
                self.err(f"{alias!r} is the name of an imported module; give the variable another name", f.line)
        f.params = [(n, self.type(t)) for n, t in f.params]
        f.ret = self.type(f.ret) if f.ret is not None else None
        if f.body is not None:
            f.body = [self.stmt(s) for s in f.body]
        f.module = m.prefix

    def bounds(self, bounds: dict, line: int) -> dict:
        return {p: [self.trait_name(t, line) for t in ts] for p, ts in bounds.items()}

    def trait_name(self, name: str, line: int) -> str:
        """A trait as written (Show, shapes.Show) -> its program-wide name. Built-in traits keep their names."""
        if "." in name:
            alias, rest = name.rsplit(".", 1)
            if alias not in self.m.aliases:
                self.err(f"unknown module {alias!r} (add import {alias})", line)
            return self.member(alias, rest, line, "trait")
        return self.m.full(name) if name in self.m.traits else name

    def declared(self, f) -> set:
        return {n for n, _ in f.params} | {"self"} | self.declared_in(f.body or [])

    def declared_in(self, body) -> set:
        names = set()

        def walk(body):
            for s in body:
                if isinstance(s, Let):
                    names.add(s.name)
                elif isinstance(s, (ForRange, ForEach)):
                    names.add(s.var)
                    walk(s.body)
                elif isinstance(s, If):
                    walk(s.then)
                    walk(s.other)
                elif isinstance(s, While):
                    walk(s.body)
                elif isinstance(s, Match):
                    for p, b in s.arms:
                        if isinstance(p, PVariant):
                            names.update(p.binds)
                        walk(b)

        walk(body)
        return names

    # names ----------------------------------------------------------------------------------------------------------
    def member(self, alias: str, name: str, line: int, kind: str):
        """alias.name -> the program-wide name, if alias is an imported module and name is pub there."""
        mod = self.m.aliases[alias]
        if kind == "value":  # geometry.area as a value, or geometry.Shape
            kind = "fn" if name in mod.funcs else "type"
        if kind == "trait":
            d = mod.traits.get(name)
            if d is None:
                self.err(f"module {alias} has no trait {name!r}", line)
            if not d.pub:
                self.err(f"{alias}.{name} is private to {alias}; mark it pub to use it here", line)
            return mod.full(name)
        d = mod.types.get(name) if kind == "type" else mod.funcs.get(name)
        if d is None:
            other = mod.funcs.get(name) if kind == "type" else mod.types.get(name)
            what = "function" if kind == "fn" else "type"
            self.err(
                f"module {alias} has no {what} {name!r}"
                + (f" ({name} is a {'type' if kind == 'fn' else 'function'})" if other else ""),
                line,
            )
        if not d.pub:
            self.err(f"{alias}.{name} is private to {alias}; mark it pub to use it here", line)
        return mod.full(name)

    def type_name(self, name: str, line: int) -> str:
        if "." in name:
            alias, rest = name.rsplit(".", 1)
            if alias not in self.m.aliases:
                self.err(f"unknown module {alias!r} (add import {alias})", line)
            return self.member(alias, rest, line, "type")
        if name in self.tparams:
            return name
        return self.m.full(name) if name in self.m.types else name

    def type(self, t):
        if t is None:
            return None
        if isinstance(t, TFn):
            t.params = [self.type(p) for p in t.params]
            t.ret = self.type(t.ret)
        elif isinstance(t, TList):
            t.elem = self.type(t.elem)
        elif isinstance(t, TMap):
            t.key, t.value = self.type(t.key), self.type(t.value)
        else:
            t.name = self.type_name(t.name, t.line)
            t.args = [self.type(a) for a in t.args]
        return t

    def is_module(self, e) -> bool:
        return isinstance(e, Name) and e.id in self.m.aliases and e.id not in self.vars

    # statements and expressions -------------------------------------------------------------------------------------
    def body(self, b):
        return [self.stmt(s) for s in b]

    def stmt(self, s):
        if isinstance(s, Let):
            s.type = self.type(s.type)
            s.value = self.expr(s.value)
        elif isinstance(s, Assign):
            s.target, s.value = self.expr(s.target), self.expr(s.value)
        elif isinstance(s, If):
            s.cond, s.then, s.other = self.expr(s.cond), self.body(s.then), self.body(s.other)
        elif isinstance(s, While):
            s.cond, s.body = self.expr(s.cond), self.body(s.body)
        elif isinstance(s, ForRange):
            s.lo, s.hi, s.body = self.expr(s.lo), self.expr(s.hi), self.body(s.body)
        elif isinstance(s, ForEach):
            s.seq, s.body = self.expr(s.seq), self.body(s.body)
        elif isinstance(s, Return):
            s.value = self.expr(s.value) if s.value is not None else None
        elif isinstance(s, ExprStmt):
            s.expr = self.expr(s.expr)
        elif isinstance(s, Match):
            s.subject = self.expr(s.subject)
            s.arms = [(p, self.body(b)) for p, b in s.arms]
        return s

    def expr(self, e):
        if isinstance(e, Name):
            if e.id not in self.vars and (e.id in self.m.types or e.id in self.m.funcs):  # Shape.Circle, f as a value
                e.id = self.m.full(e.id)
            return e
        if isinstance(e, Lambda):
            saved = self.vars
            self.vars = self.vars | {n for n, _ in e.params} | self.declared_in(e.body)
            e.params = [(n, self.type(t)) for n, t in e.params]
            e.ret = self.type(e.ret)
            e.body = self.body(e.body)
            self.vars = saved
            return e
        if isinstance(e, Invoke):
            e.f = self.expr(e.f)
            e.args = [self.expr(a) for a in e.args]
            return e
        if isinstance(e, Call):
            e.args = [self.expr(a) for a in e.args]
            if e.fn in self.m.funcs and e.fn not in self.vars:
                e.fn = self.m.full(e.fn)
            return e
        if isinstance(e, Method):
            e.args = [self.expr(a) for a in e.args]
            if self.is_module(e.obj):  # geometry.area(x)
                c = Call(self.member(e.obj.id, e.name, e.line, "fn"), e.args, line=e.line)
                return c
            e.obj = self.expr(e.obj)
            return e
        if isinstance(e, Field):
            if self.is_module(e.obj):  # geometry.Shape (in geometry.Shape.X), geometry.area
                return Name(self.member(e.obj.id, e.name, e.line, "value"), line=e.line)
            e.obj = self.expr(e.obj)
            return e
        if isinstance(e, StructLit):
            e.name = self.type_name(e.name, e.line)
            e.fields = [(n, self.expr(v)) for n, v in e.fields]
            return e
        if isinstance(e, Unary):
            e.a = self.expr(e.a)
        elif isinstance(e, Binary):
            e.a, e.b = self.expr(e.a), self.expr(e.b)
        elif isinstance(e, Index):
            e.obj, e.idx = self.expr(e.obj), self.expr(e.idx)
        elif isinstance(e, ListLit):
            e.items = [self.expr(x) for x in e.items]
        elif isinstance(e, MapLit):
            e.pairs = [(self.expr(k), self.expr(v)) for k, v in e.pairs]
        elif isinstance(e, Try):
            e.a = self.expr(e.a)
        return e
