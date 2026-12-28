"""Parser: tokens to the syntax tree of a program.

Programs (as opposed to version 0 tensor kernels) are made of structs and functions, and start at `fn main()`.

  struct Point { x: float, y: float }

  fn norm(p: Point) -> float {
      return sqrt(p.x * p.x + p.y * p.y)
  }

  fn main() {
      var pts: [Point] = []
      for i in 0..3 { pts.push(Point { x: float(i), y: 1.0 }) }
      for p in pts { print(norm(p)) }
  }

Statements end at a newline or ";". Inside (), [] and the {} of a literal newlines are ignored, also before the
closing bracket. Comments start with "#".
"""

from __future__ import annotations

from .lexer import Tok, lex
from .nodes import (
    Assign,
    Attr,
    Binary,
    Break,
    Call,
    Component,
    Continue,
    Element,
    Embed,
    Enum,
    ExprStmt,
    Field,
    ForEach,
    ForRange,
    Func,
    Handler,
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
    MFor,
    MIf,
    Name,
    PLit,
    Program,
    PVariant,
    PWild,
    Return,
    State,
    Struct,
    StructLit,
    Text,
    TFn,
    TList,
    TMap,
    TName,
    Trait,
    TraitImpl,
    Try,
    Unary,
    While,
)
from .source import FILE_STRIDE, SyntaxErr

PREC = [
    ("||",),
    ("&&",),
    ("==", "!="),
    ("<", ">", "<=", ">="),
    ("|",),
    ("^",),
    ("&",),
    ("<<", ">>", ">>>"),
    ("+", "-"),
    ("*", "/", "%", "@"),
]
ASSIGN_OPS = ("=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=", ">>>=")


# How deep the tree of a program may be, as in compiler/parser.nls: a bracket, a call, a type or a match inside another
# counts 2; a statement in a block, or one more operator or method in a chain, counts 1.
MAX_TREE = 1000
TOO_DEEP = "nested too deeply, or too long for one expression: split it into smaller parts"


class Parser:
    def __init__(self, src: str, base: int = 0):
        self.toks = lex(src, base)
        self.i = 0
        self.depth = 0  # inside ( or [ newlines are skipped
        self.trait_sig = False  # parsing a trait: methods may end without a body
        self.level = 0  # how deep the parser is in the tree
        self.tall = 0  # how deep the part it has just read goes below that

    def peek(self, k: int = 0) -> Tok:
        j, seen = self.i, 0
        while True:
            while self.depth and self.toks[j].kind == "nl":
                j += 1
            if seen == k:
                return self.toks[j]
            j += 1
            seen += 1

    def next(self) -> Tok:
        while self.depth and self.toks[self.i].kind == "nl":
            self.i += 1
        t = self.toks[self.i]
        self.i += 1
        return t

    def at(self, text: str, k: int = 0) -> bool:
        t = self.peek(k)
        return t.kind in ("op", "kw") and t.text == text

    def error(self, msg: str, t: Tok | None = None):
        t = t or self.peek()
        raise SyntaxErr(msg, t.line, t.col)

    def show(self, t: Tok) -> str:
        return {"nl": "the end of the line", "eof": "the end of the file"}.get(t.kind, repr(t.text))

    def down(self, w: int) -> int:
        """Goes w levels down before reading a part of the tree; up comes back, with what down gave."""
        beside, self.tall = self.tall, 0
        self.level += w
        if self.level > MAX_TREE:
            self.error(TOO_DEEP)
        return beside

    def up(self, w: int, beside: int):
        self.level -= w
        self.tall = max(self.tall + w, beside)

    def link(self, t: Tok):
        """What was read becomes the left part of a new node, at token t."""
        self.tall += 1
        if self.level + self.tall > MAX_TREE:
            self.error(TOO_DEEP, t)

    def expect(self, text: str) -> Tok:
        t = self.next()
        if t.text != text or t.kind not in ("op", "kw"):
            self.error(f"expected {text!r}, found {self.show(t)}", t)
        return t

    def close_angle(self) -> bool:
        """Takes the > that ends type arguments, if it is next. In Option<Option<int>> the lexer sees >> (and in
        Option<int>= it sees >=), so the first > is split off and the rest stays as the next token."""
        j = self.i
        while self.depth and self.toks[j].kind == "nl":
            j += 1
        t = self.toks[j]
        if t.kind != "op" or t.text not in (">", ">>", ">>>", ">=", ">>=", ">>>="):
            return False
        if t.text == ">":
            self.i = j + 1
            return True
        self.toks[j] = Tok("op", t.text[1:], t.line, t.col + 1)
        self.i = j
        return True

    def name(self) -> str:
        t = self.next()
        if t.kind != "name":
            self.error(f"expected a name, found {self.show(t)}", t)
        return t.text

    def skip_nl(self):
        while self.toks[self.i].kind == "nl" or (self.toks[self.i].kind == "op" and self.toks[self.i].text == ";"):
            self.i += 1

    def open(self, text):
        self.expect(text)
        self.depth += 1

    def close(self, text):
        self.expect(text)  # read while still inside, so a bracket on its own line is found
        self.depth -= 1

    # declarations
    def program(self) -> Program:
        structs, funcs, enums, methods, imports = [], [], [], [], []
        traits, trait_impls, components = [], [], []
        self.skip_nl()
        while self.peek().kind != "eof":
            t = self.peek()
            if self.at("import"):
                self.next()
                path = [self.name()]
                while self.at("."):
                    self.next()
                    path.append(self.name())
                alias = path[-1]
                if self.at("as"):
                    self.next()
                    alias = self.name()
                imports.append((".".join(path), alias, t.line))
                self.skip_nl()
                continue
            attrs = self.attrs()
            pub = False
            if self.at("pub"):
                self.next()
                pub = True
            if attrs and not (self.at("struct") or self.at("enum")):
                raise SyntaxErr(
                    "an attribute such as @derive(...) goes before a struct, an enum, a field or a variant",
                    attrs[0].line,
                )
            if self.at("struct"):
                structs.append(self.struct())
                structs[-1].pub, structs[-1].attrs = pub, attrs
            elif self.at("enum"):
                enums.append(self.enum())
                enums[-1].pub, enums[-1].attrs = pub, attrs
            elif self.at("trait"):
                traits.append(self.trait())
                traits[-1].pub = pub
            elif self.at("impl") and not pub:
                got = self.impl()
                if isinstance(got, TraitImpl):
                    trait_impls.append(got)
                else:
                    methods += got
            elif self.at("fn"):
                funcs.append(self.func())
                funcs[-1].pub = pub
            elif self.peek().kind == "name" and self.peek().text == "component" and self.peek(1).kind == "name":
                components.append(self.component())
                components[-1].pub = pub
            elif self.at("extern"):
                self.next()
                if not self.at("fn"):
                    self.error("expected 'fn' after extern")
                funcs.append(self.func(extern=True))
                funcs[-1].pub = pub
            else:
                self.error(
                    f"expected 'fn', 'struct', 'enum', 'trait', 'impl', 'component' or 'import', found {self.show(self.peek())}"
                    if not pub
                    else "pub goes before fn, struct, enum, trait or component (mark methods pub inside the impl)"
                )
            self.skip_nl()
        return Program(structs, funcs, enums, methods, imports, traits, trait_impls, components, line=1)

    def attrs(self) -> list:
        """Any number of @name or @name(args), each followed by an optional newline."""
        out = []
        while self.at("@"):
            line = self.next().line
            name = self.name()
            args = []
            if self.at("("):
                self.open("(")
                while not self.at(")"):
                    key = None
                    if self.peek().kind == "name" and self.at("=", 1):
                        key = self.name()
                        self.next()
                    t = self.peek()
                    if t.kind in ("str", "int", "float"):
                        self.next()
                        args.append((key, t.kind, t.value))
                    elif t.kind == "kw" and t.text in ("true", "false"):
                        self.next()
                        args.append((key, "bool", t.text == "true"))
                    elif t.kind == "name":
                        args.append((key, "name", self.dotted()))
                    else:
                        self.error(f"expected a name, a string or a number in @{name}(...), found {self.show(t)}")
                    if not self.at(")"):
                        self.expect(",")
                self.close(")")
            out.append(Attr(name, args, line=line))
            self.skip_nl()
        return out

    def tparams(self) -> tuple:
        """<T, U: Ord + Eq> after a declared name: the names, and the traits each one must implement."""
        out, bounds = [], {}
        if self.at("<"):
            self.next()
            while True:
                name = self.name()
                out.append(name)
                if self.at(":"):
                    self.next()
                    bounds[name] = [self.dotted()]
                    while self.at("+"):
                        self.next()
                        bounds[name].append(self.dotted())
                if self.close_angle():
                    return out, bounds
                self.expect(",")
        return out, bounds

    def dotted(self) -> str:
        """Name or module.Name."""
        name = self.name()
        while self.at("."):
            self.next()
            name += "." + self.name()
        return name

    def enum(self) -> Enum:
        line = self.next().line
        name = self.name()
        tps, bounds = self.tparams()
        self.skip_nl()
        self.expect("{")
        variants, vattrs = [], {}
        self.skip_nl()
        while not self.at("}"):
            got = self.attrs()
            vl = self.peek().line
            vname = self.name()
            if got:
                vattrs[vname] = got
            types = []
            if self.at("("):
                self.open("(")
                while not self.at(")"):
                    types.append(self.type())
                    if not self.at(")"):
                        self.expect(",")
                self.close(")")
            variants.append((vname, types, vl))
            if self.at(","):
                self.next()
            self.skip_nl()
        self.expect("}")
        return Enum(name, variants, tps, bounds=bounds, variant_attrs=vattrs, line=line)

    def impl(self):
        """impl Type { ... } -> its methods; impl Trait for Type { ... } -> a TraitImpl."""
        line = self.next().line
        owner = self.dotted()
        ops, obounds = self.tparams()
        trait = None
        if self.at("for"):
            self.next()
            if ops:
                self.error("a trait takes no type arguments; put them on the type: impl Show for Stack<T>")
            trait, owner = owner, self.dotted()
            ops, obounds = self.tparams()
        self.skip_nl()
        self.expect("{")
        out = []
        self.skip_nl()
        while not self.at("}"):
            pub = False
            if self.at("pub"):
                self.next()
                pub = True
            if not self.at("fn"):
                self.error(f"expected 'fn' inside impl, found {self.show(self.peek())}")
            f = self.func(method=True)
            f.pub = pub or trait is not None
            f.owner = owner
            f.owner_params = ops
            f.owner_bounds = obounds
            f.trait = trait
            if f.tparams:
                self.error(f"method {f.name} cannot have type parameters of its own yet; put them on the impl", None)
            out.append(f)
            self.skip_nl()
        self.expect("}")
        if trait is not None:
            return TraitImpl(trait, owner, ops, obounds, out, line=line)
        return out

    def trait(self) -> Trait:
        line = self.next().line
        name = self.name()
        if self.at("<"):
            self.error("a trait takes no type parameters; put them on the types that implement it")
        supers = []
        if self.at(":"):  # trait Ord: Eq + Show
            self.next()
            supers.append(self.dotted())
            while self.at("+"):
                self.next()
                supers.append(self.dotted())
        self.skip_nl()
        self.expect("{")
        methods = []
        self.skip_nl()
        while not self.at("}"):
            if not self.at("fn"):
                self.error(f"expected 'fn' inside trait, found {self.show(self.peek())}")
            self.trait_sig = True
            try:
                f = self.func(method=True)
            finally:
                self.trait_sig = False
            if f.tparams:
                self.error(
                    f"trait method {f.name} takes no type parameters of its own; use Self or a bounded type", None
                )
            f.trait, f.pub = name, True
            methods.append(f)
            self.skip_nl()
        self.expect("}")
        return Trait(name, methods, supers=supers, line=line)

    def struct(self) -> Struct:
        line = self.next().line
        name = self.name()
        tps, bounds = self.tparams()
        self.skip_nl()
        self.expect("{")
        fields, fattrs = [], {}
        self.skip_nl()
        while not self.at("}"):
            got = self.attrs()
            fl = self.peek().line
            fname = self.name()
            if got:
                fattrs[fname] = got
            self.expect(":")
            fields.append((fname, self.type(), fl))
            if self.at(","):
                self.next()
            self.skip_nl()
        self.expect("}")
        return Struct(name, fields, tps, bounds=bounds, field_attrs=fattrs, line=line)

    def func(self, method: bool = False, extern: bool = False) -> Func:
        line = self.next().line
        name = self.name()
        tps, bounds = self.tparams()
        self.open("(")
        params, self_mode = [], None
        if method and (self.at("var") and self.peek(1).kind == "name" and self.peek(1).text == "self"):
            self.next()
            self.next()
            self_mode = "var"
        elif method and self.peek().kind == "name" and self.peek().text == "self":
            self.next()
            self_mode = "let"
        if self_mode and not self.at(")"):
            self.expect(",")
        while not self.at(")"):
            pname = self.name()
            self.expect(":")
            params.append((pname, self.type()))
            if not self.at(")"):
                self.expect(",")
        self.close(")")
        ret = None
        if self.at("->"):
            self.next()
            ret = self.type()
        if extern:
            if tps:
                self.error("an extern function cannot be generic")
            return Func(name, params, ret, [], tparams=tps, extern=True, line=line)
        if method and self.trait_sig and not self.at("{"):  # a trait method without a default body
            return Func(name, params, ret, None, self_mode, tparams=tps, bounds=bounds, line=line)
        return Func(name, params, ret, self.block(), self_mode, tparams=tps, bounds=bounds, line=line)

    # components
    def component(self) -> Component:
        """component Name(prop: T, size: int = 16) { state, let, fn, on ..., view { markup } }"""
        line = self.next().line
        name = self.name()
        if not name[:1].isupper():
            self.error(f"a component's name starts with a capital letter, like {name[:1].upper() + name[1:]}")
        self.open("(")
        params = []
        while not self.at(")"):
            pt = self.peek()
            pname = self.name()
            self.expect(":")
            ptype = self.type()
            default = None
            if self.at("="):
                self.next()
                default = self.expr()
            params.append((pname, ptype, default, pt.line))
            if not self.at(")"):
                self.expect(",")
        self.close(")")
        comp = Component(name, params, line=line)
        self.skip_nl()
        self.expect("{")
        self.skip_nl()
        while not self.at("}"):
            t = self.peek()
            if t.kind == "eof":
                self.error("missing '}' at the end of the component")
            if t.kind == "name" and t.text == "state" and self.peek(1).kind == "name":
                self.next()
                sname = self.name()
                sty = None
                if self.at(":"):
                    self.next()
                    sty = self.type()
                self.expect("=")
                comp.states.append(State(sname, sty, self.expr(), line=t.line))
            elif self.at("let"):
                st = self.stmt()
                comp.lets.append(st)
            elif self.at("var"):
                self.error("a component keeps changing values in 'state', not 'var'")
            elif self.at("fn"):
                comp.funcs.append(self.func())
            elif t.kind == "name" and t.text == "on":
                comp.handlers.append(self.handler())
            elif t.kind == "name" and t.text == "view":
                if comp.view is not None:
                    self.error("a component has one view")
                self.next()
                if not self.at("{"):
                    self.error("expected '{' after view")
                self.next()
                comp.view = self.children(t)
                self.expect("}")
            else:
                self.error(f"expected state, let, fn, on or view in a component, found {self.show(t)}")
            nt = self.peek()
            if not (nt.kind == "nl" or (nt.kind == "op" and nt.text in (";", "}"))):
                self.error(f"expected the end of the line, found {self.show(nt)}", nt)
            self.skip_nl()
        self.expect("}")
        if comp.view is None:
            self.error(f"component {name} has no view", Tok("name", name, line, 1))
        return comp

    def handler(self) -> Handler:
        line = self.next().line
        t = self.next()
        if t.kind != "name" or t.text not in ("mount", "unmount", "change"):
            self.error(f"expected mount, unmount or change after 'on', found {self.show(t)}", t)
        target = None
        if t.text == "change":
            self.open("(")
            target = self.name()
            self.close(")")
        return Handler(t.text, target, self.block(), line=line)

    def children(self, opened: Tok) -> list:
        """Markup up to a '}' or a closing tag, which are left for the caller."""
        out = []
        while True:
            t = self.peek()
            if t.kind == "eof":
                self.error("missing '}' at the end of the markup", opened)
            if t.kind == "tag_close" or (t.kind == "op" and t.text == "}"):
                return out
            if t.kind == "tag_open":
                out.append(self.element())
            elif t.kind == "text":
                self.next()
                out.append(Text(t.value, line=t.line))
            elif t.kind == "op" and t.text == "{":
                self.next()
                if self.peek().kind == "op" and self.peek().text == "<":
                    self.error(
                        "markup cannot go inside { }; to show markup conditionally or in a loop, start a line "
                        "with if or for",
                        self.peek(),
                    )
                self.depth += 1
                e = self.expr()
                self.close("}")
                out.append(Embed(e, line=t.line))
            elif t.kind == "kw" and t.text == "if":
                out.append(self.markup_if())
            elif t.kind == "kw" and t.text == "for":
                self.next()
                var = self.name()
                self.expect("in")
                a = self.expr(no_struct=True)
                hi = None
                if self.at(".."):
                    self.next()
                    hi = self.expr(no_struct=True)
                out.append(MFor(var, a, hi, self.markup_block(), line=t.line))
            else:
                self.error(f"expected markup, found {self.show(t)}", t)

    def markup_block(self) -> list:
        t = self.expect("{")
        beside = self.down(2)
        body = self.children(t)
        self.up(2, beside)
        self.expect("}")
        if body and isinstance(body[0], Text):  # spaces next to the braces of a markup block are not text
            body[0].value = body[0].value.lstrip()
        if body and isinstance(body[-1], Text):
            body[-1].value = body[-1].value.rstrip()
        return [n for n in body if not (isinstance(n, Text) and not n.value)]

    def markup_if(self) -> MIf:
        line = self.next().line
        cond = self.expr(no_struct=True)
        then = self.markup_block()
        other = []
        if self.at("else"):
            self.next()
            if self.at("if"):
                beside = self.down(1)
                other = [self.markup_if()]
                self.up(1, beside)
            else:
                other = self.markup_block()
        return MIf(cond, then, other, line=line)

    def element(self) -> Element:
        t = self.next()
        attrs, seen = [], set()
        while self.peek().kind == "attr":
            a = self.next()
            if a.value in seen:
                self.error(f"<{t.value}> has {a.value} twice", a)
            seen.add(a.value)
            if not self.at("="):
                attrs.append((a.value, Lit(True, "bool", line=a.line), a.line))  # <input disabled />
                continue
            self.next()
            v = self.next()
            if v.kind == "str":
                attrs.append((a.value, Lit(v.value, "str", line=v.line), a.line))
            else:  # '{'
                self.depth += 1
                attrs.append((a.value, self.expr(), a.line))
                self.close("}")
        end = self.next()
        if end.kind != "mk":
            self.error(f"expected '>' or '/>', found {self.show(end)}", end)
        if end.text == "/>":
            return Element(t.value, attrs, [], line=t.line)
        beside = self.down(2)
        children = self.children(t)
        self.up(2, beside)
        c = self.next()
        if c.kind != "tag_close":
            self.error(f"<{t.value}> on line {t.line % FILE_STRIDE} is not closed (expected </{t.value}>)", c)
        if c.value != t.value:
            self.error(
                f"expected </{t.value}> to close <{t.value}> on line {t.line % FILE_STRIDE}, found </{c.value}>", c
            )
        return Element(t.value, attrs, children, line=t.line)

    def type(self):
        beside = self.down(2)
        t = self.type_node()
        self.up(2, beside)
        return t

    def type_node(self):
        t = self.peek()
        if self.at("fn"):
            self.next()
            self.open("(")
            ps = []
            while not self.at(")"):
                ps.append(self.type())
                if not self.at(")"):
                    self.expect(",")
            self.close(")")
            ret = None
            if self.at("->"):
                self.next()
                ret = self.type()
            return TFn(ps, ret, line=t.line)
        if self.at("{"):
            self.open("{")
            k = self.type()
            self.expect(":")
            v = self.type()
            self.close("}")
            return TMap(k, v, line=t.line)
        if self.at("["):
            self.open("[")
            elem = self.type()
            self.close("]")
            return TList(elem, line=t.line)
        name = self.name()
        while self.at("."):  # geometry.Point: a type from another module
            self.next()
            name += "." + self.name()
        args = []
        if self.at("<"):
            self.next()
            while True:
                args.append(self.type())
                if self.close_angle():
                    break
                self.expect(",")
        return TName(name, args, line=t.line)

    # statements
    def block(self) -> list:
        self.skip_nl()
        self.expect("{")
        body = []
        self.skip_nl()
        while not self.at("}"):
            if self.peek().kind == "eof":
                self.error("missing '}'")
            body.append(self.stmt())
            t = self.peek()
            if not (t.kind == "nl" or (t.kind == "op" and t.text in (";", "}"))):
                self.error(f"expected the end of the statement, found {self.show(t)}", t)
            self.skip_nl()
        self.expect("}")
        return body

    def stmt(self):
        beside = self.down(1)
        s = self.stmt_node()
        self.up(1, beside)
        return s

    def stmt_node(self):
        t = self.peek()
        line = t.line
        if self.at("let") or self.at("var"):
            mutable = self.next().text == "var"
            name = self.name()
            ty = None
            if self.at(":"):
                self.next()
                ty = self.type()
            self.expect("=")
            return Let(name, mutable, ty, self.expr(), line=line)
        if self.at("if"):
            return self.if_stmt()
        if self.at("match"):
            return self.match()
        if self.at("while"):
            self.next()
            return While(self.expr(no_struct=True), self.block(), line=line)
        if self.at("for"):
            self.next()
            var = self.name()
            self.expect("in")
            a = self.expr(no_struct=True)
            if self.at(".."):
                self.next()
                return ForRange(var, a, self.expr(no_struct=True), self.block(), line=line)
            return ForEach(var, a, self.block(), line=line)
        if self.at("return"):
            self.next()
            nt = self.peek()
            if nt.kind in ("nl", "eof") or (nt.kind == "op" and nt.text in (";", "}")):
                return Return(None, line=line)
            return Return(self.expr(), line=line)
        if self.at("break"):
            self.next()
            return Break(line=line)
        if self.at("continue"):
            self.next()
            return Continue(line=line)
        e = self.expr()
        if self.peek().kind == "op" and self.peek().text in ASSIGN_OPS:
            op = self.next().text
            if not isinstance(e, (Name, Field, Index)):
                self.error("only a name, a field or a list element can be assigned to", t)
            return Assign(e, op, self.expr(), line=line)
        return ExprStmt(e, line=line)

    def match(self) -> Match:
        line = self.next().line
        subject = self.expr(no_struct=True)
        self.skip_nl()
        self.expect("{")
        arms = []
        self.skip_nl()
        while not self.at("}"):
            if self.peek().kind == "eof":
                self.error("missing '}'")
            pat = self.pattern()
            self.expect("=>")
            beside = self.down(1)
            if self.at("{"):
                body = self.block()
            else:
                body = [self.stmt()]
            self.up(1, beside)
            arms.append((pat, body))
            if self.at(","):
                self.next()
            self.skip_nl()
        self.expect("}")
        return Match(subject, arms, line=line)

    def pattern(self):
        t = self.peek()
        if t.kind in ("int", "float", "str") or (t.kind == "kw" and t.text in ("true", "false")) or self.at("-"):
            e = self.unary(True)
            if not isinstance(e, Lit):
                self.error("a pattern is a variant, a literal or _", t)
            return PLit(e, line=t.line)
        name = self.name()
        if name == "_":
            return PWild(line=t.line)
        if self.at("."):  # Shape.Circle(r) is the same as Circle(r)
            self.next()
            name = self.name()
        binds = []
        if self.at("("):
            self.open("(")
            while not self.at(")"):
                binds.append(self.name())
                if not self.at(")"):
                    self.expect(",")
            self.close(")")
        return PVariant(name, binds, line=t.line)

    def if_stmt(self) -> If:
        line = self.next().line
        cond = self.expr(no_struct=True)
        then = self.block()
        other = []
        j = self.i
        while self.toks[j].kind == "nl":
            j += 1
        if self.toks[j].kind == "kw" and self.toks[j].text == "else":
            self.i = j + 1
            if self.at("if"):
                beside = self.down(1)
                other = [self.if_stmt()]
                self.up(1, beside)
            else:
                other = self.block()
        return If(cond, then, other, line=line)

    # expressions
    def expr(self, no_struct: bool = False):
        beside = self.down(2)
        e = self.binary(0, no_struct)
        self.up(2, beside)
        return e

    def binary(self, level: int, ns: bool):
        if level == len(PREC):
            return self.unary(ns)
        a = self.binary(level + 1, ns)
        while self.peek().kind == "op" and self.peek().text in PREC[level]:
            t = self.next()
            left, self.tall = self.tall, 0
            b = self.binary(level + 1, ns)
            self.tall = max(self.tall, left)
            self.link(t)
            a = Binary(t.text, a, b, line=t.line)
        return a

    def unary(self, ns: bool):
        if self.at("-") or self.at("!") or self.at("~"):
            t = self.next()
            beside = self.down(1)
            a = self.unary(ns)
            self.up(1, beside)
            if t.text == "-" and isinstance(a, Lit) and a.kind in ("int", "float") and a.value != -(2**63):
                return Lit(-a.value, a.kind, line=t.line)
            return Unary(t.text, a, line=t.line)
        return self.postfix(ns)

    def postfix(self, ns: bool):
        e = self.atom(ns)
        while True:
            if self.at("."):
                t = self.next()
                name = self.name()
                if self.at("("):
                    args = self.args()
                    self.link(t)
                    e = Method(e, name, args, line=t.line)
                elif not ns and self.at("{") and name[:1].isupper() and isinstance(e, Name):
                    e = self.struct_lit(Tok("name", f"{e.id}.{name}", t.line, t.col))  # geometry.Point { ... }
                else:
                    self.link(t)
                    e = Field(e, name, line=t.line)
            elif self.at("["):
                t = self.peek()
                self.open("[")
                idx = self.expr()
                self.close("]")
                self.link(t)
                e = Index(e, idx, line=t.line)
            elif self.at("?"):
                t = self.next()
                self.link(t)
                e = Try(e, line=t.line)
            elif self.at("(") and not isinstance(e, Name):  # make_adder(2)(3), handlers[0](x)
                t = self.peek()
                args = self.args()
                self.link(t)
                e = Invoke(e, args, line=t.line)
            else:
                return e

    def args(self) -> list:
        self.open("(")
        out = []
        while not self.at(")"):
            out.append(self.expr())
            if not self.at(")"):
                self.expect(",")
        self.close(")")
        return out

    def atom(self, ns: bool):
        t = self.next()
        if t.kind in ("int", "float", "str", "bytes"):
            return Lit(t.value, t.kind, line=t.line)
        if t.kind == "kw" and t.text in ("true", "false"):
            return Lit(t.text == "true", "bool", line=t.line)
        if t.kind == "kw" and t.text == "fn":
            return self.lambda_(t)
        if t.kind == "op" and t.text == "(":
            self.depth += 1
            e = self.expr()
            self.close(")")
            return e
        if t.kind == "op" and t.text == "[":
            self.depth += 1
            items = []
            while not self.at("]"):
                items.append(self.expr())
                if not self.at("]"):
                    self.expect(",")
            self.close("]")
            return ListLit(items, line=t.line)
        if t.kind == "op" and t.text == "{" and not ns:
            self.depth += 1
            pairs = []
            while not self.at("}"):
                k = self.expr()
                self.expect(":")
                pairs.append((k, self.expr()))
                if not self.at("}"):
                    self.expect(",")
            self.close("}")
            return MapLit(pairs, line=t.line)
        if t.kind == "name":
            if self.at("("):
                self.i -= 1
                self.next()
                return Call(t.text, self.args(), line=t.line)
            if not ns and self.at("{") and t.text[:1].isupper():
                return self.struct_lit(t)
            return Name(t.text, line=t.line)
        self.error(f"expected a value, found {self.show(t)}", t)

    def lambda_(self, t: Tok) -> Lambda:
        """fn(x: int, y) -> int { ... }   or   fn(x) => x * 2"""
        self.open("(")
        params = []
        while not self.at(")"):
            pname = self.name()
            ptype = None
            if self.at(":"):
                self.next()
                ptype = self.type()
            params.append((pname, ptype))
            if not self.at(")"):
                self.expect(",")
        self.close(")")
        ret = None
        if self.at("->"):
            self.next()
            ret = self.type()
        if self.at("=>"):
            self.next()
            e = self.expr()
            if self.peek().kind == "op" and self.peek().text in ("=", "+=", "-=", "*=", "/=", "%="):
                op = self.next().text  # fn(v) => draft = v: one assignment as the body
                if not isinstance(e, (Name, Field, Index)):
                    self.error("only a name, a field or a list element can be assigned to", t)
                return Lambda(params, ret, [Assign(e, op, self.expr(), line=e.line)], line=t.line)
            return Lambda(params, ret, [ExprStmt(e, line=e.line)], True, line=t.line)
        saved, self.depth = self.depth, 0  # a block inside ( ) still has statements
        body = self.block()
        self.depth = saved
        return Lambda(params, ret, body, line=t.line)

    def struct_lit(self, t: Tok) -> StructLit:
        self.open("{")
        fields = []
        while not self.at("}"):
            fname = self.name()
            self.expect(":")
            fields.append((fname, self.expr()))
            if not self.at("}"):
                self.expect(",")
        self.close("}")
        return StructLit(t.text, fields, line=t.line)


def parse(src: str, base: int = 0) -> Program:
    return Parser(src, base).program()
