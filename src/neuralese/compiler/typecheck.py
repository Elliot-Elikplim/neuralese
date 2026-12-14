"""Type checker for the Neuralese core language. Every expression gets `.ty`; every error names the line.

Types: "int" (64-bit, overflow is an error), "float" (64-bit), "bool", "str", "bytes", ("list", T), ("struct", name),
"void".
Rules worth knowing:
  * function parameters and results are written; local types are inferred (`let x = 3` is an int);
  * an int is accepted where a float is expected (it is converted); never the other way without float()/int();
  * `let` names cannot be assigned again, `var` names can; parameters and loop variables are like `let`;
  * lists and bytes are shared references (two names can see the same one); structs and strings are values.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

from . import tensors
from .syntax import (
    FILE_STRIDE,
    Assign,
    Binary,
    Break,
    Call,
    Component,
    Continue,
    Element,
    Embed,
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
    MFor,
    MIf,
    Name,
    Node,
    Program,
    PVariant,
    PWild,
    Return,
    StructLit,
    Text,
    TFn,
    TList,
    TMap,
    TName,
    Try,
    Unary,
    While,
    parse,
    where,
)

# Always present. Generic enums like any other; the compiler adds the short constructors Some/None/Ok/Err,
# the methods below (OPTION_METHODS, RESULT_METHODS) and the ? operator.
PRELUDE = """
enum Option<T> { Some(T)  None }
enum Result<T, E> { Ok(T)  Err(E) }
trait Eq { fn eq(self, other: Self) -> bool }
trait Ord: Eq { fn cmp(self, other: Self) -> int }
trait Num { }
trait Hash { }
"""
PRIMITIVES = ("int", "float", "bool", "str", "bytes")
# How deep generic instances may nest: an instance made while checking an instance is one level deeper. A generic
# function that calls itself with a growing type (T, then [T], then [[T]]) would otherwise make instances forever.
INSTANCE_DEPTH = 32
# The built-in traits the primitive types implement. Eq and Ord give a user type ==, != and <, >, <=, >= through its
# eq and cmp methods; Num (arithmetic) and Hash (map keys) belong to the primitives only.
NATIVE = {
    "Eq": {"int", "float", "bool", "str", "bytes"},
    "Ord": {"int", "float", "str", "bytes"},
    "Num": {"int", "float"},
    "Hash": {"int", "str", "bool"},
}
OPTION_METHODS = {"is_some", "is_none", "unwrap", "expect", "unwrap_or"}
RESULT_METHODS = {"is_ok", "is_err", "unwrap", "expect", "unwrap_or", "unwrap_err"}


@dataclass(eq=False)
class FuncRef(Node):
    name: str  # a named function used as a value


@dataclass(eq=False)
class EnumLit(Node):
    enum: str
    variant: str
    args: list


NUMERIC = ("int", "float")
BITWISE = ("&", "|", "^", "<<", ">>", ">>>")
SHIFTS = ("<<", ">>", ">>>")
MATH1 = {"sqrt", "exp", "log", "log1p", "sin", "cos", "tan", "floor", "ceil"}


class TypeErr(Exception):
    def __init__(self, msg: str, line: int):
        super().__init__(f"{where(line)}: {msg}")
        self.line, self.msg, self.raw = line % FILE_STRIDE, msg, line


def an(t) -> str:
    """'an int', 'a str', 'a [float]': the type with its article."""
    w = show(t)
    return ("an " if w[0] in "aeiouAEIOU" else "a ") + w


def show(t) -> str:
    if isinstance(t, tuple) and t[0] == "param":
        return t[1]
    if isinstance(t, tuple):
        if t[0] == "list":
            return f"[{show(t[1])}]"
        if t[0] == "map":
            return f"{{{show(t[1])}: {show(t[2])}}}"
        if t[0] == "fn":
            return f"fn({', '.join(show(p) for p in t[1])})" + (f" -> {show(t[2])}" if t[2] != "void" else "")
        if t[0] in HANDLES:
            return HANDLES[t[0]] + (f"<{show(t[1])}>" if len(t) > 1 else "")
        if t[0] == "tensor":
            return f"Tensor<{t[1]}>"
        return t[1]
    return t


def is_param(t) -> bool:
    """A type parameter inside a generic body checked on its own: ("param", name, bounds)."""
    return isinstance(t, tuple) and t[0] == "param"


def is_list(t) -> bool:
    return isinstance(t, tuple) and t[0] == "list"


def is_struct(t) -> bool:
    return isinstance(t, tuple) and t[0] == "struct"


def is_enum(t) -> bool:
    return isinstance(t, tuple) and t[0] == "enum"


def is_fn(t) -> bool:
    return isinstance(t, tuple) and t[0] == "fn"


def is_map(t) -> bool:
    return isinstance(t, tuple) and t[0] == "map"


# The values threads share: ("thread", T) is Thread<T>, ("chan", T) Channel<T>, ("mutex", T) Mutex<T>, ("atomic",)
# Atomic. Everything else a thread is given is copied for it. ("task", T) is Task<T>: a handle too, but one that never
# leaves the thread that started the task.
HANDLES = {"thread": "Thread", "chan": "Channel", "mutex": "Mutex", "atomic": "Atomic", "task": "Task"}
HANDLE_KINDS = {v: k for k, v in HANDLES.items()}


def is_handle(t) -> bool:
    return isinstance(t, tuple) and t[0] in HANDLES


def is_thread(t) -> bool:
    return isinstance(t, tuple) and t[0] == "thread"


KEY_TYPES = ("int", "str", "bool")
STR_METHODS = {
    "len",
    "contains",
    "starts_with",
    "ends_with",
    "find",
    "slice",
    "split",
    "chars",
    "bytes",
    "trim",
    "upper",
    "lower",
    "replace",
}


BYTES_METHODS = {
    "len": ([], "int"),
    "push": (["int"], "void"),
    "pop": ([], "int"),
    "clear": ([], "void"),
    "slice": (["int", "int"], "bytes"),
    "extend": (["bytes"], "void"),
    "extend_str": (["str"], "void"),
    "copy": ([], "bytes"),
    "find": (["bytes"], "?int"),
    "find_byte": (["int"], "?int"),
    "starts_with": (["bytes"], "bool"),
    "ends_with": (["bytes"], "bool"),
    "hex": ([], "str"),
    "to_str": ([], "?str"),
    "to_list": ([], ("list", "int")),
    "fill": (["int"], "void"),
    "resize": (["int"], "void"),
    "copy_from": (["int", "bytes"], "void"),
    "remove_front": (["int"], "void"),
    "ct_eq": (["bytes"], "bool"),
    "uint_be": (["int", "int"], "int"),
    "uint_le": (["int", "int"], "int"),
    "put_uint_be": (["int", "int", "int"], "void"),
    "put_uint_le": (["int", "int", "int"], "void"),
    "push_uint_be": (["int", "int"], "void"),
    "push_uint_le": (["int", "int"], "void"),
}
BYTES_STATIC = {"zeros": (["int"], "bytes"), "with_capacity": (["int"], "bytes"), "from_hex": (["str"], "?bytes")}


# markup (decision 0006): the elements, attributes and events the type checker knows
HTML_TAGS = set(
    """a abbr address article aside audio b bdi bdo blockquote br button canvas caption cite code col colgroup data
    datalist dd del details dfn dialog div dl dt em fieldset figcaption figure footer form h1 h2 h3 h4 h5 h6 header
    hgroup hr i iframe img input ins kbd label legend li main map mark menu meter nav noscript object ol optgroup
    option output p picture pre progress q rp rt ruby s samp search section select slot small source span strong sub
    summary sup table tbody td template textarea tfoot th thead time tr track u ul var video wbr
    svg g path circle rect line polyline polygon ellipse text tspan defs use symbol lineargradient radialgradient stop
    clippath mask""".split()
)
VOID_TAGS = {"br", "col", "hr", "img", "input", "source", "track", "wbr"}
ATTR_RENAMED = {"className": "class", "htmlFor": "for", "tabIndex": "tabindex"}
_PLAIN = ()
EVENTS = {
    **{
        e: _PLAIN
        for e in """click dblclick mousedown mouseup mouseenter mouseleave mousemove contextmenu pointerdown pointerup
        pointermove pointerenter pointerleave focus blur submit reset scroll wheel touchstart touchend touchmove
        dragstart dragend dragover drop load error play pause ended toggle""".split()
    },
    "input": ("str", "bool"),  # the field's value, or a checkbox's checked
    "change": ("str", "bool"),
    "keydown": ("str",),  # the key's name, as in KeyboardEvent.key
    "keyup": ("str",),
}


class Checker:
    def __init__(self, prog: Program):
        self.prog = prog
        self.structs: dict[str, dict] = {}
        self.enums: dict[str, dict] = {}  # name -> {variant: [types]} in declaration order
        self.methods: dict[tuple, Func] = {}  # (owner, name) -> method
        self.funcs: dict[str, Func] = {}
        self.list_types: set = set()
        self.map_types: set = set()
        self.scopes: list[dict] = []
        self.fn: Func | None = None
        self.loops = 0
        # generics: templates are checked once per set of type arguments actually used (monomorphization)
        self.gstructs: dict = {}  # name -> Struct with type parameters
        self.genums: dict = {}
        self.gfuncs: dict = {}
        self.gmethods: dict = {}  # generic owner -> {name: Func}
        self.inst: dict = {}  # "Pair<int, str>" -> ("Pair", [int, str])
        self.tenv: dict = {}  # type parameter -> type, inside an instance
        self.pending: list = []  # instances whose bodies still need checking
        self.all_funcs: list = []  # every function and method the C output needs
        self.where = 0  # line of the method call being checked
        self.lambdas: list = []  # closures being checked: (index of their first scope, Lambda)
        # traits
        self.traits: dict = {}  # name -> Trait
        self.trait_methods: dict = {}  # trait -> {method name: Func as declared}
        self.impls: dict = {}  # (trait, type or generic base) -> TraitImpl
        self.uses_threads = False  # spawn or a handle type: the program is built with the thread runtime
        self.components: dict = {}  # name -> Component
        self.comp_names: dict = {}  # inside a component: name -> "prop", "state", "let" or "fn"
        self.uses_tasks = False  # task() or a Task: the program is built with the task runtime too
        self.uses_tensors = False  # the C output needs runtime/nls_tensor.h
        self.tensor_line = 0  # the first line that uses a tensor

    def err(self, node, msg):
        raise TypeErr(msg, node.line)

    def nest(self, f, line):
        """Record how deep the new instance f is, and stop when instances keep making deeper ones."""
        f.depth = getattr(self.fn, "depth", 0) + 1
        if f.depth > INSTANCE_DEPTH:
            raise TypeErr(
                f"generic instances nest more than {INSTANCE_DEPTH} deep here: a generic function that calls itself "
                "with a growing type (such as T, then [T]) needs a new instance at every level",
                line,
            )

    # types --------------------------------------------------------------------------------------------------------
    def builtin_tensor(self) -> bool:
        """Tensor is the built-in type unless the program defines its own."""
        return not any("Tensor" in d for d in (self.structs, self.enums, self.gstructs, self.genums))

    def resolve(self, t):
        if isinstance(t, TName) and t.name == "Atomic" and t.name not in self.tenv:
            if t.args:
                self.err(t, "Atomic takes no type arguments: it holds one int")
            self.uses_threads = True
            return ("atomic",)
        if isinstance(t, TName) and t.name in HANDLE_KINDS and t.name not in self.tenv:
            if len(t.args) != 1:
                self.err(t, f"{t.name} takes one type argument: {t.name}<T>")
            self.uses_threads = True
            if t.name == "Task":
                self.uses_tasks = True
            arg = t.args[0]
            void = isinstance(arg, TName) and arg.name == "void" and not arg.args and t.name in ("Thread", "Task")
            inner = "void" if void else self.resolve(arg)
            if t.name in ("Channel", "Mutex") and self.has_task(inner):
                self.err(t, f"a {t.name} cannot hold a Task: a task stays on the thread that started it")
            return (HANDLE_KINDS[t.name], inner)
        if isinstance(t, TName) and t.args and t.name == "Tensor" and self.builtin_tensor():
            return tensors.resolve(self, t)
        if isinstance(t, TName) and t.args:
            if t.name not in self.gstructs and t.name not in self.genums:
                self.err(
                    t,
                    f"{t.name} takes no type arguments"
                    if t.name in self.structs or t.name in self.enums
                    else f"unknown type {t.name!r}",
                )
            return self.instantiate(t.name, [self.resolve(a) for a in t.args], t)
        if isinstance(t, TName) and t.name in self.tenv:
            return self.tenv[t.name]
        if isinstance(t, TName) and t.name == "Self":
            self.err(t, "Self names the type an impl or trait is for, and can only be used inside one")
        if isinstance(t, TFn):
            return (
                "fn",
                tuple(self.resolve(p) for p in t.params),
                self.resolve(t.ret) if t.ret is not None else "void",
            )
        if isinstance(t, TList):
            return self.note(("list", self.resolve(t.elem)))
        if isinstance(t, TMap):
            k = self.resolve(t.key)
            if k not in KEY_TYPES and not (is_param(k) and "Hash" in k[2]):
                self.err(
                    t,
                    f"map keys must be int, str or bool, not {show(k)}"
                    + (f"; add the bound {k[1]}: Hash" if is_param(k) else ""),
                )
            return self.note(("map", k, self.resolve(t.value)))
        if t.name in PRIMITIVES:
            return t.name
        if t.name == "View" and t.name not in self.structs and t.name not in self.enums:
            return "View"
        if t.name in self.structs:
            return ("struct", t.name)
        if t.name in self.enums:
            return ("enum", t.name)
        if t.name in self.gstructs or t.name in self.genums:
            g = self.gstructs.get(t.name) or self.genums[t.name]
            self.err(t, f"{t.name} needs type arguments: {t.name}<{', '.join(g.tparams)}>")
        tensors.wrong_type(self, t, t.name)
        self.err(t, f"unknown type {t.name!r}")

    # generics -----------------------------------------------------------------------------------------------------
    def instantiate(self, base, args, node):
        """The struct or enum type base<args>, created (fields resolved, cycle-checked) the first time it is used."""
        g = self.gstructs.get(base) or self.genums.get(base)
        kind = "struct" if base in self.gstructs else "enum"
        if len(args) != len(g.tparams):
            self.err(
                node,
                f"{base} takes {len(g.tparams)} type argument{'s' if len(g.tparams) != 1 else ''}, got {len(args)}",
            )
        for p, a in zip(g.tparams, args):
            for b in g.bounds.get(p, []):
                self.require(node, a, b, f"{base} needs for {p}")
        name = f"{base}<{', '.join(show(a) for a in args)}>"
        if name in self.structs or name in self.enums:
            return (kind, name)
        if len(name) > 400:
            self.err(node, f"the type {base} keeps growing as it is expanded ({name[:80]}...)")
        self.inst[name] = (base, args)
        saved, self.tenv = self.tenv, dict(zip(g.tparams, args))
        if kind == "struct":
            fields = self.structs[name] = {}
            for fname, ft, _ in g.fields:
                fields[fname] = self.resolve(ft)
        else:
            vs = self.enums[name] = {}
            for vname, types, _ in g.variants:
                vs[vname] = [self.resolve(t) for t in types]
        self.tenv = saved
        self._no_cycle(name, [name], node)
        return (kind, name)

    def base_of(self, t):
        """'Option' for Option<int>; None for a type that is not a generic instance."""
        return self.inst[t[1]][0] if (is_struct(t) or is_enum(t)) and t[1] in self.inst else None

    # traits -------------------------------------------------------------------------------------------------------
    def has_param(self, t) -> bool:
        """Whether a type mentions a type parameter (only inside a generic body checked on its own)."""
        if is_param(t):
            return True
        if is_list(t) or is_map(t):
            return any(self.has_param(x) for x in t[1:])
        if is_fn(t):
            return any(self.has_param(x) for x in t[1]) or self.has_param(t[2])
        if is_handle(t):
            return any(self.has_param(x) for x in t[1:])
        if (is_struct(t) or is_enum(t)) and t[1] in self.inst:
            return any(self.has_param(a) for a in self.inst[t[1]][1])
        return False

    def satisfies(self, t, trait) -> bool:
        """Whether type t implements trait: natively, through an impl, or as a type parameter with that bound."""
        if is_param(t):
            return trait in t[2]
        if t in NATIVE.get(trait, ()):
            return True
        owner = t if t in PRIMITIVES else t[1] if (is_struct(t) or is_enum(t)) else None
        if owner is not None and (trait, owner) in self.impls:
            return True
        base = self.base_of(t)
        ti = self.impls.get((trait, base)) if base else None
        if ti is None:
            return False
        g = self.gstructs.get(base) or self.genums.get(base)
        for i, (p, a) in enumerate(zip(ti.owner_params, self.inst[t[1]][1])):
            needed = ti.owner_bounds.get(p, []) + g.bounds.get(g.tparams[i], [])
            if not all(self.satisfies(a, b) for b in needed):
                return False
        return True

    def require(self, node, t, trait, why):
        if self.satisfies(t, trait):
            return
        if is_param(t):
            self.err(node, f"{t[1]} is not known to implement {trait}, which {why}; add the bound {t[1]}: {trait}")
        base = self.base_of(t)
        ti = self.impls.get((trait, base)) if base else None
        if ti is not None:  # impl Show for Box<T: Show> exists, but this Box's argument lacks a bound
            g = self.gstructs.get(base) or self.genums.get(base)
            for i, (p, a) in enumerate(zip(ti.owner_params, self.inst[t[1]][1])):
                for b in ti.owner_bounds.get(p, []) + g.bounds.get(g.tparams[i], []):
                    if not self.satisfies(a, b):
                        self.err(
                            node,
                            f"{show(t)} does not implement {trait}, which {why}: impl {trait} for "
                            f"{base}<{', '.join(ti.owner_params)}> needs {p}: {b}, and {show(a)} does not implement {b}",
                        )
        hint = ""
        if trait in ("Num", "Hash"):
            hint = f" (only {' and '.join(sorted(NATIVE[trait]))} implement {trait})"
        elif trait in self.trait_methods and (is_struct(t) or is_enum(t)):
            sigs = "  ".join(self.sig_text(m, show(t)) for m in self.trait_methods[trait].values() if m.body is None)
            hint = (
                f"; add impl {trait} for {show(t)} {{ {sigs} }}" if sigs else f"; add impl {trait} for {show(t)} {{ }}"
            )
        self.err(node, f"{show(t)} does not implement {trait}, which {why}{hint}")

    def sig_text(self, m, self_name) -> str:
        """fn cmp(self, other: Point) -> int, as a trait method reads for a given type."""

        def w(t):
            return self_name if isinstance(t, TName) and t.name == "Self" else self.written_plain(t)

        ps = (["var self"] if m.self_mode == "var" else ["self"]) + [f"{n}: {w(t)}" for n, t in m.params]
        return f"fn {m.name}({', '.join(ps)})" + (f" -> {w(m.ret)}" if m.ret is not None else "")

    def written_plain(self, t) -> str:
        if isinstance(t, TFn):
            return f"fn({', '.join(self.written_plain(p) for p in t.params)})" + (
                f" -> {self.written_plain(t.ret)}" if t.ret is not None else ""
            )
        if isinstance(t, TList):
            return f"[{self.written_plain(t.elem)}]"
        if isinstance(t, TMap):
            return f"{{{self.written_plain(t.key)}: {self.written_plain(t.value)}}}"
        if t.args:
            return f"{t.name}<{', '.join(self.written_plain(a) for a in t.args)}>"
        return t.name

    def params_for(self, names, *bound_maps):
        """Opaque types for type parameters, each carrying the traits it is bounded by."""
        out = {}
        for i, n in enumerate(names):
            bs = set()
            for bm in bound_maps:
                if isinstance(bm, list):  # positional: the bounds a generic struct puts on its own parameters
                    bs |= set(bm[i]) if i < len(bm) else set()
                else:
                    bs |= set(bm.get(n, []))
            out[n] = ("param", n, self.closure(bs))
        return out

    def closure(self, traits) -> tuple:
        """The traits named and every trait they require (Ord brings Eq), sorted."""
        out, todo = set(), list(traits)
        while todo:
            t = todo.pop()
            if t not in out:
                out.add(t)
                todo += self.traits[t].supers if t in self.traits else []
        return tuple(sorted(out))

    def check_trait_sig(self, m, self_t):
        tm = self.trait_methods[m.trait][m.name]
        saved, self.tenv = self.tenv, {**getattr(m, "tenv", {}), "Self": self_t}
        want_params = [self.resolve(t) for _, t in tm.params]
        want_ret = self.resolve(tm.ret) if tm.ret is not None else "void"
        self.tenv = saved
        if m.self_mode != tm.self_mode:
            self.err(
                m,
                f"{m.name} must take {'var self' if tm.self_mode == 'var' else 'self'}, as trait {m.trait} declares it",
            )
        if m.param_types != want_params or m.ret_type != want_ret:
            self.err(m, f"{m.name} does not match trait {m.trait}: it must be {self.sig_text(tm, show(self_t))}")

    def snapshot(self):
        return (
            dict(self.structs),
            dict(self.enums),
            dict(self.funcs),
            dict(self.methods),
            dict(self.inst),
            list(self.pending),
            set(self.list_types),
            set(self.map_types),
        )

    def restore(self, snap):
        (
            self.structs,
            self.enums,
            self.funcs,
            self.methods,
            self.inst,
            self.pending,
            self.list_types,
            self.map_types,
        ) = snap

    def check_generic(self, f, tenv, self_t=None):
        """Check a generic function, method or trait default once, with its type parameters left open, so its body
        may use only what its bounds allow. Nothing it instantiates is kept."""
        snap = self.snapshot()
        g = copy.deepcopy(f)
        g.tenv, g.tparams = tenv, []
        self.sig(g)
        if self_t is not None:
            g.self_type = self_t
            if g.trait:
                self.check_trait_sig(g, self_t)
        self.func(g)
        self.restore(snap)

    def unify(self, tmpl, actual, params, bind):
        """Match a written type that mentions type parameters against an actual type, filling `bind`."""
        if actual is None:
            return
        if isinstance(tmpl, TName) and not tmpl.args and tmpl.name in params:
            old = bind.get(tmpl.name)
            if old is None or (old == "int" and actual == "float"):
                bind[tmpl.name] = actual
            return
        if isinstance(tmpl, TName) and tmpl.name in HANDLE_KINDS and is_handle(actual):
            if actual[0] == HANDLE_KINDS[tmpl.name] and len(tmpl.args) == 1 and len(actual) == 2:
                self.unify(tmpl.args[0], actual[1], params, bind)
            return
        if isinstance(tmpl, TName) and tmpl.args:
            if self.base_of(actual) == tmpl.name:
                for ta, aa in zip(tmpl.args, self.inst[actual[1]][1]):
                    self.unify(ta, aa, params, bind)
        elif isinstance(tmpl, TFn) and is_fn(actual) and len(tmpl.params) == len(actual[1]):
            for tp, ap in zip(tmpl.params, actual[1]):
                self.unify(tp, ap, params, bind)
            if tmpl.ret is not None and actual[2] is not None:
                self.unify(tmpl.ret, actual[2], params, bind)
        elif isinstance(tmpl, TList) and is_list(actual):
            self.unify(tmpl.elem, actual[1], params, bind)
        elif isinstance(tmpl, TMap) and is_map(actual):
            self.unify(tmpl.key, actual[1], params, bind)
            self.unify(tmpl.value, actual[2], params, bind)

    def infer(self, node, what, params, tmpls, args, ret_tmpl=None, want=None, example=None):
        """Type arguments for a generic call or literal, from its arguments and the type the context expects.
        Returns (bindings, checked args or None where an argument needed the bindings first)."""
        bind, checked = {}, []
        for a, t in zip(args, tmpls):
            try:
                c = self.expr(copy.deepcopy(a))  # a trial: values like [] or None need a type first
            except TypeErr:
                c = None
            checked.append(c)
            if c is not None:
                self.unify(t, c.ty, params, bind)
        for k, (a, t) in enumerate(zip(args, tmpls)):  # fn(x) => ... : x's type from the other arguments
            if checked[k] is None and isinstance(a, Lambda) and isinstance(t, TFn):
                saved, self.tenv = self.tenv, {**self.tenv, **bind}
                try:
                    ps = tuple(self.resolve(p) for p in t.params)
                except TypeErr:
                    ps = None
                finally:
                    self.tenv = saved
                if ps is not None:
                    try:
                        c = self._expr(copy.deepcopy(a), ("fn", ps, None))  # result type still open
                    except TypeErr:
                        c = None
                    if c is not None:
                        checked[k] = c
                        self.unify(t, c.ty, params, bind)
        if ret_tmpl is not None and want is not None:
            self.unify(ret_tmpl, want, params, bind)
        missing = [p for p in params if p not in bind]
        if missing:
            ex = example or (self.written(ret_tmpl) if ret_tmpl is not None else None)
            self.err(
                node,
                f"cannot tell what {', '.join(missing)} {'is' if len(missing) == 1 else 'are'} in {what}; "
                + (
                    f"write the type where the value goes, e.g. let x: {ex} = ..."
                    if ex
                    else "write the type where the value goes"
                ),
            )
        return bind, checked

    def written(self, t) -> str:
        """A type as written in the source, type parameters shown as int (for examples in messages)."""
        if isinstance(t, TFn):
            return f"fn({', '.join(self.written(p) for p in t.params)})" + (
                f" -> {self.written(t.ret)}" if t.ret is not None else ""
            )
        if isinstance(t, TList):
            return f"[{self.written(t.elem)}]"
        if isinstance(t, TMap):
            return f"{{{self.written(t.key)}: {self.written(t.value)}}}"
        if t.args:
            return f"{t.name}<{', '.join(self.written(a) for a in t.args)}>"
        if t.name in self.structs or t.name in self.enums or t.name in PRIMITIVES:
            return t.name
        return "int"

    def _unused(self):
        return None

    def generic_method(self, tname, mname):
        """A method of base<args>, created from the impl the first time it is called."""
        if (tname, mname) in self.methods:
            return self.methods[(tname, mname)]
        if tname not in self.inst:
            return None
        base, args = self.inst[tname]
        tmpl = self.gmethods.get(base, {}).get(mname)
        if tmpl is None:
            return None
        f = copy.deepcopy(tmpl)
        f.self_type = ("struct" if tname in self.structs else "enum", tname)
        f.owner, f.tenv = tname, {**dict(zip(tmpl.owner_params, args)), "Self": f.self_type}
        f.used_at = self.where
        self.nest(f, self.where)
        self.sig(f)
        self.methods[(tname, mname)] = f
        self.pending.append(f)
        return f

    def generic_func(self, e: Call, want):
        tmpl = self.gfuncs[e.fn]
        if len(e.args) != len(tmpl.params):
            self.err(e, f"{e.fn} takes {len(tmpl.params)} arguments, got {len(e.args)}")
        bind, checked = self.infer(
            e, f"this call to {e.fn}", tmpl.tparams, [t for _, t in tmpl.params], e.args, tmpl.ret, want
        )
        targs = [bind[p] for p in tmpl.tparams]
        for p, a in zip(tmpl.tparams, targs):
            for b in tmpl.bounds.get(p, []):
                self.require(e, a, b, f"{e.fn} needs for {p}")
        if any(self.has_param(a) for a in targs):  # inside a generic body: the types are enough, no instance
            saved, self.tenv = self.tenv, dict(zip(tmpl.tparams, targs))
            pts = [self.resolve(t) for _, t in tmpl.params]
            ret = self.resolve(tmpl.ret) if tmpl.ret is not None else "void"
            self.tenv = saved
            e.args = [self.coerce(c, t) if c is not None else self.expr(a, t) for a, c, t in zip(e.args, checked, pts)]
            e.ty, e.user = ret, True
            return e
        name = f"{e.fn}<{', '.join(show(a) for a in targs)}>"
        if name not in self.funcs:
            f = copy.deepcopy(tmpl)
            f.name, f.tenv, f.tparams = name, dict(zip(tmpl.tparams, targs)), []
            f.used_at = e.line
            self.nest(f, e.line)
            self.sig(f)
            self.funcs[name] = f
            self.pending.append(f)
        f = self.funcs[name]
        e.fn = name
        e.args = [
            self.coerce(c, t) if c is not None else self.expr(a, t) for a, c, t in zip(e.args, checked, f.param_types)
        ]
        e.ty, e.user = f.ret_type, True
        return e

    def sig(self, f):
        saved, self.tenv = self.tenv, getattr(f, "tenv", {})
        f.param_types = [self.resolve(t) for _, t in f.params]
        f.ret_type = self.resolve(f.ret) if f.ret is not None else "void"
        self.tenv = saved

    def note(self, t):
        if tensors.is_tensor(t):
            self.uses_tensors = True
        elif is_list(t):
            self.list_types.add(t)
            self.note(t[1])
        elif is_map(t):
            self.map_types.add(t)
            self.note(t[2])
        return t

    def find_var(self, name):
        for sc in reversed(self.scopes):
            if name in sc:
                return sc[name]
        return None

    # program ------------------------------------------------------------------------------------------------------
    def run(self):
        pre = parse(PRELUDE)
        for s in self.prog.structs + self.prog.enums:
            if s.name in ("Option", "Result"):
                self.err(
                    s,
                    f"{s.name} is built in: enum Option<T> {{ Some(T)  None }}, enum Result<T, E> {{ Ok(T)  Err(E) }}",
                )
            if s.name in HANDLE_KINDS:
                self.err(s, f"{s.name} is a built-in type")
        self.prog.enums = pre.enums + self.prog.enums
        seen = set()
        for s in self.prog.structs + self.prog.enums:
            if s.name in seen or s.name in PRIMITIVES:
                self.err(s, f"type {s.name!r} is defined twice" if s.name in seen else f"{s.name!r} is a built-in type")
            seen.add(s.name)
            for tp in s.tparams:
                if tp in PRIMITIVES or tp == s.name:
                    self.err(s, f"type parameter {tp!r} would hide a type")
            if s.tparams:
                (self.gstructs if s in self.prog.structs else self.genums)[s.name] = s
            else:
                (self.structs if s in self.prog.structs else self.enums)[s.name] = {}
        self.prog.structs = [s for s in self.prog.structs if not s.tparams]
        self.prog.enums = [s for s in self.prog.enums if not s.tparams]
        for en in self.prog.enums:
            vs = self.enums[en.name]
            for vname, types, vl in en.variants:
                if vname in vs:
                    raise TypeErr(f"enum {en.name} has two variants named {vname!r}", vl)
                vs[vname] = [self.resolve(t) for t in types]
        for s in self.prog.structs:
            seen = self.structs[s.name]
            for fname, ft, fl in s.fields:
                if fname in seen:
                    raise TypeErr(f"struct {s.name} has two fields named {fname!r}", fl)
                seen[fname] = self.resolve(ft)
        for s in self.prog.structs + self.prog.enums:  # a value type cannot hold itself
            self._no_cycle(s.name, [s.name], s)
        for f in self.prog.funcs:
            if f.name in self.funcs or f.name in self.gfuncs:
                self.err(f, f"function {f.name!r} is defined twice")
            if f.name in BUILTINS or f.name in ("Some", "Ok", "Err"):
                self.err(f, f"{f.name!r} is a built-in function")
            if f.tparams:
                if f.name == "main":
                    self.err(f, "main cannot be generic")
                self.gfuncs[f.name] = f
                continue
            self.funcs[f.name] = f
            self.sig(f)
            if f.extern:
                for t in list(f.param_types) + [f.ret_type]:
                    if tensors.is_tensor(t) and f.name.startswith("nls_"):  # the runtime's own (std.data batches)
                        self.uses_tensors = True
                        continue
                    if is_map(t) and f.name.startswith("nls_"):  # the runtime's own accessors (decision 0019)
                        continue
                    if not self.c_type(t):
                        self.err(
                            f,
                            f"extern functions take and return int, float, bool, str and lists of those, not {show(t)}",
                        )
        self.prog.funcs = [f for f in self.prog.funcs if not f.tparams]
        self.register_traits(pre.traits + self.prog.traits)
        for ti in self.prog.trait_impls:
            self.prog.methods += self.trait_impl(ti)
        for ti in self.prog.trait_impls:  # trait Ord: Eq means impl Ord for P needs impl Eq for P too
            for s in self.traits[ti.trait].supers:
                if (s, ti.owner) not in self.impls and ti.owner not in NATIVE.get(s, ()):
                    self.err(ti, f"{ti.trait} requires {s}, so {ti.owner} needs impl {s} for {ti.owner} as well")
        concrete = []
        for m in self.prog.methods:
            g = self.gstructs.get(m.owner) or self.genums.get(m.owner)
            if g is not None:
                if len(m.owner_params) != len(g.tparams):
                    self.err(
                        m,
                        f"write impl {m.owner}<{', '.join(g.tparams)}>: {m.owner} takes "
                        f"{len(g.tparams)} type argument{'s' if len(g.tparams) != 1 else ''}",
                    )
                ms = self.gmethods.setdefault(m.owner, {})
                if m.name in ms:
                    self.err(m, f"{m.owner} has two methods named {m.name!r}")
                if m.owner in self.gstructs and m.name in [f[0] for f in g.fields]:
                    self.err(m, f"{m.owner} has a field and a method named {m.name!r}")
                ms[m.name] = m
                continue
            if m.owner_params:
                self.err(m, f"{m.owner} has no type parameters")
            concrete.append(m)
            if m.owner in PRIMITIVES:
                if m.trait is None:
                    self.err(
                        m,
                        f"methods cannot be added to {m.owner} directly; declare a trait and write impl Trait for {m.owner}",
                    )
                if (m.owner == "str" and m.name in STR_METHODS) or (m.owner == "bytes" and m.name in BYTES_METHODS):
                    self.err(m, f"{m.owner} already has a method named {m.name!r}")
                if m.name in ("eq", "cmp"):
                    self.err(m, f"{m.owner} already has a method named {m.name!r}")
            elif m.owner not in self.structs and m.owner not in self.enums:
                self.err(m, f"impl for unknown type {m.owner!r}")
            if (m.owner, m.name) in self.methods:
                self.err(m, f"{m.owner} has two methods named {m.name!r}")
            if m.owner in self.structs and m.name in self.structs[m.owner]:
                self.err(m, f"{m.owner} has a field and a method named {m.name!r}")
            self.methods[(m.owner, m.name)] = m
            m.self_type = (
                m.owner if m.owner in PRIMITIVES else ("struct" if m.owner in self.structs else "enum", m.owner)
            )
            m.tenv = {"Self": m.self_type}
            self.sig(m)
            if m.trait:
                self.check_trait_sig(m, m.self_type)
        for c in self.prog.components:
            if c.name in self.components:
                self.err(c, f"component {c.name!r} is defined twice")
            is_type = any(c.name in d for d in (self.structs, self.enums, self.gstructs, self.genums))
            if c.name in self.funcs or c.name in self.gfuncs or is_type:
                self.err(c, f"{c.name!r} is the name of a component and of a {'type' if is_type else 'function'}")
            self.components[c.name] = c
        if "main" not in self.funcs and not self.prog.components:
            raise TypeErr("a program needs fn main()", 1)
        if "main" in self.funcs:
            m = self.funcs["main"]
            if m.params or m.ret_type not in ("void", "int"):
                self.err(m, "main takes no parameters and returns nothing or an int (the exit code)")
        self.prog.methods = concrete
        self.externs = [f for f in self.prog.funcs if f.extern]
        self.all_funcs = [f for f in self.prog.funcs if not f.extern] + concrete
        self.check_templates()
        for f in self.all_funcs:
            self.func(f)
        for c in self.prog.components:  # every component's props first: views use each other's
            self.component_props(c)
        for c in self.prog.components:
            self.component(c)
        while self.pending:  # instances can ask for more instances
            f = self.pending.pop(0)
            self.all_funcs.append(f)
            try:
                self.func(f)
            except TypeErr as err:
                raise TypeErr(f"{err.msg} (in {self.label(f)}, needed at {where(f.used_at)})", err.raw) from None
        return self

    def register_traits(self, traits):
        for t in traits:
            if t.name in self.traits:
                self.err(t, f"trait {t.name!r} is defined twice")
            if (
                t.name in PRIMITIVES
                or t.name in self.structs
                or t.name in self.enums
                or t.name in self.gstructs
                or t.name in self.genums
            ):
                self.err(t, f"{t.name!r} is already a type")
            ms = {}
            for f in t.methods:
                if f.name in ms:
                    self.err(f, f"trait {t.name} has two methods named {f.name!r}")
                ms[f.name] = f
            self.traits[t.name] = t
            self.trait_methods[t.name] = ms
        for t in traits:
            for s in t.supers:
                if s not in self.traits:
                    self.err(t, f"unknown trait {s!r}")
                if t.name in self.closure([s]):
                    self.err(t, f"trait {t.name} requires itself through {s}")
            for s in self.closure(t.supers):
                for n in self.trait_methods[t.name]:
                    if n in self.trait_methods[s]:
                        self.err(t, f"trait {t.name} and the trait it requires, {s}, both declare {n!r}")

    def trait_impl(self, ti):
        """Check impl Trait for Type against the trait, and return its methods with the trait's defaults filled in."""
        if ti.trait not in self.traits:
            self.err(ti, f"unknown trait {ti.trait!r}")
        if ti.trait in ("Num", "Hash"):
            self.err(ti, f"{ti.trait} cannot be implemented; only {' and '.join(sorted(NATIVE[ti.trait]))} have it")
        g = self.gstructs.get(ti.owner) or self.genums.get(ti.owner)
        if ti.owner in NATIVE.get(ti.trait, ()):
            self.err(ti, f"{ti.owner} already implements {ti.trait}")
        if g is None and ti.owner not in PRIMITIVES and ti.owner not in self.structs and ti.owner not in self.enums:
            self.err(ti, f"impl for unknown type {ti.owner!r}")
        if g is not None and len(ti.owner_params) != len(g.tparams):
            self.err(
                ti,
                f"write impl {ti.trait} for {ti.owner}<{', '.join(g.tparams)}>: {ti.owner} takes "
                f"{len(g.tparams)} type argument{'s' if len(g.tparams) != 1 else ''}",
            )
        if g is None and ti.owner_params:
            self.err(ti, f"{ti.owner} has no type parameters")
        if (ti.trait, ti.owner) in self.impls:
            self.err(ti, f"{ti.owner} implements {ti.trait} twice")
        self.impls[(ti.trait, ti.owner)] = ti
        wanted = self.trait_methods[ti.trait]
        written = {}
        for m in ti.methods:
            if m.name not in wanted:
                self.err(m, f"{m.name} is not a method of trait {ti.trait}")
            if m.name in written:
                self.err(m, f"{ti.owner} has two methods named {m.name!r}")
            if m.tparams:
                self.err(m, f"{m.name} cannot have type parameters of its own; trait {ti.trait} declares none")
            written[m.name] = m
        missing = [n for n, f in wanted.items() if f.body is None and n not in written]
        if missing:
            self.err(
                ti,
                f"impl {ti.trait} for {ti.owner} is missing "
                + ", ".join(self.sig_text(wanted[n], ti.owner) for n in missing),
            )
        out = list(ti.methods)
        for n, f in wanted.items():
            if n not in written:
                d = copy.deepcopy(f)
                d.owner, d.owner_params, d.owner_bounds = ti.owner, list(ti.owner_params), dict(ti.owner_bounds)
                d.trait, d.pub, d.line = ti.trait, True, f.line
                out.append(d)
        return out

    def check_templates(self):
        """Check every generic function, generic method and trait default once, with its type parameters open."""
        for f in self.gfuncs.values():
            self.check_generic(f, self.params_for(f.tparams, f.bounds))
        for base, ms in self.gmethods.items():
            g = self.gstructs.get(base) or self.genums.get(base)
            for m in ms.values():
                snap = self.snapshot()  # the open instance below must not reach the C output
                own = [g.bounds.get(p, []) for p in g.tparams]
                tenv = self.params_for(m.owner_params, own, m.owner_bounds)
                self_t = self.instantiate(base, [tenv[p] for p in m.owner_params], m)
                tenv["Self"] = self_t
                self.check_generic(m, tenv, self_t)
                self.restore(snap)
        for name, ms in self.trait_methods.items():
            for f in ms.values():
                if f.body is not None:
                    self_t = ("param", "Self", self.closure([name]))
                    self.check_generic(f, {"Self": self_t}, self_t)

    def c_type(self, t) -> bool:
        return t in PRIMITIVES or t == "void" or (is_list(t) and t[1] != "void" and self.c_type(t[1]))

    def _children(self, name):
        if name in self.structs:
            return list(self.structs[name].values())
        return [t for ts in self.enums[name].values() for t in ts]

    def _no_cycle(self, name, path, node):
        for ft in self._children(name):
            if is_struct(ft) or is_enum(ft):
                if ft[1] in path:
                    self.err(
                        node,
                        f"{'enum' if path[0] in self.enums else 'struct'} {path[0]} contains itself ({' -> '.join(path + [ft[1]])}); "
                        "use a list to refer to another value of the same type",
                    )
                self._no_cycle(ft[1], path + [ft[1]], node)

    def func(self, f: Func):
        self.fn = f
        self.tenv = getattr(f, "tenv", {})
        self.loops = 0
        self.scopes = [{}]
        if f.self_mode:
            self.scopes[0]["self"] = (f.self_type, f.self_mode == "var")
        for (pname, _), pt in zip(f.params, f.param_types):
            if pname in self.scopes[0]:
                self.err(f, f"parameter {pname!r} appears twice")
            self.scopes[0][pname] = (pt, False)
        self.block(f.body, new_scope=False)
        if f.ret_type != "void" and not self.returns(f.body):
            self.err(f, f"function {f.name} can reach its end without returning {an(f.ret_type)}")
        self.tenv = {}

    # components (decision 0006) ---------------------------------------------------------------------------------
    def component_props(self, c: Component):
        self.tenv = {}
        c.prop_types = {}
        for name, t, _, line in c.params:
            if name in c.prop_types:
                raise TypeErr(f"component {c.name} has two props named {name!r}", line)
            c.prop_types[name] = self.resolve(t)
            if name == "children" and c.prop_types[name] != "View":
                raise TypeErr("children holds the markup between a component's tags, so its type is View", line)

    def component(self, c: Component):
        """Check a component: props, then state, functions, lets, handlers and the view, in one scope."""
        holder = Func(c.name.rsplit(".", 1)[-1], [], None, [], line=c.line)
        holder.param_types, holder.ret_type, holder.module, holder.tenv = [], "void", c.module, {}
        self.fn, self.tenv, self.loops, self.lambdas = holder, {}, 0, []
        self.scopes = [{}]
        self.comp_names = {}

        def declare(node, name, ty, mutable, kind):
            if name in self.comp_names:
                self.err(node, f"component {holder.name} already has a {self.comp_names[name]} named {name!r}")
            self.comp_names[name] = kind
            self.scopes[0][name] = (ty, mutable)

        c.defaults = {}
        for name, _, default, line in c.params:
            ty = c.prop_types[name]
            if default is not None:
                c.defaults[name] = self.expr(default, ty)
            declare(Node(line=line), name, ty, False, "prop")
        for st in c.states:
            want = self.resolve(st.type) if st.type is not None else None
            st.value = self.expr(st.value, want)
            if st.value.ty == "void":
                self.err(st, "this expression has no value")
            st.ty = want or st.value.ty
            if st.ty == "View":
                self.err(st, "state cannot hold a View; keep the data in state and build the view from it")
            declare(st, st.name, st.ty, "state", "state")
        for f in c.funcs:
            if f.tparams or f.self_mode:
                self.err(f, "a function inside a component cannot be generic or take self")
            self.sig(f)
            f.tenv = {}
            declare(f, f.name, ("fn", tuple(f.param_types), f.ret_type), False, "fn")
        for st in c.lets:
            self.stmt(st)
            self.comp_names[st.name] = "let"
        for f in c.funcs:
            self.fn, self.loops = f, 0
            self.scopes.append({})
            for (pname, _), pt in zip(f.params, f.param_types):
                self.declare(f, pname, pt, False)
            self.block(f.body, new_scope=False)
            if f.ret_type != "void" and not self.returns(f.body):
                self.err(f, f"function {f.name} can reach its end without returning {an(f.ret_type)}")
            self.scopes.pop()
            f.component = c
        self.fn = holder
        seen = set()
        for h in c.handlers:
            key = (h.event, h.target)
            if key in seen:
                self.err(h, f"on {h.event}{f'({h.target})' if h.target else ''} is written twice")
            seen.add(key)
            if h.target is not None and self.comp_names.get(h.target) not in ("state", "prop"):
                self.err(h, f"on change needs a state or prop name, and {h.target!r} is not one")
            self.block(h.body)
        self.markup(c.view)
        self.comp_names = {}
        self.scopes = []

    def markup(self, nodes):
        for n in nodes:
            if isinstance(n, Text):
                continue
            if isinstance(n, Embed):
                n.expr = self.expr(n.expr)
                t = n.expr.ty
                if t not in ("str", "int", "float", "View"):
                    hint = " (use if to choose what to show)" if t == "bool" else ""
                    self.err(n, f"markup can show str, int, float or View values, not {an(t)}{hint}")
            elif isinstance(n, MIf):
                n.cond = self.expr(n.cond, "bool")
                self.markup_scope(n.then)
                self.markup_scope(n.other)
            elif isinstance(n, MFor):
                self.scopes.append({})
                if n.hi is not None:
                    n.seq, n.hi = self.expr(n.seq, "int"), self.expr(n.hi, "int")
                    self.declare(n, n.var, "int", False)
                else:
                    n.seq = self.expr(n.seq)
                    if not is_list(n.seq.ty):
                        self.err(n, f"for in markup needs a list or a range a..b, not {an(n.seq.ty)}")
                    self.declare(n, n.var, n.seq.ty[1], False)
                self.markup(n.body)
                self.scopes.pop()
            elif isinstance(n, Element):
                if n.tag in self.components:
                    self.component_use(n)
                else:
                    self.element(n)

    def markup_scope(self, nodes):
        self.scopes.append({})
        self.markup(nodes)
        self.scopes.pop()

    def element(self, n: Element):
        tag = n.tag
        if tag[:1].isupper() or "." in tag:
            short = tag.rsplit(".", 1)[-1]
            what = (
                "a type"
                if any(tag in d for d in (self.structs, self.enums, self.gstructs, self.genums))
                else "a function"
                if tag in self.funcs
                else None
            )
            self.err(n, f"{short} is {what}, not a component" if what else f"unknown component {short!r}")
        if tag not in HTML_TAGS:
            self.err(n, f"unknown element <{tag}>")
        if tag in VOID_TAGS and n.children:
            self.err(n, f"<{tag}> cannot have children")
        attrs = []
        for name, v, line in n.attrs:
            node = Node(line=line)
            if name.startswith("on:"):
                attrs.append((name, self.event_handler(node, name, v), line))
                continue
            if name in ATTR_RENAMED:
                self.err(node, f"write {ATTR_RENAMED[name]}, not {name}")
            if name[:2] == "on" and name[2:3].isupper():
                self.err(node, f"events are written on:{name[2:].lower()}, not {name}")
            if name == "style":
                self.err(
                    node,
                    "write styles in a style block and use class, and style:name={value} for a value that changes "
                    "as the page runs",
                )
            v = self.expr(v)
            if name in ("class", "id", "href", "src") and v.ty != "str":
                self.err(node, f"{name} takes a str, not {an(v.ty)}")
            if v.ty not in ("str", "int", "float", "bool"):
                self.err(node, f"an attribute takes str, int, float or bool, not {an(v.ty)}")
            attrs.append((name, v, line))
        n.attrs = attrs
        self.markup_scope(n.children)

    def event_handler(self, node, name, v):
        event = name[3:]
        if event not in EVENTS:
            self.err(node, f"unknown event {name}")
        value = EVENTS[event]  # what the handler may take: () always, and the value this event carries
        if isinstance(v, Lambda) and len(v.params) == 1 and value:
            v = self.expr(v, ("fn", (value[0],), "void"))
        else:
            v = self.expr(v, ("fn", (), "void") if isinstance(v, Lambda) else None)
        t = v.ty
        ok = is_fn(t) and t[2] == "void" and (t[1] == () or (len(t[1]) == 1 and t[1][0] in value))
        if not ok:
            takes = "fn()" + "".join(f" or fn({x})" for x in value)
            self.err(node, f"{name} takes {takes} returning nothing, not {an(t)}")
        return v

    def component_use(self, n: Element):
        c = self.components[n.tag]
        short = n.tag.rsplit(".", 1)[-1]
        given = set()
        attrs = []
        for name, v, line in n.attrs:
            node = Node(line=line)
            if name == "key":
                attrs.append((name, self.expr(v), line))
                continue
            if name.startswith("on:"):
                self.err(node, f"{short} is a component: pass a function prop (like on_click={{...}}), not {name}")
            if name not in c.prop_types:
                close = [p for p in c.prop_types if p.replace("_", "") == name.replace("_", "").lower()]
                hint = f" (did you mean {close[0]}?)" if close else ""
                self.err(node, f"{short} has no prop {name!r}{hint}")
            if name == "children":
                self.err(node, f"children of {short} go between <{short}> and </{short}>")
            given.add(name)
            attrs.append((name, self.expr(v, c.prop_types[name]), line))
        n.attrs = attrs
        if n.children:
            if "children" not in c.prop_types:
                self.err(n, f"{short} takes no children (add a prop children: View to {short})")
            given.add("children")
            self.markup_scope(n.children)
        for name, _, default, _ in c.params:
            if default is None and name not in given:
                self.err(n, f"<{short}> needs the prop {name!r}")

    def label(self, f) -> str:
        return f"{f.owner}.{f.name}" if f.owner else f.name

    def returns(self, body) -> bool:
        for s in body:
            if isinstance(s, Return):
                return True
            if isinstance(s, If) and s.other and self.returns(s.then) and self.returns(s.other):
                return True
            if isinstance(s, While) and isinstance(s.cond, Lit) and s.cond.value is True and not self._breaks(s.body):
                return True
            if isinstance(s, Match) and all(self.returns(b) for _, b in s.arms):
                return True
        return False

    def _breaks(self, body) -> bool:
        for s in body:
            if isinstance(s, Break):
                return True
            if isinstance(s, If) and (self._breaks(s.then) or self._breaks(s.other)):
                return True
            if isinstance(s, Match) and any(self._breaks(b) for _, b in s.arms):
                return True
        return False

    # statements ---------------------------------------------------------------------------------------------------
    def lookup(self, node, name):
        for i in range(len(self.scopes) - 1, -1, -1):
            if name in self.scopes[i]:
                ty, mutable = self.scopes[i][name]
                if i == 0 and name in self.comp_names:  # a component's prop, state, let or fn: not copied
                    node.comp = self.comp_names[name]
                    return ty, mutable
                captured = False
                for first, lam in self.lambdas:  # declared outside a closure: captured by it
                    if i < first:
                        lam.captures.setdefault(name, ty)
                        captured = True
                return (ty, False) if captured else (ty, mutable)
        if name in self.structs or name in self.enums or name in self.gstructs or name in self.genums:
            self.err(node, f"{name.rsplit('.', 1)[-1]} is a type, not a value")
        if name in BUILTINS:
            self.err(node, f"{name} is built in and cannot be passed as a value; wrap it: fn(x) => {name}(x)")
        self.err(node, f"unknown name {name!r}")

    def declare(self, node, name, ty, mutable):
        if name in self.scopes[-1]:
            self.err(node, f"{name!r} is already declared in this block")
        self.scopes[-1][name] = (ty, mutable)

    def block(self, body, new_scope=True):
        if new_scope:
            self.scopes.append({})
        for s in body:
            self.stmt(s)
        if new_scope:
            self.scopes.pop()

    def stmt(self, s):
        if isinstance(s, Let):
            want = self.resolve(s.type) if s.type is not None else None
            s.value = self.expr(s.value, want)
            if s.value.ty == "void":
                self.err(s, "this expression has no value")
            ty = want or s.value.ty
            s.ty = ty
            if s.name == "_":  # let _ = value: computed and dropped; _ can be bound again and never read
                self.discards = getattr(self, "discards", 0) + 1
                s.name = f"_{self.discards}_"
            self.declare(s, s.name, ty, s.mutable)
        elif isinstance(s, Assign):
            tt = self.target(s.target)
            if s.op == "=":
                s.value = self.expr(s.value, tt)
            elif s.op[:-1] in BITWISE:
                s.value = self.bitwise(s, s.op[:-1], tt, self.expr(s.value), s.op)
            elif tensors.is_tensor(tt):
                s.value = tensors.check_compound(self, s, tt, self.expr(s.value))
            else:
                op = s.op[0]
                b = self.expr(s.value)
                res = self.arith(s, op, tt, b.ty)
                if res != tt:
                    self.err(s, f"{s.op} would change {an(tt)} into {an(res)}")
                s.value = b
        elif isinstance(s, If):
            s.cond = self.expr(s.cond, "bool")
            self.block(s.then)
            if s.other:
                self.block(s.other)
        elif isinstance(s, While):
            s.cond = self.expr(s.cond, "bool")
            self.loops += 1
            self.block(s.body)
            self.loops -= 1
        elif isinstance(s, ForRange):
            s.lo, s.hi = self.expr(s.lo, "int"), self.expr(s.hi, "int")
            self.scopes.append({})
            self.declare(s, s.var, "int", False)
            self.loops += 1
            self.block(s.body)
            self.loops -= 1
            self.scopes.pop()
        elif isinstance(s, Match):
            self.match(s)
        elif isinstance(s, ForEach):
            s.seq = self.expr(s.seq)
            if not (is_list(s.seq.ty) or is_map(s.seq.ty) or s.seq.ty == "bytes" or s.seq.ty[0] == "chan"):
                self.err(s, f"for ... in needs a list, a map, bytes, a Channel or a range a..b, not {an(s.seq.ty)}")
            self.scopes.append({})
            self.declare(s, s.var, "int" if s.seq.ty == "bytes" else s.seq.ty[1], False)
            self.loops += 1
            self.block(s.body)
            self.loops -= 1
            self.scopes.pop()
        elif isinstance(s, Return):
            rt = self.fn.ret_type
            if s.value is None:
                if rt != "void":
                    self.err(s, f"{self.fn.name} must return {an(rt)}")
            else:
                if rt == "void":
                    self.err(s, f"{self.fn.name} returns nothing")
                s.value = self.expr(s.value, rt)
        elif isinstance(s, (Break, Continue)):
            if not self.loops:
                self.err(s, f"{'break' if isinstance(s, Break) else 'continue'} outside a loop")
        elif isinstance(s, ExprStmt):
            s.expr = self.expr(s.expr)
            awaits = isinstance(s.expr, Field) and s.expr.name == "await" and is_handle(s.expr.obj.ty)
            if not isinstance(s.expr, (Call, Method, Invoke)) and not awaits:
                self.err(s, "this value is computed and then thrown away")
        else:
            self.err(s, f"unknown statement {type(s).__name__}")

    def match(self, s: Match):
        s.subject = self.expr(s.subject)
        t = s.subject.ty
        seen, wild = set(), False
        if is_enum(t):
            variants = self.enums[t[1]]
        elif t in ("int", "str", "bool"):
            variants = None
        else:
            self.err(s, f"cannot match on {an(t)} (enums, int, str and bool can be matched)")
        for pat, body in s.arms:
            if wild:
                self.err(pat, "this case can never be reached: an earlier _ takes everything")
            self.scopes.append({})
            if isinstance(pat, PWild):
                wild = True
            elif isinstance(pat, PVariant):
                if variants is None:
                    self.err(pat, f"{pat.name} is not a value of {show(t)}; use a literal or _")
                if pat.name not in variants:
                    self.err(pat, f"{t[1]} has no variant {pat.name!r}")
                if pat.name in seen:
                    self.err(pat, f"{pat.name} is matched twice")
                seen.add(pat.name)
                payload = variants[pat.name]
                if len(pat.binds) != len(payload):
                    self.err(
                        pat,
                        f"{pat.name} holds {len(payload)} value{'s' if len(payload) != 1 else ''}, "
                        f"{len(pat.binds)} name{'s' if len(pat.binds) != 1 else ''} given",
                    )
                for b, bt in zip(pat.binds, payload):
                    if b != "_":
                        self.declare(pat, b, bt, False)
            else:
                if variants is not None:
                    self.err(pat, f"{t[1]} values are matched by variant, not by literal")
                if pat.lit.kind != t:
                    self.err(pat, f"{an(pat.lit.kind)} pattern cannot match {an(t)}")
                if pat.lit.value in seen:
                    self.err(pat, f"{pat.lit.value!r} is matched twice")
                seen.add(pat.lit.value)
                pat.lit = self.expr(pat.lit)
            self.block(body, new_scope=False)
            self.scopes.pop()
        if not wild:
            if variants is not None:
                missing = [v for v in variants if v not in seen]
                if missing:
                    self.err(s, f"match does not cover {', '.join(missing)} (add them or _)")
            elif not (t == "bool" and seen == {True, False}):
                self.err(s, f"match on {show(t)} needs a _ case for the values not listed")

    def target(self, t):
        """Type of an assignable place, checking it may be changed."""
        if isinstance(t, Name):
            ty, mutable = self.lookup(t, t.id)
            if not mutable:
                self.not_mutable(t, t.id)
            t.ty = ty
            return ty
        if isinstance(t, Field):
            self.place_root_mutable(t.obj)
            ot = self.expr(t.obj)
            t.obj = ot
            return self.field_type(t, ot.ty)
        if isinstance(t, Index):
            t.obj = self.expr(t.obj)
            if is_map(t.obj.ty):
                t.idx = self.expr(t.idx, t.obj.ty[1])
                t.ty = t.obj.ty[2]
                return t.ty
            if t.obj.ty == "bytes":
                t.idx = self.expr(t.idx, "int")
                t.ty = "int"
                return t.ty
            if tensors.is_tensor(t.obj.ty):
                self.err(t, "tensor elements are set with t.set(i, j, value)")
            if not is_list(t.obj.ty):
                self.err(t, f"only list, map and bytes elements can be assigned by index, not {show(t.obj.ty)}")
            t.idx = self.expr(t.idx, "int")
            t.ty = t.obj.ty[1]
            return t.ty
        self.err(t, "cannot assign to this")

    def place_root_mutable(self, e):
        """p.x = ... needs p to be a var, unless the path goes through a list element (lists are shared)."""
        if isinstance(e, Name):
            ty, mutable = self.lookup(e, e.id)
            if not mutable:
                self.not_mutable(e, e.id)
        elif isinstance(e, Field):
            self.place_root_mutable(e.obj)
        elif isinstance(e, Index):
            return
        else:
            self.err(e, "cannot assign to a field of a temporary value")

    def not_mutable(self, node, name):
        kind = self.comp_names.get(name)
        if kind == "prop":
            self.err(node, f"{name!r} is a prop and cannot be changed; keep a value that changes in state")
        if kind == "let":
            self.err(node, f"{name!r} is worked out from other values; change the state it reads instead")
        if any(name in lam.captures for _, lam in self.lambdas):
            self.err(
                node,
                f"a closure cannot change {name!r}: it holds a copy made when the closure was created "
                "(put the value in a list or struct field to share it)",
            )
        self.err(node, f"{name!r} cannot be changed (declare it with var)")

    def field_type(self, node, t):
        if not is_struct(t):
            self.err(node, f"{show(t)} has no fields")
        fields = self.structs[t[1]]
        if node.name not in fields:
            self.err(node, f"{t[1]} has no field {node.name!r}")
        node.ty = fields[node.name]
        return node.ty

    # expressions --------------------------------------------------------------------------------------------------
    def expr(self, e, want=None):
        e = self._expr(e, want)
        self.note(e.ty)
        return self.coerce(e, want) if want is not None else e

    def coerce(self, e, want):
        """An already checked expression as type `want` (an int becomes a float; nothing else converts)."""
        if e.ty == want:
            return e
        if want == "float" and e.ty == "int":
            c = Call("float", [e], line=e.line)
            c.ty, c.user = "float", False
            return c
        self.err(e, f"expected {an(want)}, found {an(e.ty)}")

    def param_op(self, e, a, b):
        """An operator on values of a type parameter: allowed when the parameter's bounds provide it."""
        if a != b:
            self.err(e, f"cannot apply {e.op} to {show(a)} and {show(b)}")
        if e.op in ("+", "-", "*", "/", "%"):
            self.require(e, a, "Num", f"{e.op} needs")
            e.ty = a
            return e
        self.require(e, a, "Eq" if e.op in ("==", "!=") else "Ord", f"{e.op} needs")
        e.ty = "bool"
        return e

    def trait_op(self, e, t):
        """== and != on a type with impl Eq call its eq; <, >, <=, >= on a type with impl Ord compare its cmp to 0."""
        trait, mname = ("Eq", "eq") if e.op in ("==", "!=") else ("Ord", "cmp")
        self.require(e, t, trait, f"{e.op} needs")
        f = self.generic_method(t[1], mname)
        call = Method(e.a, mname, [e.b], line=e.line)
        call.func, call.ty, call.static = f, f.ret_type, False
        if trait == "Eq":
            if e.op == "==":
                return call
            out = Unary("!", call, line=e.line)
            out.ty = "bool"
            return out
        zero = Lit(0, "int", line=e.line)
        zero.ty = "int"
        out = Binary(e.op, call, zero, line=e.line)
        out.ty = "bool"
        return out

    def param_method(self, e, t, static=False):
        """value.method(...) where the value's type is a type parameter: the method comes from one of its bounds."""
        found = [b for b in t[2] if e.name in self.trait_methods.get(b, {})]
        if not found:
            bounds = " + ".join(t[2]) if t[2] else "none"
            self.err(e, f"{t[1]} has no method {e.name!r} (its bounds: {bounds})")
        if len(found) > 1:
            self.err(e, f"{e.name} is declared by both {found[0]} and {found[1]}, so {t[1]}.{e.name} is ambiguous")
        tm = self.trait_methods[found[0]][e.name]
        f = copy.deepcopy(tm)
        f.owner, f.tenv, f.body = t[1], {"Self": t}, None
        self.sig(f)
        return self.user_method(e, f, static)

    def static_trait_call(self, e, t):
        """Type.method(...) where the type is a type parameter, Self or a primitive."""
        e.static = True
        if is_param(t):
            return self.param_method(e, t, static=True)
        f = None
        if is_struct(t) or is_enum(t):
            f = self.generic_method(t[1], e.name)
        elif t in PRIMITIVES:
            f = self.methods.get((t, e.name))
        if f is None:
            self.err(e, f"{show(t)} has no method {e.name!r}")
        return self.user_method(e, f, True)

    def bitwise(self, node, op, a, b, shown=None):
        """Checks `a op b` for a bitwise operator, where b is the checked right side, and returns b. Both sides are
        ints; a shift count written as a number must be from 0 to 63 (others are checked when the program runs)."""
        if a != "int" or b.ty != "int":
            hint = " (for bools, use && and ||)" if a == b.ty == "bool" and op in ("&", "|") else ""
            self.err(node, f"{shown or op} needs two ints, found {an(a)} and {an(b.ty)}{hint}")
        if op in SHIFTS and isinstance(b, Lit) and not 0 <= b.value <= 63:
            self.err(node, f"cannot shift by {b.value}: the count must be from 0 to 63")
        return b

    def arith(self, node, op, a, b):
        if op == "+" and a == "str" and b == "str":
            return "str"
        if a in NUMERIC and b in NUMERIC:
            return "int" if a == b == "int" else "float"
        self.err(node, f"cannot apply {op} to {show(a)} and {show(b)}")

    def _expr(self, e, want):
        if isinstance(e, Lit):
            e.ty = e.kind
            return e
        if isinstance(e, Lambda):
            return self.lambda_(e, want)
        if isinstance(e, Invoke):
            return self.invoke(e)
        if isinstance(e, Name) and self.find_var(e.id) is None and (e.id in self.funcs or e.id in self.gfuncs):
            return self.func_ref(e, want)
        if isinstance(e, Name):
            if e.id == "None" and self.find_var("None") is None:
                return self.enum_lit(e, "Option", "None", [], want)
            e.ty = self.lookup(e, e.id)[0]
            return e
        if isinstance(e, Try):
            return self.try_(e)
        if isinstance(e, Unary):
            if e.op == "-":
                e.a = self.expr(e.a)
                if is_param(e.a.ty):
                    self.require(e, e.a.ty, "Num", "negation needs")
                elif tensors.is_tensor(e.a.ty):
                    pass
                elif e.a.ty not in NUMERIC:
                    self.err(e, f"cannot negate {an(e.a.ty)}")
                e.ty = e.a.ty
            elif e.op == "~":
                e.a = self.expr(e.a)
                if e.a.ty != "int":
                    self.err(e, f"~ needs an int, found {an(e.a.ty)}")
                e.ty = "int"
            else:
                e.a = self.expr(e.a, "bool")
                e.ty = "bool"
            return e
        if isinstance(e, Binary):
            if e.op in ("&&", "||"):
                e.a, e.b = self.expr(e.a, "bool"), self.expr(e.b, "bool")
                e.ty = "bool"
                return e
            e.a = self.expr(e.a)
            if e.op in BITWISE:
                e.b = self.bitwise(e, e.op, e.a.ty, self.expr(e.b))
                e.ty = "int"
                return e
            e.b = self.expr(e.b)
            a, b = e.a.ty, e.b.ty
            if is_param(a) or is_param(b):
                return self.param_op(e, a, b)
            if tensors.is_tensor(a) or tensors.is_tensor(b):
                return tensors.check_binary(self, e)
            if e.op == "@":
                self.err(e, f"@ multiplies two tensors, not {show(a)} and {show(b)}")
            if e.op in ("==", "!=", "<", ">", "<=", ">=") and a == b and (is_struct(a) or is_enum(a)):
                return self.trait_op(e, a)
            if e.op in ("+", "-", "*", "/", "%"):
                if e.op == "%" and not (a in NUMERIC and b in NUMERIC):
                    self.err(e, f"cannot apply % to {show(a)} and {show(b)}")
                e.ty = self.arith(e, e.op, a, b)
                if e.ty == "float":
                    e.a, e.b = self.coerce(e.a, "float"), self.coerce(e.b, "float")
                return e
            # comparisons
            if a in NUMERIC and b in NUMERIC:
                if a != b:
                    e.a, e.b = self.coerce(e.a, "float"), self.coerce(e.b, "float")
            elif a == b == "str" or a == b == "bytes":
                pass
            elif a == b == "bool" and e.op in ("==", "!="):
                pass
            else:
                self.err(e, f"cannot compare {show(a)} with {show(b)} using {e.op}")
            e.ty = "bool"
            return e
        if isinstance(e, Call):
            return self.call(e, want)
        if isinstance(e, Method):
            return self.method(e, want)
        if isinstance(e, Field):
            if (
                isinstance(e.obj, Name)
                and (e.obj.id in self.enums or e.obj.id in self.genums)
                and self.find_var(e.obj.id) is None
            ):
                return self.enum_lit(e, e.obj.id, e.name, [], want)
            e.obj = self.expr(e.obj)
            if e.name == "await" and isinstance(e.obj.ty, tuple) and e.obj.ty[0] in ("task", "thread"):
                e.ty = e.obj.ty[1]
                return e
            self.field_type(e, e.obj.ty)
            return e
        if isinstance(e, Index):
            e.obj = self.expr(e.obj)
            if is_map(e.obj.ty):
                e.idx = self.expr(e.idx, e.obj.ty[1])
                e.ty = e.obj.ty[2]
                return e
            if e.obj.ty == "bytes":
                e.idx = self.expr(e.idx, "int")
                e.ty = "int"
                return e
            if tensors.is_tensor(e.obj.ty):
                self.err(e, "tensor elements are read with t.at(i, j), and t.select(axis, i) takes one slice")
            if not is_list(e.obj.ty):
                self.err(e, f"cannot index {an(e.obj.ty)}")
            e.idx = self.expr(e.idx, "int")
            e.ty = e.obj.ty[1]
            return e
        if isinstance(e, ListLit):
            if not e.items:
                if want is None or not is_list(want):
                    self.err(e, "an empty list needs a type: let xs: [int] = []")
                e.ty = want
                return e
            elem = want[1] if want is not None and is_list(want) else None
            empty = lambda x: isinstance(x, ListLit) and not x.items  # noqa: E731  (typed from the others)
            known = [self.expr(x, elem) for x in e.items if not empty(x)]
            if elem is None and not known:
                self.err(e, "a list of empty lists needs a type: let xs: [[int]] = [[]]")
            elem = elem or known[0].ty
            if elem == "int" and any(x.ty == "float" for x in known):
                elem = "float"
            it = iter(known)
            items = [self.expr(x, elem) if empty(x) else next(it) for x in e.items]
            if elem == "int" and any(x.ty == "float" for x in items):
                elem = "float"
            e.items = [self.coerce(x, elem) for x in items]
            e.ty = ("list", elem)
            return e
        if isinstance(e, MapLit):
            if not e.pairs:
                if want is None or not is_map(want):
                    self.err(e, "an empty map needs a type: let m: {str: int} = {}")
                e.ty = want
                return e
            kt = want[1] if want is not None and is_map(want) else None
            vt = want[2] if want is not None and is_map(want) else None
            keys = [self.expr(k, kt) for k, _ in e.pairs]
            vals = [self.expr(v, vt) for _, v in e.pairs]
            kt = kt or keys[0].ty
            if kt not in KEY_TYPES:
                self.err(e, f"map keys must be int, str or bool, not {show(kt)}")
            vt = vt or ("float" if vals[0].ty == "int" and any(v.ty == "float" for v in vals) else vals[0].ty)
            e.pairs = [(self.coerce(k, kt), self.coerce(v, vt)) for k, v in zip(keys, vals)]
            e.ty = self.note(("map", kt, vt))
            return e
        if isinstance(e, StructLit):
            if e.name in self.gstructs:
                g = self.gstructs[e.name]
                if want is not None and self.base_of(want) == e.name:
                    e.name = want[1]
                else:
                    tm = {f[0]: f[1] for f in g.fields}
                    known = [(fe, tm[fn]) for fn, fe in e.fields if fn in tm]
                    bind, _ = self.infer(
                        e,
                        f"this {e.name}",
                        g.tparams,
                        [t for _, t in known],
                        [fe for fe, _ in known],
                        example=f"{e.name}<{', '.join('int' for _ in g.tparams)}>",
                    )
                    e.name = self.instantiate(e.name, [bind[p] for p in g.tparams], e)[1]
            if e.name not in self.structs:
                self.err(e, f"unknown struct {e.name!r}")
            fields = self.structs[e.name]
            given = {}
            for fname, fe in e.fields:
                if fname not in fields:
                    self.err(e, f"{e.name} has no field {fname!r}")
                if fname in given:
                    self.err(e, f"field {fname!r} is given twice")
                given[fname] = self.expr(fe, fields[fname])
            missing = [f for f in fields if f not in given]
            if missing:
                self.err(e, f"{e.name} needs a value for {', '.join(missing)}")
            e.fields = [(f, given[f]) for f in fields]  # declaration order
            e.ty = ("struct", e.name)
            return e
        self.err(e, f"unknown expression {type(e).__name__}")

    def call(self, e: Call, want):
        if self.find_var(e.fn) is not None:  # a variable holding a function
            return self.invoke(Invoke(Name(e.fn, line=e.line), e.args, line=e.line))
        if e.fn in ("Some", "Ok", "Err") and e.fn not in self.funcs:
            return self.enum_lit(e, "Option" if e.fn == "Some" else "Result", e.fn, e.args, want)
        if e.fn in self.gfuncs:
            return self.generic_func(e, want)
        if e.fn in self.funcs:
            f = self.funcs[e.fn]
            if len(e.args) != len(f.params):
                self.err(e, f"{e.fn} takes {len(f.params)} arguments, got {len(e.args)}")
            e.args = [self.expr(a, t) for a, t in zip(e.args, f.param_types)]
            e.ty = f.ret_type
            e.user = True
            e.extern = f.extern
            return e
        if e.fn not in BUILTINS:
            self.err(e, f"unknown function {e.fn!r}")
        e.user = False
        n = len(e.args)
        if e.fn in ("spawn", "task"):
            return self.spawn(e, n)
        if e.fn in ("channel", "mutex", "atomic"):
            return self.new_handle(e, n, want)
        e.args = [self.expr(a) for a in e.args]
        ts = [a.ty for a in e.args]
        fn = e.fn

        def need(k):
            if n != k:
                self.err(e, f"{fn} takes {k} argument{'s' if k != 1 else ''}, got {n}")

        if fn == "print":
            if any(t == "void" for t in ts):
                self.err(e, "cannot print a value of nothing")
            e.ty = "void"
        elif fn == "len":
            need(1)
            if not (ts[0] in ("str", "bytes") or is_list(ts[0]) or is_map(ts[0]) or tensors.is_tensor(ts[0])):
                self.err(e, f"len needs a str, bytes, a list, a map or a tensor, not {show(ts[0])}")
            e.ty = "int"
        elif fn == "str":
            need(1)
            e.ty = "str"
        elif fn == "bytes":
            need(1)
            if ts[0] not in ("str", "bytes", ("list", "int")):
                self.err(e, f"bytes() takes a str, bytes or [int], not {show(ts[0])}")
            e.ty = "bytes"
        elif fn == "int":
            need(1)
            if ts[0] not in ("int", "float", "bool", "str"):
                self.err(e, f"cannot convert {show(ts[0])} to int")
            e.ty = "int"
        elif fn == "float":
            need(1)
            if ts[0] not in ("int", "float", "str"):
                self.err(e, f"cannot convert {show(ts[0])} to float")
            e.ty = "float"
        elif fn in MATH1:
            need(1)
            e.args = [self.coerce(e.args[0], "float")]
            e.ty = "float"
        elif fn == "pow":
            need(2)
            e.args = [self.coerce(a, "float") for a in e.args]
            e.ty = "float"
        elif fn == "abs":
            need(1)
            if ts[0] not in NUMERIC:
                self.err(e, f"abs needs a number, not {show(ts[0])}")
            e.ty = ts[0]
        elif fn in ("min", "max"):
            need(2)
            if not (ts[0] in NUMERIC and ts[1] in NUMERIC):
                self.err(e, f"{fn} needs two numbers")
            t = "int" if ts == ["int", "int"] else "float"
            e.args = [self.coerce(a, t) for a in e.args]
            e.ty = t
        elif fn == "input":
            need(0)
            e.ty = "str"
        elif fn == "ord":
            need(1)
            e.args = [self.coerce(e.args[0], "str")]
            e.ty = "int"
        elif fn == "chr":
            need(1)
            e.args = [self.coerce(e.args[0], "int")]
            e.ty = "str"
        elif fn == "panic":
            need(1)
            e.args = [self.coerce(e.args[0], "str")]
            e.ty = "void"
        elif fn == "exit":
            need(1)
            e.args = [self.coerce(e.args[0], "int")]
            e.ty = "void"
        else:
            self.err(e, f"unknown function {fn!r}")
        return e

    def spawn(self, e: Call, n: int):
        """spawn(f) starts a thread running f, which takes no arguments, and gives its Thread<T> (T: what f returns);
        task(f) starts a task on this thread and gives its Task<T>."""
        self.uses_threads = True
        name = e.fn
        if name == "task":
            self.uses_tasks = True
        if n != 1:
            self.err(e, f"{name} takes 1 argument, got {n}")
        a = self._expr(e.args[0], ("fn", (), None))
        self.note(a.ty)
        if not is_fn(a.ty) or a.ty[1]:
            self.err(
                e,
                f"{name} needs a function that takes no arguments, like {name}(fn() => work()), not {an(a.ty)}",
            )
        if name == "spawn" and self.has_task(a.ty[2]):
            self.err(e, "a thread cannot return a Task: a task stays on the thread that started it")
        e.args = [a]
        e.ty = ("thread" if name == "spawn" else "task", a.ty[2])
        return e

    def has_task(self, t, seen=None) -> bool:
        """Whether a value of type t can hold a Task (which must not reach another thread)."""
        if not isinstance(t, tuple):
            return False
        if t[0] == "task":
            return True
        if is_struct(t) or is_enum(t):
            seen = seen if seen is not None else set()
            if t[1] in seen:
                return False
            seen.add(t[1])
            return any(self.has_task(f, seen) for f in self._children(t[1]))
        if t[0] in ("list", "map", "chan", "mutex", "thread"):
            return any(self.has_task(x, seen) for x in t[1:])
        return False

    def new_handle(self, e: Call, n: int, want):
        """channel(), channel(capacity), mutex(value) and atomic(n): a new value that threads share."""
        self.uses_threads = True
        fn = e.fn
        if fn == "channel":
            if n > 1:
                self.err(e, f"channel takes 0 or 1 arguments (a capacity), got {n}")
            if not (isinstance(want, tuple) and want[0] == "chan"):
                self.err(e, "channel() needs to know what it carries: let c: Channel<int> = channel()")
            e.args = [self.expr(a, "int") for a in e.args]
            e.ty = want
        elif fn == "mutex":
            if n != 1:
                self.err(e, f"mutex takes 1 argument (the value it guards), got {n}")
            inner = want[1] if isinstance(want, tuple) and want[0] == "mutex" else None
            e.args = [self.expr(e.args[0], inner)]
            if e.args[0].ty == "void":
                self.err(e, "a Mutex needs a value to guard")
            e.ty = self.note(("mutex", e.args[0].ty))
        else:
            if n != 1:
                self.err(e, f"atomic takes 1 argument (its starting int), got {n}")
            e.args = [self.expr(e.args[0], "int")]
            e.ty = ("atomic",)
        return e

    def lockable(self, t, seen=None) -> bool:
        """Whether a closure given to Mutex.with or .update may capture a value of type t: nothing that could keep a
        part of the guarded value after the lock is released (a list, map, bytes or function, at any depth)."""
        if t in ("int", "float", "bool", "str") or is_handle(t):
            return True
        if is_struct(t) or is_enum(t):
            seen = seen if seen is not None else set()
            if t[1] in seen:
                return True
            seen.add(t[1])
            return all(self.lockable(c, seen) for c in self._children(t[1]))
        return False

    def lock_fn(self, e, t, want_ret):
        """The function given to Mutex.with or .update: written there (a closure or a named function), taking T."""
        a = self._expr(e.args[0], ("fn", (t,), want_ret))
        self.note(a.ty)
        how = f"m.{e.name}(fn(v) => ...)"
        if not is_fn(a.ty) or len(a.ty[1]) != 1 or a.ty[1][0] != t:
            self.err(e, f".{e.name}() needs a function that takes {an(t)}, like {how}, not {an(a.ty)}")
        if not isinstance(a, (Lambda, FuncRef)):
            self.err(e, f".{e.name}() needs the function written here, like {how}, or a named function")
        for name, ct in getattr(a, "captures", []):
            if not self.lockable(ct):
                self.err(
                    e,
                    f"the function given to .{e.name}() cannot use {name} ({an(ct)}) from outside: it could keep a "
                    "part of the guarded value after the lock is released",
                )
        e.args = [a]
        return a.ty[2]

    def enum_lit(self, e, enum, variant, args, want=None):
        if enum in self.genums:
            g = self.genums[enum]
            if want is not None and self.base_of(want) == enum:
                enum = want[1]
            else:
                tmpls = next((ts for vn, ts, _ in g.variants if vn == variant), None)
                if tmpls is None:
                    self.err(e, f"{enum} has no variant {variant!r}")
                if len(args) != len(tmpls):
                    self.err(e, f"{enum}.{variant} holds {len(tmpls)} values, {len(args)} given")
                bind, _ = self.infer(
                    e,
                    f"{variant}(...)" if args else variant,
                    g.tparams,
                    tmpls,
                    args,
                    example=f"{enum}<{', '.join('int' for _ in g.tparams)}>",
                )
                enum = self.instantiate(enum, [bind[p] for p in g.tparams], e)[1]
        vs = self.enums[enum]
        if variant not in vs:
            self.err(e, f"{enum} has no variant {variant!r}")
        if len(args) != len(vs[variant]):
            self.err(e, f"{enum}.{variant} holds {len(vs[variant])} values, {len(args)} given")
        lit = EnumLit(enum, variant, [self.expr(a, t) for a, t in zip(args, vs[variant])], line=e.line)
        lit.ty = ("enum", enum)
        return lit

    # closures --------------------------------------------------------------------------------------------------------
    def lambda_(self, e: Lambda, want):
        wp = want[1] if is_fn(want) and len(want[1]) == len(e.params) else None
        wr = want[2] if is_fn(want) and wp is not None else None
        ptypes = []
        for k, (pn, pt) in enumerate(e.params):
            if pt is not None:
                ptypes.append(self.resolve(pt))
            elif wp is not None:
                ptypes.append(wp[k])
            else:
                self.err(e, f"the type of {pn!r} is not known here; write it: fn({pn}: int) => ...")
        ret = self.resolve(e.ret) if e.ret is not None else wr
        lf = Func("<closure>", [(pn, None) for pn, _ in e.params], None, e.body, line=e.line)
        lf.param_types, lf.module, lf.tenv = ptypes, getattr(self.fn, "module", ""), self.tenv
        lf.depth = getattr(self.fn, "depth", 0)  # instances made in a closure nest under the function it is written in
        saved = (self.fn, self.loops)
        self.fn, self.loops = lf, 0
        e.captures = {}
        self.scopes.append({})
        self.lambdas.append((len(self.scopes) - 1, e))
        for (pn, _), pt in zip(e.params, ptypes):
            self.declare(e, pn, pt, False)
        if e.short:
            x = e.body[0].expr
            x = self.expr(x, ret) if ret not in (None, "void") else self.expr(x)
            if ret is None:
                ret = x.ty
            if ret == "void":
                if x.ty != "void" and not isinstance(x, (Call, Method, Invoke)):
                    self.err(e, "this closure returns nothing, so its value is thrown away")
                e.body = [ExprStmt(x, line=x.line)]
            else:
                e.body = [Return(x, line=x.line)]
            lf.ret_type = ret
        else:
            lf.ret_type = ret if ret is not None else "void"
            self.block(e.body, new_scope=False)
            if lf.ret_type != "void" and not self.returns(e.body):
                self.err(e, f"this closure can reach its end without returning {an(lf.ret_type)}")
        lf.body = e.body
        self.lambdas.pop()
        self.scopes.pop()
        self.fn, self.loops = saved
        e.func = lf
        e.captures = list(e.captures.items())
        e.ty = ("fn", tuple(ptypes), lf.ret_type)
        return e

    def func_ref(self, e: Name, want):
        if e.id in self.gfuncs:
            tmpl = self.gfuncs[e.id]
            if not (is_fn(want) and len(want[1]) == len(tmpl.params)):
                self.err(e, f"{e.id} is generic: use it where its type is known, e.g. let f: fn(int) -> int = {e.id}")
            bind = {}
            for (_, pt), at in zip(tmpl.params, want[1]):
                self.unify(pt, at, tmpl.tparams, bind)
            if tmpl.ret is not None:
                self.unify(tmpl.ret, want[2], tmpl.tparams, bind)
            missing = [p for p in tmpl.tparams if p not in bind]
            if missing:
                self.err(e, f"cannot tell what {', '.join(missing)} is for {e.id} here")
            targs = [bind[p] for p in tmpl.tparams]
            for p, a in zip(tmpl.tparams, targs):
                for b in tmpl.bounds.get(p, []):
                    self.require(e, a, b, f"{e.id} needs for {p}")
            if any(self.has_param(a) for a in targs):
                e = FuncRef(e.id, line=e.line)
                e.ty = want
                return e
            name = f"{e.id}<{', '.join(show(a) for a in targs)}>"
            if name not in self.funcs:
                f = copy.deepcopy(tmpl)
                f.name, f.tenv, f.tparams, f.used_at = name, dict(zip(tmpl.tparams, targs)), [], e.line
                self.nest(f, e.line)
                self.sig(f)
                self.funcs[name] = f
                self.pending.append(f)
            e = FuncRef(name, line=e.line)
        else:
            if self.funcs[e.id].extern:
                self.err(e, f"{e.id} is an extern (C) function; wrap it to pass it: fn(x) => {e.id}(x)")
            e = FuncRef(e.id, line=e.line)
        f = self.funcs[e.name]
        e.ty = ("fn", tuple(f.param_types), f.ret_type)
        return e

    def invoke(self, e: Invoke, checked_f=False):
        if not checked_f:
            e.f = self.expr(e.f)
        t = e.f.ty
        if not is_fn(t):
            self.err(e, f"{an(t)} cannot be called")
        if len(e.args) != len(t[1]):
            self.err(e, f"this function takes {len(t[1])} argument{'s' if len(t[1]) != 1 else ''}, got {len(e.args)}")
        e.args = [self.expr(a, pt) for a, pt in zip(e.args, t[1])]
        e.ty = t[2]
        return e

    def option_method(self, e, base, t, n):
        names = OPTION_METHODS if base == "Option" else RESULT_METHODS
        if e.name not in names:
            self.err(e, f"{show(t)} has no method {e.name!r} ({', '.join(sorted(names))})")
        targs = self.inst[t[1]][1]
        arity = {"expect": 1, "unwrap_or": 1}.get(e.name, 0)
        if n != arity:
            self.err(e, f".{e.name}() takes {arity} argument{'s' if arity != 1 else ''}, got {n}")
        if e.name == "expect":
            e.args = [self.expr(e.args[0], "str")]
        elif e.name == "unwrap_or":
            e.args = [self.expr(e.args[0], targs[0])]
        e.ty = "bool" if e.name.startswith("is_") else targs[1] if e.name == "unwrap_err" else targs[0]
        e.builtin = base
        return e

    def try_(self, e: Try):
        e.a = self.expr(e.a)
        t, base = e.a.ty, self.base_of(e.a.ty)
        if base not in ("Option", "Result"):
            self.err(e, f"? works on an Option or a Result, not {an(t)}")
        rt = self.fn.ret_type
        if self.base_of(rt) != base:
            self.err(
                e,
                f"? passes the {'None' if base == 'Option' else 'Err'} on to the caller, so "
                f"{self.label(self.fn)} must return {'an Option' if base == 'Option' else 'a Result'}, "
                f"not {an(rt)}",
            )
        if base == "Result" and self.inst[rt[1]][1][1] != self.inst[t[1]][1][1]:
            self.err(
                e,
                f"? cannot pass on the error type {show(self.inst[t[1]][1][1])}: "
                f"{self.label(self.fn)} returns {show(rt)}",
            )
        e.ty = self.inst[t[1]][1][0]
        e.ret = rt
        return e

    def handle_method(self, e, t, n):
        self.uses_threads = True
        arity = {
            "thread": {"join": 0, "is_done": 0},
            "chan": {"send": 1, "recv": 0, "try_recv": 0, "close": 0, "len": 0, "is_closed": 0},
            "mutex": {"with": 1, "update": 1, "get": 0, "set": 1},
            "atomic": {"get": 0, "set": 1, "add": 1, "swap": 1, "compare_and_set": 2},
            "task": {"is_done": 0},
        }[t[0]]
        if t[0] in ("task", "thread") and e.name == "await":
            self.err(e, "await is written without parentheses: t.await")
        if e.name not in arity:
            self.err(e, f"{show(t)} has no method {e.name!r} ({', '.join(arity)})")
        if n != arity[e.name]:
            k = arity[e.name]
            self.err(e, f".{e.name}() takes {k} argument{'s' if k != 1 else ''}, got {n}")
        name = e.name
        if t[0] in ("thread", "task"):
            e.ty = t[1] if name == "join" else "bool"
        elif t[0] == "chan":
            if name == "send":
                e.args = [self.expr(e.args[0], t[1])]
                e.ty = "void"
            elif name in ("recv", "try_recv"):
                e.ty = self.instantiate("Option", [t[1]], e)
            else:
                e.ty = {"close": "void", "len": "int", "is_closed": "bool"}[name]
        elif t[0] == "mutex":
            if name == "with":
                e.ty = self.lock_fn(e, t[1], None)
            elif name == "update":
                self.lock_fn(e, t[1], t[1])
                e.ty = "void"
            elif name == "get":
                e.ty = t[1]
            else:
                e.args = [self.expr(e.args[0], t[1])]
                e.ty = "void"
        else:
            e.args = [self.expr(a, "int") for a in e.args]
            e.ty = {"get": "int", "set": "void", "add": "int", "swap": "int", "compare_and_set": "bool"}[name]
        return e

    def user_method(self, e, f, owner_is_type: bool):
        if not f.pub and getattr(f, "module", "") != getattr(self.fn, "module", ""):
            self.err(e, f"{f.owner}.{f.name} is private to its module; mark it pub to use it here")
        if owner_is_type and f.self_mode:
            self.err(e, f"{f.owner}.{f.name} needs a value: call it as value.{f.name}(...)")
        if not owner_is_type and not f.self_mode:
            self.err(e, f"{f.owner}.{f.name} belongs to the type: call it as {f.owner}.{f.name}(...)")
        if len(e.args) != len(f.params):
            self.err(e, f"{f.owner}.{f.name} takes {len(f.params)} arguments, got {len(e.args)}")
        if f.self_mode == "var":
            if not isinstance(e.obj, (Name, Field, Index)):
                self.err(e, f"{f.owner}.{f.name} changes its value, so it needs a variable, not a temporary")
            self.place_root_mutable(e.obj)
        e.args = [self.expr(a, t) for a, t in zip(e.args, f.param_types)]
        e.func, e.ty = f, f.ret_type
        return e

    def bytes_call(self, e, sig, prefix):
        params, ret = sig
        if len(e.args) != len(params):
            k = len(params)
            self.err(e, f"{prefix}{e.name}() takes {k} argument{'s' if k != 1 else ''}, got {len(e.args)}")
        e.args = [self.expr(a, pt) for a, pt in zip(e.args, params)]
        e.ty = self.instantiate("Option", [ret[1:]], e) if isinstance(ret, str) and ret[0] == "?" else ret
        if is_list(e.ty):
            self.note(e.ty)
        return e

    def method(self, e: Method, want=None):
        self.where = e.line
        if isinstance(e.obj, Name) and self.find_var(e.obj.id) is None:
            tn = e.obj.id
            if tn == "Tensor" and self.builtin_tensor():  # Tensor.zeros([2, 3]), Tensor.from([...])
                return tensors.check_static(self, e, want)
            if tn == "bytes" and e.name in BYTES_STATIC:  # bytes.zeros(n), bytes.from_hex(s)
                e.static, e.func, e.bytes_static = True, None, True
                return self.bytes_call(e, BYTES_STATIC[e.name], "bytes.")
            if tn in self.tenv or tn in PRIMITIVES:  # T.empty(), Self.empty(), int.zero(): a trait's static method
                return self.static_trait_call(e, self.tenv.get(tn, tn))
            if tn in self.genums and e.name in [v[0] for v in self.genums[tn].variants]:
                return self.enum_lit(e, tn, e.name, e.args, want)
            if tn in self.gmethods and e.name in self.gmethods[tn]:  # Stack.new(): type arguments inferred
                tmpl = self.gmethods[tn][e.name]
                if tmpl.self_mode:
                    self.err(e, f"{tn}.{e.name} needs a value: call it as value.{e.name}(...)")
                if len(e.args) != len(tmpl.params):
                    self.err(e, f"{tn}.{e.name} takes {len(tmpl.params)} arguments, got {len(e.args)}")
                bind, _ = self.infer(
                    e,
                    f"this call to {tn}.{e.name}",
                    tmpl.owner_params,
                    [t for _, t in tmpl.params],
                    e.args,
                    tmpl.ret,
                    want,
                )
                inst = self.instantiate(tn, [bind[p] for p in tmpl.owner_params], e)[1]
                e.static = True
                return self.user_method(e, self.generic_method(inst, e.name), True)
            if tn in self.gstructs or tn in self.genums:
                self.err(e, f"{tn} has no variant or method {e.name!r}")
            if tn in self.enums and e.name in self.enums[tn]:
                return self.enum_lit(e, tn, e.name, e.args)
            if (tn, e.name) in self.methods:
                e.static = True
                return self.user_method(e, self.methods[(tn, e.name)], True)
            if tn in self.structs or tn in self.enums:
                self.err(e, f"{tn} has no variant or method {e.name!r}")
        e.static = False
        e.obj = self.expr(e.obj)
        t, n = e.obj.ty, len(e.args)
        if tensors.is_tensor(t):
            return tensors.check_method(self, e, t)
        if is_struct(t) or is_enum(t):
            f = self.generic_method(t[1], e.name)
            if f is not None:
                return self.user_method(e, f, False)
        if is_param(t):
            return self.param_method(e, t)
        if t in PRIMITIVES and (t, e.name) in self.methods:
            return self.user_method(e, self.methods[(t, e.name)], False)
        if t in PRIMITIVES and e.name in ("eq", "cmp") and (e.name == "eq" or t in NATIVE["Ord"]):
            if n != 1:
                self.err(e, f".{e.name}() takes 1 argument, got {n}")
            e.args = [self.expr(e.args[0], t)]
            e.func, e.ty = None, "bool" if e.name == "eq" else "int"
            return e
        if is_struct(t) and is_fn(self.structs[t[1]].get(e.name)):  # a field holding a function, called
            fld = Field(e.obj, e.name, line=e.line)
            fld.ty = self.structs[t[1]][e.name]
            return self.invoke(Invoke(fld, e.args, line=e.line), checked_f=True)
        e.func = None
        base = self.base_of(t)
        if base in ("Option", "Result"):
            return self.option_method(e, base, t, n)
        if is_handle(t):
            return self.handle_method(e, t, n)

        def need(k):
            if n != k:
                self.err(e, f".{e.name}() takes {k} argument{'s' if k != 1 else ''}, got {n}")

        if is_list(t):
            if e.name == "push":
                need(1)
                e.args = [self.expr(e.args[0], t[1])]
                e.ty = "void"
            elif e.name == "pop":
                need(0)
                e.ty = t[1]
            elif e.name == "len":
                need(0)
                e.ty = "int"
            elif e.name == "clear":
                need(0)
                e.ty = "void"
            else:
                self.err(e, f"lists have no method {e.name!r} (push, pop, len, clear)")
            return e
        if is_map(t):
            kt, vt = t[1], t[2]
            if e.name in ("has", "remove"):
                need(1)
                e.args = [self.expr(e.args[0], kt)]
                e.ty = "bool"
            elif e.name == "get":
                need(2)
                e.args = [self.expr(e.args[0], kt), self.expr(e.args[1], vt)]
                e.ty = vt
            elif e.name == "keys":
                need(0)
                e.ty = self.note(("list", kt))
            elif e.name == "values":
                need(0)
                e.ty = self.note(("list", vt))
            elif e.name == "len":
                need(0)
                e.ty = "int"
            elif e.name == "clear":
                need(0)
                e.ty = "void"
            else:
                self.err(e, f"maps have no method {e.name!r} (has, get, remove, keys, values, len, clear)")
            return e
        if t == "bytes":
            if e.name not in BYTES_METHODS:
                self.err(e, f"bytes have no method {e.name!r} ({', '.join(BYTES_METHODS)})")
            return self.bytes_call(e, BYTES_METHODS[e.name], ".")
        if t == "str":
            if e.name == "len":
                need(0)
                e.ty = "int"
            elif e.name in ("contains", "starts_with", "ends_with"):
                need(1)
                e.args = [self.expr(e.args[0], "str")]
                e.ty = "bool"
            elif e.name == "split":
                need(1)
                e.args = [self.expr(e.args[0], "str")]
                e.ty = self.note(("list", "str"))
            elif e.name in ("trim", "upper", "lower"):
                need(0)
                e.ty = "str"
            elif e.name == "replace":
                need(2)
                e.args = [self.expr(a, "str") for a in e.args]
                e.ty = "str"
            elif e.name == "find":
                need(1)
                e.args = [self.expr(e.args[0], "str")]
                e.ty = self.instantiate("Option", ["int"], e)
            elif e.name == "slice":
                need(2)
                e.args = [self.expr(a, "int") for a in e.args]
                e.ty = "str"
            elif e.name == "chars":
                need(0)
                e.ty = self.note(("list", "str"))
            elif e.name == "bytes":
                need(0)
                e.ty = self.note(("list", "int"))
            else:
                self.err(
                    e,
                    f"strings have no method {e.name!r} (len, contains, starts_with, ends_with, find, "
                    "slice, split, chars, bytes, trim, upper, lower, replace)",
                )
            return e
        self.err(e, f"{show(t)} has no method {e.name!r}")


BUILTINS = {
    "print",
    "channel",
    "mutex",
    "atomic",
    "len",
    "str",
    "bytes",
    "int",
    "float",
    "pow",
    "abs",
    "min",
    "max",
    "input",
    "exit",
    "panic",
    "ord",
    "chr",
    "spawn",
    "task",
} | MATH1


def check(prog: Program) -> Checker:
    return Checker(prog).run()
