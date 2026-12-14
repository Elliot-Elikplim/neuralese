"""Syntax tree of the core language. The type checker sets `.ty` on every expression node."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(eq=False)
class Node:
    line: int = field(default=0, kw_only=True)


# types as written
@dataclass(eq=False)
class TName(Node):
    name: str
    args: list = field(default_factory=list)  # Pair<int, str>


@dataclass(eq=False)
class TList(Node):
    elem: object


@dataclass(eq=False)
class TFn(Node):
    params: list  # fn(int, str) -> bool
    ret: object  # None: returns nothing


@dataclass(eq=False)
class TMap(Node):
    key: object
    value: object


# expressions (the checker sets .ty on each)
@dataclass(eq=False)
class Lit(Node):
    value: object
    kind: str  # int, float, str, bytes, bool


@dataclass(eq=False)
class Name(Node):
    id: str


@dataclass(eq=False)
class Unary(Node):
    op: str
    a: object


@dataclass(eq=False)
class Binary(Node):
    op: str
    a: object
    b: object


@dataclass(eq=False)
class Call(Node):
    fn: str
    args: list


@dataclass(eq=False)
class Method(Node):
    obj: object
    name: str
    args: list


@dataclass(eq=False)
class Field(Node):
    obj: object
    name: str


@dataclass(eq=False)
class Index(Node):
    obj: object
    idx: object


@dataclass(eq=False)
class Lambda(Node):
    params: list  # (name, type or None: taken from the expected type)
    ret: object  # type, or None
    body: list  # statements; for fn(x) => e, [ExprStmt(e)] with short = True
    short: bool = False


@dataclass(eq=False)
class Invoke(Node):
    f: object  # any expression of a function type, called
    args: list


@dataclass(eq=False)
class Try(Node):
    a: object  # value? : unwrap a Some/Ok, or return the None/Err to the caller


@dataclass(eq=False)
class ListLit(Node):
    items: list


@dataclass(eq=False)
class MapLit(Node):
    pairs: list  # (key expr, value expr)


@dataclass(eq=False)
class StructLit(Node):
    name: str
    fields: list  # (name, expr)


# statements
@dataclass(eq=False)
class Let(Node):
    name: str
    mutable: bool
    type: object
    value: object


@dataclass(eq=False)
class Assign(Node):
    target: object
    op: str  # =, +=, -=, *=, /=, %=
    value: object


@dataclass(eq=False)
class If(Node):
    cond: object
    then: list
    other: list  # [] or [If] for else-if or a block


@dataclass(eq=False)
class While(Node):
    cond: object
    body: list


@dataclass(eq=False)
class ForRange(Node):
    var: str
    lo: object
    hi: object
    body: list


@dataclass(eq=False)
class ForEach(Node):
    var: str
    seq: object
    body: list


@dataclass(eq=False)
class Return(Node):
    value: object


@dataclass(eq=False)
class Break(Node):
    pass


@dataclass(eq=False)
class Continue(Node):
    pass


@dataclass(eq=False)
class ExprStmt(Node):
    expr: object


@dataclass(eq=False)
class PVariant(Node):
    name: str
    binds: list  # names (or "_")


@dataclass(eq=False)
class PLit(Node):
    lit: object


@dataclass(eq=False)
class PWild(Node):
    pass


@dataclass(eq=False)
class Match(Node):
    subject: object
    arms: list  # (pattern, body)


@dataclass(eq=False)
class Attr(Node):
    """@name or @name(arg, key = arg) before a struct, an enum, a field or a variant. Each arg is (key or None,
    kind, value): kind "name" (value the dotted name as written), "str", "int", "float" or "bool"."""

    name: str
    args: list = field(default_factory=list)


@dataclass(eq=False)
class Enum(Node):
    name: str
    variants: list  # (name, [types], line)
    tparams: list = field(default_factory=list)
    pub: bool = False
    bounds: dict = field(default_factory=dict)  # type parameter -> [trait names]
    attrs: list = field(default_factory=list)  # Attr written before the enum
    variant_attrs: dict = field(default_factory=dict)  # variant name -> [Attr]


@dataclass(eq=False)
class Struct(Node):
    name: str
    fields: list  # (name, type)
    tparams: list = field(default_factory=list)
    pub: bool = False
    bounds: dict = field(default_factory=dict)  # type parameter -> [trait names]
    attrs: list = field(default_factory=list)  # Attr written before the struct
    field_attrs: dict = field(default_factory=dict)  # field name -> [Attr]


@dataclass(eq=False)
class Func(Node):
    name: str
    params: list  # (name, type)
    ret: object  # type or None
    body: list
    self_mode: str | None = None  # methods: "let" (reads self) or "var" (changes the caller's value)
    owner: str | None = None  # the struct or enum a method belongs to
    tparams: list = field(default_factory=list)  # fn first<T>(xs: [T]) -> T
    owner_params: list = field(default_factory=list)  # impl Stack<T> { ... }: the owner's type parameters
    pub: bool = False
    extern: bool = False  # extern fn name(...) -> T: a C function, called by its own name
    bounds: dict = field(default_factory=dict)  # fn f<T: Ord>: type parameter -> [trait names]
    owner_bounds: dict = field(default_factory=dict)  # impl Stack<T: Show>: owner parameter -> [trait names]
    trait: str | None = None  # the trait a method implements, or the trait that declares it


@dataclass(eq=False)
class Trait(Node):
    """trait Name { fn method(self, ...) -> T  fn with_default(self) -> T { ... } }"""

    name: str
    methods: list  # Func; body None when the trait gives no default
    pub: bool = False
    supers: list = field(default_factory=list)  # trait Ord: Eq means every Ord type is also Eq


@dataclass(eq=False)
class TraitImpl(Node):
    """impl Trait for Type { ... }: the methods written; defaults are added by the checker."""

    trait: str
    owner: str
    owner_params: list
    owner_bounds: dict
    methods: list


# components (docs/decisions/0006-front-end-programs.md): front-end code, compiled by the JavaScript back end
@dataclass(eq=False)
class Element(Node):
    """<tag attr="v" on:click={f}>children</tag>; a tag with a capital letter is a component."""

    tag: str
    attrs: list  # (name, value expression, line)
    children: list  # markup nodes


@dataclass(eq=False)
class Text(Node):
    value: str


@dataclass(eq=False)
class Embed(Node):
    """{expression} among the children."""

    expr: object


@dataclass(eq=False)
class MIf(Node):
    cond: object
    then: list
    other: list  # [] or [MIf] for else-if or markup


@dataclass(eq=False)
class MFor(Node):
    var: str
    seq: object  # the list, or the low end of a range
    hi: object  # None, or the high end of `for i in lo..hi`
    body: list


@dataclass(eq=False)
class State(Node):
    """state name: T = value"""

    name: str
    type: object
    value: object


@dataclass(eq=False)
class Handler(Node):
    """on mount { }, on unmount { }, on change(name) { }"""

    event: str  # mount, unmount, change
    target: str | None
    body: list


@dataclass(eq=False)
class Component(Node):
    name: str
    params: list  # (name, type, default expression or None, line)
    states: list = field(default_factory=list)
    lets: list = field(default_factory=list)  # Let, worked out again when the state they read changes
    funcs: list = field(default_factory=list)
    handlers: list = field(default_factory=list)
    view: list | None = None  # markup nodes
    pub: bool = False


@dataclass(eq=False)
class Program(Node):
    structs: list
    funcs: list
    enums: list = field(default_factory=list)
    methods: list = field(default_factory=list)
    imports: list = field(default_factory=list)  # (dotted path, alias, line)
    traits: list = field(default_factory=list)
    trait_impls: list = field(default_factory=list)
    components: list = field(default_factory=list)


__all__ = [
    "Node",
    "TName",
    "TList",
    "TFn",
    "TMap",
    "Lit",
    "Name",
    "Unary",
    "Binary",
    "Call",
    "Method",
    "Field",
    "Index",
    "Lambda",
    "Invoke",
    "Try",
    "ListLit",
    "MapLit",
    "StructLit",
    "Let",
    "Assign",
    "If",
    "While",
    "ForRange",
    "ForEach",
    "Return",
    "Break",
    "Continue",
    "ExprStmt",
    "PVariant",
    "PLit",
    "PWild",
    "Match",
    "Attr",
    "Enum",
    "Struct",
    "Func",
    "Trait",
    "TraitImpl",
    "Element",
    "Text",
    "Embed",
    "MIf",
    "MFor",
    "State",
    "Handler",
    "Component",
    "Program",
]
