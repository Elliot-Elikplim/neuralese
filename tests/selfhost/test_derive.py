"""@derive in the self-hosted compiler (compiler/derive.nls) against the Python one (derive.py, derive_json.py): the
same generated functions, methods and impls after name resolution, the same lines on them, and the same errors.

compare.py checks every program the test suite compiles; these cases cover each derive over each kind of field and
every error the derives give.
"""

import pytest

from selfhost import dump
from selfhost.test_resolve import nlsc, run, write  # noqa: F401  (nlsc is a fixture)

STRUCT_EQ_ORD = """@derive(Eq, Ord)
struct Version {
    major: int
    tags: [str]
    extra: {str: int}
    note: Option<str>
    nested: [Option<[int]>]
}

fn main() {}
"""

ENUM_EQ_ORD = """@derive(Eq, Ord)
enum Shape {
    Empty
    Circle(float)
    Rect(int, [int])
    Named(Option<str>, str)
}

@derive(Eq)
enum One { Only(int) }

fn main() {}
"""

GENERIC = """trait Show { fn show(self) -> str }

@derive(Eq, Ord)
struct Pair<A: Show, B> { a: A, b: [B], c: Option<A> }

@derive(Eq, Ord)
enum Tree<T> { Leaf, Node(T, [T]) }

fn main() {}
"""

JSON_STRUCT = """import std.json

@derive(json.Encode, json.Decode, Eq)
struct User {
    @json("user_name")
    name: str
    age: int
    @json(rename = "e-mail")
    email: Option<str>
    @json(skip)
    cache: {str: int}
    @json(default)
    tags: [str]
    scores: {str: [float]}
    friend: Option<Friend>
    best: Friend
}

@derive(json.Encode, json.Decode)
struct Friend { id: int, ok: bool }

@derive(json.Encode, json.Decode)
struct Empty { }

fn main() {}
"""

JSON_ENUM = """import std.json

@derive(json.Encode, json.Decode)
enum Event {
    Start
    @json("tick")
    Tick(int)
    Move(int, float, [str])
    Note(Option<str>)
}

@derive(json.Decode, json.Encode)
struct Wrap<T> { items: [T], one: T, maybe: Option<T> }

fn main() {}
"""

JSON_IN_STD_NAME = """import std.json as j

@derive(j.Encode)
struct P { x: int, ys: {str: str} }

fn main() {}
"""


def many(n: int) -> str:
    fields = "\n".join(f"    f{i}: int" for i in range(n))
    return f"import std.json\n\n@derive(json.Decode)\nstruct Big {{\n{fields}\n}}\n\nfn main() {{}}\n"


ERRORS = [
    "@inline\nstruct A { }\nfn main() {}\n",
    "@derive\nstruct A { }\nfn main() {}\n",
    '@derive("Eq")\nstruct A { }\nfn main() {}\n',
    "@derive(key = Eq)\nstruct A { }\nfn main() {}\n",
    "struct A {\n    @json(skip)\n    x: int\n}\nfn main() {}\n",
    "@derive(Eq, Eq)\nstruct A { }\nfn main() {}\n",
    "@derive(Show)\nstruct A { }\nfn main() {}\n",
    "@derive(nothere.Encode)\nstruct A { }\nfn main() {}\n",
    "@derive(Eq)\nstruct A {\n    @json(skip)\n    x: int\n}\nfn main() {}\n",
    "import std.json\n@derive(json.Encode)\nstruct A {\n    @json\n    x: int\n}\nfn main() {}\n",
    'import std.json\n@derive(json.Encode)\nstruct A {\n    @json("")\n    x: int\n}\nfn main() {}\n',
    "import std.json\n@derive(json.Encode)\nstruct A {\n    @json(3)\n    x: int\n}\nfn main() {}\n",
    "import std.json\n@derive(json.Encode)\nenum E {\n    @json(skip)\n    X\n}\nfn main() {}\n",
    "import std.json\n@derive(json.Decode)\nstruct A {\n    @json(skip, default)\n    x: int\n}\nfn main() {}\n",
    "import std.json\n@derive(json.Encode)\nstruct A { f: fn(int) -> int }\nfn main() {}\n",
    "import std.json\n@derive(json.Encode)\nstruct A { m: {int: str} }\nfn main() {}\n",
    "import std.json\n@derive(json.Encode)\nstruct A { b: [bytes] }\nfn main() {}\n",
    "import std.json\n@derive(json.Decode)\nstruct A {\n    @json(skip)\n    b: B\n}\nstruct B { }\nfn main() {}\n",
    'import std.json\n@derive(json.Encode)\nstruct A {\n    x: int\n    @json("x")\n    y: int\n}\nfn main() {}\n',
    'import std.json\n@derive(json.Decode)\nstruct A {\n    x: int\n    @json("x")\n    y: int\n}\nfn main() {}\n',
    'import std.json\n@derive(json.Encode)\nenum E {\n    A\n    @json("A")\n    B\n}\nfn main() {}\n',
    'import std.json\n@derive(json.Decode)\nenum E {\n    A\n    @json("A")\n    B\n}\nfn main() {}\n',
    "import std.json\n@derive(json.Decode)\nenum E { }\nfn main() {}\n",
    "import std.json\n@derive(json.Decode)\nenum E { A(fn()) }\nfn main() {}\n",
]

CASES = [STRUCT_EQ_ORD, ENUM_EQ_ORD, GENERIC, JSON_STRUCT, JSON_ENUM, JSON_IN_STD_NAME, many(70)] + ERRORS


@pytest.mark.parametrize("src", CASES)
def test_derived_code_matches(nlsc, src, tmp_path):  # noqa: F811
    main = write(tmp_path, {"main.nls": src})
    assert run(nlsc, main, main, tmp_path) == dump.resolved(src, main) + "\n"


def test_cases_cover_every_derive_error(tmp_path):
    outs = [dump.resolved(src, str(tmp_path / "main.nls")) for src in ERRORS]
    assert all(o.startswith("error\t") for o in outs), [o[:80] for o in outs if not o.startswith("error\t")]
    for msg in [
        "unknown attribute @",
        "@derive needs the traits",
        "@derive takes trait names",
        "is read by a derive, and",
        "is derived twice for",
        "cannot be derived (derivable traits",
        "unknown module",
        "no derive on",
        "needs a name or a flag",
        "the name cannot be empty",
        "takes a name (",
        "skip already means default",
        "is a function, which JSON cannot hold",
        "is a map from int",
        "is bytes, which has no JSON form",
        "which has no empty value",
        "fields x and y are both",
        "variants A and B are both",
        "has no variants, so there is nothing to read",
    ]:
        assert any(msg in o for o in outs), msg
    # generated code is ordinary code: the cases without errors compile
    for src in CASES[: len(CASES) - len(ERRORS)]:
        assert not dump.resolved(src, str(tmp_path / "main.nls")).startswith("error"), src[:60]
