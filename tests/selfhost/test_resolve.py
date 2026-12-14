"""The self-hosted module loader and name resolver (compiler/resolve.nls) against the Python one: the same merged
program, names and errors.

compare.py checks the whole test corpus; these cases build small projects of several files and cover every error
message resolve.py gives outside project packages.
"""

import os
import subprocess

import pytest

from neuralese.compiler import resolve
from selfhost import compare, dump

GEOMETRY = """pub struct Point { x: int, y: int }
struct Hidden { v: int }
pub enum Shape { Circle(float), Rect(Point, Point) }
pub fn area(p: Point) -> int { return helper(p) * 2 }
fn helper(p: Point) -> int { let q = Point { x: p.x, y: p.y }; return q.x * q.y }
pub fn origin() -> Point { return Point { x: 0, y: 0 } }
pub extern fn nls_os_pid() -> int
impl Point { pub fn sum(self) -> int { return self.x + self.y } }
"""

SHAPES = """pub trait Area { fn area(self) -> int }
trait Secret { fn s(self) -> int }
pub struct Sq { side: int }
impl Area for Sq { fn area(self) -> int { return self.side * self.side } }
pub trait Big: Area { fn big(self) -> bool { return self.area() > 100 } }
"""

CASES = [
    # a module used every way: calls, values, struct literals, variants, types
    {
        "geometry.nls": GEOMETRY,
        "main.nls": """import geometry
import geometry as g
fn take(p: geometry.Point, ps: [geometry.Point], f: fn(geometry.Point) -> int, m: {str: geometry.Point}) -> Option<geometry.Point> {
    return None
}
fn main() {
    let p = geometry.Point { x: 1, y: 2 }
    let f = geometry.area
    let s = geometry.Shape.Circle(1.0)
    let t = g.Shape.Rect(p, g.origin())
    print(geometry.area(p), f(p), p.sum(), g.nls_os_pid())
    let m = {"a": geometry.area(p), "b": g.area(p)}
    match s {
        Circle(r) => print(r)
        Rect(a, b) => print(a.x)
    }
}
""",
    },
    # nested modules, found next to the importing file and next to the main file; a module imported twice
    {
        "util/text.nls": "import helper\nimport common\npub fn shout(s: str) -> str { return helper.up(s) + common.bang() }\n",
        "util/helper.nls": "pub fn up(s: str) -> str { return s.upper() }\n",
        "common.nls": 'pub fn bang() -> str { return "!" }\n',
        "main.nls": 'import util.text as t\nimport common\nfn main() { print(t.shout("hi"), common.bang()) }\n',
    },
    # the standard library, and a module that imports it too
    {
        "words.nls": 'import std.strings\npub fn both(a: str, b: str) -> str { return strings.join([a, b], " ") }\n',
        "main.nls": 'import std.strings\nimport words\nfn main() { print(strings.repeat(words.both("a", "b"), 2)) }\n',
    },
    # traits across modules: bounds, supertraits, impls of a trait from another module for a local type
    {
        "shapes.nls": SHAPES,
        "main.nls": """import shapes
struct Box { w: int }
trait Show: shapes.Area { fn show(self) -> str }
impl shapes.Area for Box { fn area(self) -> int { return self.w } }
impl Show for int { fn show(self) -> str { return str(self) } }
fn total<T: shapes.Area + Show, U: shapes.Big>(xs: [T]) -> int { return 0 }
fn main() { print(shapes.Sq { side: 2 }.area()) }
""",
    },
    # names that hide others: a closure parameter named like a module, a variable named like a function, a type
    # parameter named like a struct
    {
        "geometry.nls": GEOMETRY,
        "main.nls": """import geometry
struct T { v: int }
fn area(x: int) -> int { return x }
fn id<T>(x: T) -> T { return x }
fn main() {
    let f = fn(geometry) => geometry.x
    let g = fn(x: int) -> int { let geometry = x; return geometry }
    print(area(1), id(T { v: 1 }).v)
}
fn shadow() { let area = 3; print(area) }
""",
    },
    # a module whose own names get its prefix, including methods, generics and trait methods
    {
        "lib/stack.nls": """pub struct Stack<T> { items: [T] }
pub enum Res { Good(Stack<int>), Bad }
pub trait Sized { fn size(self) -> int }
impl Stack<T> { pub fn push(var self, x: T) { self.items.push(x) } }
impl Sized for Stack<T> { fn size(self) -> int { return len(self.items) } }
pub fn make() -> Stack<int> { let s = Stack { items: [] }; let r = Res.Bad; let f = make; return s }
""",
        "main.nls": "import lib.stack as st\nfn main() { var s = st.make(); s.push(1); print(s.size()) }\n",
    },
    # the same module reached from two others is loaded once; an extern declared in two modules is kept once
    {
        "a.nls": "import c\npub fn fa() -> int { return c.fc() }\npub extern fn nls_os_pid() -> int\n",
        "b.nls": "import c\npub fn fb() -> int { return c.fc() }\npub extern fn nls_os_pid() -> int\n",
        "c.nls": "pub fn fc() -> int { return 1 }\n",
        "main.nls": "import a\nimport b\nfn main() { print(a.fa() + b.fb()) }\n",
    },
    # errors while loading
    {"main.nls": "import nothing.here\nfn main() {}\n"},
    {"util/text.nls": "\nimport missing\n", "main.nls": "import util.text\nfn main() {}\n"},
    {"bad.nls": "pub fn f() {\n  let = 1\n}\n", "main.nls": "import bad\nfn main() {}\n"},
    {"bad.nls": 'pub fn f() { print("\\q") }\n', "main.nls": "import bad\nfn main() {}\n"},
    {"a.nls": "", "b.nls": "", "main.nls": "import a\nimport b as a\nfn main() {}\n"},
    {"main.nls": "fn main() {\n  let x = 1 $ 2\n}\n"},
    # errors while resolving
    {"main.nls": "impl int { fn f(self) {} }\nfn main() {}\n"},
    {"geometry.nls": GEOMETRY, "main.nls": "import geometry\nimpl geometry.Point { fn f(self) {} }\nfn main() {}\n"},
    {"shapes.nls": SHAPES, "main.nls": "import shapes\nimpl Eq for shapes.Sq { }\nfn main() {}\n"},
    {"shapes.nls": SHAPES, "main.nls": "import shapes\nimpl shapes.Area for int { }\nfn main() {}\n"},
    {"geometry.nls": GEOMETRY, "main.nls": "import geometry\nfn main() {\n  let geometry = 1\n}\n"},
    {"geometry.nls": GEOMETRY, "main.nls": "import geometry\nfn main() {\n  for geometry in 0..3 { }\n}\n"},
    {"main.nls": "fn main() {\n  let x: nothere.T = 1\n}\n"},
    {"main.nls": "fn f<T: nothere.Show>(x: T) {}\nfn main() {}\n"},
    {"shapes.nls": SHAPES, "main.nls": "import shapes\nfn f<T: shapes.Nope>(x: T) {}\nfn main() {}\n"},
    {"shapes.nls": SHAPES, "main.nls": "import shapes\ntrait T: shapes.Secret { }\nfn main() {}\n"},
    {"geometry.nls": GEOMETRY, "main.nls": "import geometry\nfn main() {\n  print(geometry.Point(1))\n}\n"},
    {"geometry.nls": GEOMETRY, "main.nls": "import geometry\nfn main() {\n  print(geometry.nope(1))\n}\n"},
    {"geometry.nls": GEOMETRY, "main.nls": "import geometry\nfn main() {\n  let p: geometry.area = 1\n}\n"},
    {"geometry.nls": GEOMETRY, "main.nls": "import geometry\nfn main() {\n  let v = geometry.nothing\n}\n"},
    {"geometry.nls": GEOMETRY, "main.nls": "import geometry\nfn main() {\n  print(geometry.helper(1))\n}\n"},
    {"geometry.nls": GEOMETRY, "main.nls": "import geometry\nfn f(h: geometry.Hidden) {}\nfn main() {}\n"},
    {
        "geometry.nls": GEOMETRY,
        "main.nls": "import geometry\nfn main() {\n  let m = {geometry.helper(1): geometry.nope(2)}\n}\n",
    },
    # an error inside an imported module names the module's file
    {
        "geometry.nls": GEOMETRY,
        "mid.nls": "import geometry\npub fn f() {\n  geometry.helper(1)\n}\n",
        "main.nls": "import mid\nfn main() {}\n",
    },
    # components: an imported component, module values and types in props, state, lets, functions, handlers and view
    {
        "geometry.nls": GEOMETRY,
        "ui.nls": GEOMETRY
        + "pub component Card(title: str, p: Point = origin()) { view { <b>{title} {area(p)}</b> } }\n"
        + "component Secret() { view { } }\n",
        "main.nls": """import ui
import geometry as g
component Local(n: int) { view { <i>{n}</i> } }
pub component App(start: g.Point = g.origin(), k: int = 2) {
    state p: g.Point = start
    state n = g.area(start)
    let big = n > g.area(p)
    fn bump(d: int) { let q = g.Point { x: d, y: d }; n = n + g.area(q) }
    on mount { let z = g.origin(); p = z }
    on change(n) { print(n) }
    view {
        <ui.Card title="x" p={p} />
        <Local n={n} />
        <Other />
        if big { <p>{g.area(p)}</p> } else { <p>small</p> }
        for i in 0..n { <span>{i + k}</span> }
        for pt in [p] { <span>{pt.x}</span> }
    }
}
fn main() {}
""",
    },
    {
        "ui.nls": "component Secret() { view { } }\n",
        "main.nls": "import ui\ncomponent A() { view { <ui.Secret /> } }\n",
    },
    {"ui.nls": "pub fn f() {}\n", "main.nls": "import ui\ncomponent A() { view { <ui.Card /> } }\n"},
    {"main.nls": "component A() { view { <ui.Card /> } }\n"},
    {"ui.nls": "pub fn f() {}\n", "main.nls": "import ui\ncomponent A(ui: int) { view { } }\n"},
]


@pytest.fixture(scope="module")
def nlsc():
    return compare.build_nlsc()


def write(root, files: dict):
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return str(root / "main.nls")


def run(nlsc, main: str, at: str, cwd) -> str:
    env = {**os.environ, "NEURALESE_STD": resolve.STD}
    r = subprocess.run([nlsc, "resolved", main, at], capture_output=True, text=True, encoding="utf-8", env=env, cwd=cwd)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_without_a_path(nlsc, tmp_path, monkeypatch):
    """With no path, imports are looked for in the working directory and the main file is shown as <main>."""
    main = write(tmp_path, {"geometry.nls": GEOMETRY, "main.nls": "import geometry\nfn main() { print(geometry.x) }\n"})
    monkeypatch.chdir(tmp_path)
    with open(main, encoding="utf-8") as f:
        src = f.read()
    want = dump.resolved(src, None)
    assert "<main> line 2" not in want and "line 2: module geometry has no type 'x'" in want
    assert run(nlsc, main, "-", tmp_path) == want + "\n"


def test_relative_path(nlsc, tmp_path, monkeypatch):
    """A relative path is taken from the working directory."""
    write(tmp_path, {"src/geometry.nls": GEOMETRY, "src/main.nls": "import geometry\nfn main() {}\n"})
    monkeypatch.chdir(tmp_path)
    src = (tmp_path / "src" / "main.nls").read_text(encoding="utf-8")
    want = dump.resolved(src, "src/main.nls")
    assert not want.startswith("error")
    assert run(nlsc, "src/main.nls", "src/main.nls", tmp_path) == want + "\n"


def test_errors_are_covered(tmp_path):
    """Every error resolve.py gives outside project packages appears in at least one case above."""
    outs = []
    for i, files in enumerate(CASES):
        d = tmp_path / str(i)
        main = write(d, files)
        with open(main, encoding="utf-8") as f:
            outs.append(dump.resolved(f.read(), main))
    errors = [o for o in outs if o.startswith("error\t")]
    for msg in [
        "cannot find module",
        "two imports are named",
        "methods cannot be added to int directly",
        "methods can only be added in the module that declares the type",
        "a trait can only be implemented in the module that declares the trait or the type",
        "only traits declared in this module can be added to int",
        "is the name of an imported module",
        "unknown module 'nothere'",
        "has no trait 'Nope'",
        "shapes.Secret is private to shapes",
        "has no function 'Point' (Point is a type)",
        "has no function 'nope'",
        "has no type 'area' (area is a function)",
        "has no type 'nothing'",
        "geometry.helper is private to geometry",
        "geometry.Hidden is private to geometry",
        "mid.nls line 3",
        "util/text.nls line 2",
        "bad.nls line 2",
        "ui.Secret is private to ui",
        "module ui has no component 'Card'",
        "unknown module 'ui' in <ui.Card> (add import ui)",
        "'ui' is the name of an imported module; give it another name",
    ]:
        assert any(msg in o for o in errors), msg
    assert sum(not o.startswith("error\t") for o in outs) >= 7
