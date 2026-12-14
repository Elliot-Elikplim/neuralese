"""The self-hosted parser (compiler/parser.nls) against the Python parser: same tree, lines and errors.

compare.py checks the whole test corpus; these cases cover what the corpus rarely has: every parser error message,
the split of >> and >= after type arguments, the folding of a minus into a literal, and odd spellings that parse.
"""

from selfhost import dump

MAIN = "fn main() {\n%s\n}\n"

CASES = [
    # declarations
    "import std.strings\nimport a.b.c as d\nimport x; import y\n",
    "pub struct P<T: Ord + m.Eq, U> { x: int, y: [T]\n z: {str: [U]}, }\n",
    "struct S<T: A, U: B, T: C> { v: T }\n",
    "enum E<T> { A, B(int, [T]), C(fn(int) -> str)\n D(fn()) }\npub enum F { X }\n",
    "trait Show { fn show(self) -> str }\npub trait Ord: Eq + m.Show {\n fn cmp(self, o: Self) -> int\n"
    " fn lt(self, o: Self) -> bool { return self.cmp(o) < 0 }\n}\n",
    "impl Stack<T: Show> { pub fn push(var self, x: T) { self.items.push(x) }\n fn top(self) -> T { return self.items[0] } }\n",
    'impl Show for Box<T: Show> { fn show(self) -> str { return "box" } }\nimpl m.Show for geometry.Point { }\n',
    "extern fn sqrt(x: float) -> float\npub extern fn puts(s: str)\nfn main() {}\n",
    "fn first<T: Ord>(xs: [T]) -> Option<Option<T>> { return None }\n",
    "fn f(m: {str: Option<[int]>}, g: fn(int, str) -> bool, h: fn()) -> Result<Option<int>, str> { return Ok(None) }\n",
    "fn f() { let x: Option<int>= None; var y: Result<Option<int>, str>= Ok(None) }\n",
    "fn f() { let x: Option<Option<Option<int>>>= None }\n",
    "fn f() {\n}\n\n;; fn g() { }\n",
    # attributes (@derive)
    '@derive(Eq, Ord, Hash, Show, json.Json)\npub struct P { @json(rename = "X", skip = true) x: int\n'
    " @a @b(1, 2.5, n = -3) y: str }\n",
    '@derive(Eq) @tag\n\nenum E { @json("a") A, @v(k = m.n.o, false) B(int)\n @w C, @w(1) C }\n',
    "struct S { @a x: int, @b x: int }\n",
    "@derive(Eq)\nfn f() { }\n",
    "@derive(Eq)\npub fn f() { }\n",
    "@derive([int])\nstruct S { }\n",
    "@derive(a b)\nstruct S { }\n",
    "@\nstruct S { }\n",
    # statements
    MAIN
    % "let a = 1; var b: int = 2\n b += 3; b -= 1; b *= 2; b /= 2; b %= 5\n b &= 1; b |= 2; b ^= 3; b <<= 1; b >>= 1; b >>>= 1",
    MAIN % 'x.y.z = 1\n xs[0][1] = 2\n m["k"] += 1',
    MAIN % "if a { b() } else if c { d() }\n else { e() }",
    MAIN % "if a {\n b()\n}\n\n\nelse {\n c()\n}",
    MAIN % "if P { x: 1 }.x == 1 { }",
    MAIN % "while i < n { i += 1; if i == 3 { break } else { continue } }",
    MAIN % "for i in 0..n { }\n for x in xs { }\n for k in m.keys() { }",
    MAIN % "return",
    MAIN % "if a { return }\n return; return 1",
    MAIN % "match s {\n Circle(r) => print(r),\n Shape.Rect(w, h) => { print(w) }\n _ => {}\n}",
    MAIN % 'match n { 0 => a() 1 => b(); -1 => c() -2.5 => d() "s" => e() true => f() false => g() _ => h() }',
    MAIN % "match x { A => {}, B() => {}, C(_, y) => {} }",
    MAIN % 'match n {\n 0 => a()\n -1 => c()\n -2.5 => d()\n "s" => e()\n true => f()\n 1.5 => g()\n _ => h()\n}',
    MAIN % "if (P { x: 1 }).x == 1 { }\n while (Q { }).ok { }",
    # expressions
    MAIN % "print(1 + 2 * 3 - 4 / 5 % 6, a || b && c == d != e < f <= g > h >= i)",
    MAIN % "print(a | b ^ c & d << e >> f >>> g, ~a, !b, -c, - - 5, -(-5), --5, -0, -0.0, -1.5e3)",
    MAIN % "print(-9223372036854775808, -0x8000_0000_0000_0000, -0xffff_ffff_ffff_ffff, -99999999999999999999)",
    MAIN % "print(-x.y, -f(1), -[1][0], -(1), -true)",
    MAIN % 'let m = {"a": 1, "b": [2, 3]}\n let e = {}\n let l = []\n let n = [[1], [2,\n 3]]',
    MAIN % "let p = Point { x: 1.0, y: 2.0 }\n let q = geometry.Point { x: 1 }\n let r = Pair<int> { a: 1 }",
    MAIN % "let f = fn(x: int, y) -> int { return x + y }\n let g = fn(x) => x * 2\n let h = fn() {}",
    MAIN % "xs.map(fn(x) {\n let y = x\n return y\n})\n call(fn(a) => a, 2)",
    MAIN % "make_adder(2)(3)\n handlers[0](x)\n f(1)?.g()?[0]\n (a.b)(c)\n a.b.c(d).e[f]",
    MAIN % "foo(\n 1,\n 2,\n 3)\n bar[\n 0]",
    MAIN % "foo(\n 1,\n 2\n)",
    MAIN % 'print(b"\\x00", "\\u{e9}", 1_000, 0b1010, 1e400, true, false)',
    MAIN % "let x = a\n .b",
    # components and markup
    "pub component Card(title: str, size: int = 16) {\n state open = false\n state n: int = size\n let big = n > 10\n"
    " fn toggle() { open = !open }\n on mount { n = 1 }\n on unmount { }\n on change(n) { print(n) }\n"
    ' view {\n <div class="card" id={title} hidden>\n  <h2>{title} has {n}</h2>\n'
    "  if open { <p> shown </p> } else if big { <b>big</b> } else { text }\n"
    "  for i in 0..n { <span>{i}</span> }\n  for x in [1, 2] {\n   <i>{x}</i>\n  }\n"
    "  <button on:click={fn() => n += 1} on:input={fn(v) => title = v}>go</button>\n  <Child a={1} />\n </div>\n }\n}\n",
    "component C() { view { <a/>text<b></b> } }\ncomponent D() { view { } }\n",
    "component card() { view { } }\n",
    "component _c() { view { } }\n",
    "component C() { var x = 1\n view { } }\n",
    "component C() {\n view { }\n view { }\n}\n",
    "component C() { view <p></p> }\n",
    "component C() { other }\n",
    "component C() { state x = 1 state y = 2 }\n",
    "component C() { on click { } }\n",
    "component C() { state x = 1 }\n",
    "component C() {\n view {\n",
    "component C() {\n",
    "component C() { view { <p>{<b></b>}</p> } }\n",
    "component C() { view { 1 } }\n",
    "component C() { view { <p a=1></p> } }\n",
    'component C() { view { <p a="1" a="2"></p> } }\n',
    "component C() { view { <p a={1 2}/> } }\n",
    "component C() { view { <p></q> } }\n",
    "component C() { view { <p> } }\n",
    "component C() { view { <p a={1} b} /> } }\n",
    "fn main() { let f = fn(x) => f(x) = 1 }\n",
    # errors
    "enum E {\n A(\n int,\n )\n}\nfn f(\n a: int\n) -> [int] {\n return [\n a,\n ]\n}\n",
    MAIN % "let p = P {\n x: 1\n }\n let m = {\n 1: 2,\n }\n f(\n (\n 1\n ),\n )",
    "fn main() {\n print(1\n",
    "fn main() { let = 1 }\n",
    "fn main() { let x 1 }\n",
    "extern struct S {}\n",
    "extern fn f<T>(x: T)\n",
    "let x = 1\n",
    "pub impl S { }\n",
    "pub x\n",
    "impl Show<T> for S { }\n",
    "impl S { let x = 1 }\n",
    "impl S { fn f<T>(self) {} }\n",
    "trait T<U> { }\n",
    "trait T { let x }\n",
    "trait T { fn f<U>(self) }\n",
    "trait T { fn f(self) fn g(self) }\n",
    "fn main() {\n print(1)\n",
    "fn main() { match x {\n A => {}\n",
    "fn main() { a b }\n",
    "fn main() { f() = 1 }\n",
    "fn main() { 1 + 2 = 3 }\n",
    "fn main() { match x { -y => {} } }\n",
    'fn main() { match x { -"s" => {} } }\n',
    'fn main() { match x { b"x" => {} } }\n',
    "fn main() { let x = ) }\n",
    "fn main() { let x = }\n",
    "fn main() { let x = 1 +\n 2 }\n",
    "fn main() { if x { } else }\n",
    "fn main() { for i 0..3 { } }\n",
    "fn main() { let p = P { x: 1\n } }\n",
    "fn main() { let f = fn(x: ) => x }\n",
    "fn f(x) { }\n",
    "fn f(self) { }\n",
    "impl S { fn f(var self y) { } }\n",
    "struct S { x }\n",
    "enum E { A(int B }\n",
    "fn f() -> { }\n",
    "fn f() -> Option<int { }\n",
    "fn main() { print(1 $ 2) }\n",
    'fn main() { let s = "é" é }\n',
    "fn",
    "struct",
    "",
]


def test_errors_are_covered():
    """Every parser error message in parser.py appears in at least one case above, except the markup errors the lexer
    already stops (a markup block left open, a stray token among markup, a tag without its > or />)."""
    outs = [dump.tree(src) for src in CASES]
    errors = [o for o in outs if o.startswith("error\t")]
    assert len(errors) >= 30
    for msg in [
        "expected a name",
        "expected 'fn' after extern",
        "expected 'fn', 'struct', 'enum', 'trait', 'impl', 'component' or 'import'",
        "pub goes before",
        "an attribute such as @derive(...) goes before",
        "expected a name, a string or a number in @derive(...)",
        "a trait takes no type arguments",
        "expected 'fn' inside impl",
        "cannot have type parameters of its own",
        "a trait takes no type parameters",
        "expected 'fn' inside trait",
        "takes no type parameters of its own",
        "an extern function cannot be generic",
        "missing '}'",
        "expected the end of the statement",
        "only a name, a field or a list element can be assigned to",
        "a pattern is a variant, a literal or _",
        "expected a value",
        "a component's name starts with a capital letter",
        "a component keeps changing values in 'state'",
        "a component has one view",
        "expected '{' after view",
        "expected state, let, fn, on or view in a component",
        "expected the end of the line",
        "has no view",
        "expected mount, unmount or change after 'on'",
        "missing '}' at the end of the component",
        "markup cannot go inside { }",
        "twice",
        "is not closed",
        "to close <p>",
    ]:
        assert any(msg in o for o in errors), msg
