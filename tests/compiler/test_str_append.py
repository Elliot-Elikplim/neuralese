"""s += x and s = s + x on a str append in place when nothing else holds the string, so a loop of appends is linear.
These check that a shared string, a literal and every other holder still see the old value, and run the programs with
the pool allocator on (UndefinedBehaviorSanitizer alone) as well as under AddressSanitizer."""

from test_allocator import ubsan_run

from support import main, ok, run

SHARING = main(
    """
    var a = "x"
    var b = a
    b += "y"
    b += "z"
    print(a, b)
    var l: [str] = []
    var s = "start"
    for i in 0..3 {
        s += str(i)
        l.push(s)
    }
    s += "!"
    print(l, s)
    var lit = ""
    for i in 0..3 { lit += "ab" }
    print(lit, "")
    var c = lit
    lit = lit + "c" + "d"
    print(c, lit)
    """
)


PLACES = main(
    """
    var p = P { name: "n", n: 1 }
    for i in 0..4 { p.name += str(i) }
    var l = ["a", "b"]
    for i in 0..3 { l[1] += "+" }
    var m: {str: str} = {}
    m["k"] = "v"
    m["k"] += "w"
    m["k"] += m["k"]
    print(p.name, l, m["k"])
    var s = "ab"
    s += s
    s = s + s + "."
    print(s)
    """,
    "struct P { name: str, n: int }",
)


GROWTH = main(
    """
    var s = ""
    var t = ""
    for i in 0..20000 {
        s += "é" + str(i % 10)
        t = t + str(i % 7)
        if i == 10 { print(s.len(), s) }
    }
    var sum = 0
    for c in s.chars() { if c == "é" { sum += 1 } }
    print(s.len(), sum, t.len(), t.slice(0, 14), t.slice(t.len() - 7, t.len()))
    let whole = s
    s += "end"
    print(whole.len(), s.len(), s.ends_with("9end"), whole.ends_with("9"))
    """
)
GROWTH_OUT = "33 é0é1é2é3é4é5é6é7é8é9é0\n60000 20000 20000 01234560123456 1234560\n60000 60003 true true\n"


def test_long_strings_cross_from_the_pool_to_large_blocks():
    ok(GROWTH, GROWTH_OUT)
    assert ubsan_run(GROWTH) == GROWTH_OUT
    assert ubsan_run(SHARING) == run(SHARING)[0]
    assert ubsan_run(PLACES) == run(PLACES)[0]
