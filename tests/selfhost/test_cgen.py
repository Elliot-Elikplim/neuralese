"""The self-hosted C generator (compiler/cgen.nls) against the Python one: the same C text, byte for byte.

compare.py checks the whole test corpus; these cases cover parts of codegen.py the corpus rarely reaches (threads,
string appends, assignments into bytes and maps, matches on strings, closures, map loops), and the bootstrap: the
compiler built by Python and the compiler built by itself both give the C the Python compiler gives for
compiler/main.nls, so stage 1, stage 2 and stage 3 agree.
"""

import os
import subprocess

import pytest

from neuralese.compiler import build, resolve
from selfhost import compare, dump

CASES = [
    # string appends, in place and through a list element
    'fn main() {\n var s = "a"\n s += "b" + str(1) + "c"\n s = s + "d" + s\n var xs = ["x"]\n xs[0] += "y" + "z"\n print(s, xs) }\n',
    # assignments into bytes, maps and nested fields
    "struct P { x: int, tags: [str] }\nfn main() {\n var b = bytes.zeros(3)\n b[1] = 7\n b[2] += 300\n var m: {str: P} = {}\n"
    ' m["a"] = P { x: 1, tags: [] }\n m["a"].x += 2\n m["a"].tags.push("t")\n print(b, m) }\n',
    # matches on strings, ints and enum payloads with counted values
    'enum E { A(str, [int]), B }\nfn f(e: E) -> str {\n match e {\n A(s, xs) => return s + str(xs.len())\n B => return "b"\n }\n}\n'
    'fn main() {\n let w = "hi"\n match w {\n "hi" => print(1)\n _ => print(2)\n }\n print(f(E.A("x", [1, 2])), f(E.B)) }\n',
    # loops over maps (with the fast path for m[k]), bytes, lists, ranges, with break and continue
    'fn main() {\n var m: {str: int} = {"a": 1, "b": 2}\n var t = 0\n for k in m { t += m[k] }\n for c in "ab".bytes() { t += c }\n'
    " for x in [1, 2, 3] {\n if x == 2 { continue }\n if x == 3 { break }\n t += x }\n for i in 0..4 { t += i }\n print(t) }\n",
    # closures capturing counted values, function values and Option/Result methods
    "fn twice(f: fn(int) -> int, x: int) -> int { return f(f(x)) }\nfn inc(x: int) -> int { return x + 1 }\n"
    'fn main() {\n let name = "n"\n let g = fn(x: int) -> int => x + name.len()\n print(twice(g, 1), twice(inc, 1))\n'
    ' let o: Option<str> = Some("v")\n print(o.unwrap_or("d"), o.is_some()) }\n',
    # threads, channels, mutexes and atomics
    "fn work(c: Channel<int>, n: int) { for i in 0..n { c.send(i) }\n c.close() }\nfn main() {\n let c: Channel<int> = channel(4)\n"
    " let t = spawn(fn() => work(c, 3))\n var s = 0\n for v in c { s += v }\n t.join()\n let a: Atomic = atomic(0)\n a.add(s)\n"
    " let m: Mutex<[int]> = mutex([])\n m.with(fn(xs: [int]) => xs.push(1))\n print(a.get()) }\n",
    # try, early returns from nested scopes and an int exit code
    'fn parse(s: str) -> Result<int, str> {\n if s == "" { return Err("empty") }\n return Ok(s.len()) }\n'
    "fn both(a: str, b: str) -> Result<int, str> {\n let x = parse(a)?\n let y = parse(b)?\n return Ok(x + y) }\n"
    'fn main() -> int {\n match both("ab", "") {\n Ok(v) => return v\n Err(e) => { print(e)\n return 3 }\n }\n}\n',
    # a type error and a syntax error give the same message
    'fn main() { let x: int = "a" }\n',
    "fn main( {\n",
]


@pytest.fixture(scope="module")
def nlsc():
    return compare.build_nlsc()


def env():
    return {**os.environ, "NEURALESE_STD": resolve.STD, "NEURALESE_RUNTIME": compare.RUNTIME_DIR}


def c_text(nlsc, main: str, cwd=None) -> str:
    r = subprocess.run([nlsc, "c", main, main], capture_output=True, text=True, encoding="utf-8", env=env(), cwd=cwd)
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.mark.parametrize("src", CASES)
def test_c_matches(nlsc, src, tmp_path):
    main = tmp_path / "main.nls"
    main.write_text(src, encoding="utf-8")
    assert c_text(nlsc, str(main), tmp_path) == dump.c(src, str(main)) + "\n"


def test_cases_compile():
    for src in CASES:
        if not dump.c(src, None).startswith("error\t"):
            assert build(src)


def test_bootstrap(nlsc, tmp_path):
    main = os.path.join(compare.ROOT, "compiler", "main.nls")
    with open(main, encoding="utf-8") as f:
        want = dump.c(f.read(), main) + "\n"
    c1 = c_text(nlsc, main)  # stage 1: nlsc as the tests build it (from the C seed, decision 0034)
    assert c1 == want
    stage2 = str(tmp_path / "nlsc2")
    (tmp_path / "c1.c").write_text(c1, encoding="utf-8")
    r = subprocess.run(
        ["cc", "-O1", "-std=c11", "-w", str(tmp_path / "c1.c"), "-o", stage2, "-lm"], capture_output=True
    )
    assert r.returncode == 0, r.stderr
    c2 = c_text(stage2, main)  # stage 2: nlsc built from its own C
    assert c2 == c1
