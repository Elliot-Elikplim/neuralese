"""The small-object pool. Sanitized builds bypass it so AddressSanitizer sees every object, so these programs are also
built with only UndefinedBehaviorSanitizer, where the pool is in use, and checked against the plain optimised build."""

import os
import subprocess
import tempfile

from neuralese.compiler import to_c
from support import ENV, run

CHURN = """
struct Pair { a: str, b: int }

fn label(i: int) -> str {
    var s = ""
    for k in 0..i % 300 { s += "x" }
    return s + str(i)
}

fn main() {
    var total = 0
    for round in 0..40 {
        var keep: [Pair] = []
        var seen: {str: int} = {}
        for i in 0..500 {
            let s = label(i * 7 + round)
            let f = fn(n: int) -> int { return n + s.len() }
            if i % 3 == 0 { keep.push(Pair { a: s, b: f(i) }) }
            seen[s] = i
        }
        for p in keep { total += p.a.len() + p.b }
        total += seen.len()
    }
    print(total)
}
"""


def ubsan_run(src):
    """Build `src` with UndefinedBehaviorSanitizer alone, so the pool allocator is active, and return its output."""
    with tempfile.TemporaryDirectory() as d:
        c, exe = os.path.join(d, "p.c"), os.path.join(d, "p")
        with open(c, "w", encoding="utf-8") as f:
            f.write(to_c(src))
        flags = ["-O1", "-g", "-std=c11", "-w", "-fsanitize=undefined", "-fno-sanitize-recover=all"]
        subprocess.run(["cc", *flags, c, "-o", exe, "-lm"], check=True)
        r = subprocess.run([exe], capture_output=True, text=True, env=ENV, timeout=120)
        assert r.returncode == 0, r.stderr
        assert "runtime error" not in r.stderr, r.stderr
        return r.stdout


def expected_total():
    total = 0
    for rnd in range(40):
        keep, seen = [], {}
        for i in range(500):
            s = "x" * ((i * 7 + rnd) % 300) + str(i * 7 + rnd)
            if i % 3 == 0:
                keep.append((s, i + len(s)))
            seen[s] = i
        total += sum(len(a) + b for a, b in keep) + len(seen)
    return total


def test_pool_reuses_blocks_of_every_size_class():
    want = f"{expected_total()}\n"
    out, err, code = run(CHURN)
    assert code == 0, err
    assert out == want
    assert ubsan_run(CHURN) == want


def test_pool_is_off_under_address_sanitizer():
    out, err, code = run(CHURN, sanitize=True)
    assert code == 0 and "ERROR" not in err, err
    assert out == f"{expected_total()}\n"
