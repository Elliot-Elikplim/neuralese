"""Tasks (decision 0009): task(f), .await, is_done and os.sleep_ms on a scheduler per thread.

Each program runs optimised, under AddressSanitizer and UndefinedBehaviorSanitizer (ok), and under ThreadSanitizer
(tsan). Both sanitizers are told about every switch between task stacks, so a mistake in the switching shows up as
a report here."""

from support import ok, tsan


def both(src, expected):
    ok(src, expected)
    tsan(src, expected)


NESTED = """import std.os

fn fib(n: int) -> int {
    if n < 2 { return n }
    return fib(n - 1) + fib(n - 2)
}

fn tree(depth: int) -> int {
    if depth == 0 { return 1 }
    let l = task(fn() => tree(depth - 1))
    let r = task(fn() => tree(depth - 1))
    return l.await + r.await
}

fn main() {
    print(tree(10))
    var ts: [Task<int>] = []
    for i in 0..2000 { ts.push(task(fn() => fib(i % 15))) }
    var s = 0
    for t in ts { s += t.await }
    print(s)
    var n = 0
    for i in 0..20000 {
        let t = task(fn() => i)
        n += t.await
    }
    print(n)
}
"""


def test_tasks_start_tasks_and_stacks_are_reused():
    both(NESTED, "1024\n" + f"{sum(_fib(i % 15) for i in range(2000))}\n199990000\n")


def _fib(n):
    return n if n < 2 else _fib(n - 1) + _fib(n - 2)
