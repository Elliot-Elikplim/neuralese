"""Threads: spawn, join, and the copies that keep threads from sharing anything they can change.

Every program here runs three times: optimised, under AddressSanitizer and UndefinedBehaviorSanitizer (ok), and under
ThreadSanitizer (tsan), which reports any memory two threads touch without one waiting for the other."""

import os
import re
import shutil
import subprocess

import pytest

from neuralese.compiler import build
from support import EX, main, ok, run


def test_print_lines_from_threads_do_not_mix():
    src = main(
        """    var hs: [Thread<void>] = []
    for i in 0..8 {
        hs.push(spawn(fn() { for j in 0..200 { print("thread", i, "line", j, "of", 200) } }))
    }
    for h in hs { h.join() }"""
    )
    out, err, code = run(src)
    assert code == 0, err
    lines = out.splitlines()
    assert len(lines) == 1600
    assert all(re.fullmatch(r"thread [0-7] line \d+ of 200", ln) for ln in lines)


@pytest.mark.skipif(shutil.which("taskset") is None, reason="needs taskset")
def test_os_cpus_counts_the_processors_this_process_may_use():
    exe = build("import std.os\nfn main() { print(os.cpus()) }\n")
    r = subprocess.run(["taskset", "-c", "0", exe], capture_output=True, text=True, check=True)
    assert r.stdout == "1\n"


def test_threads_example():
    path = os.path.join(EX, "threads.nls")
    out = "8000 4000 2134 13\n[1, 2, 3, 4] [1, 2, 3]\n"
    ok(open(path).read(), out, path=path)
    out_t, err, code = run(open(path).read(), sanitize="thread", path=path)
    assert (out_t, code) == (out, 0) and "ThreadSanitizer" not in err, err
