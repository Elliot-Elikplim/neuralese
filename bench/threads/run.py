"""Scaling across cores: each program with 1, 2, 4, ... threads (up to the processors this machine has). Best of three
wall-clock runs; every run must print the same answer. When rustc is installed, the same programs written in Rust
with std::thread (bench/threads/rust) run next to them at the same thread counts, and must print the same answers.

python bench/threads/run.py
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from neuralese.compiler import build  # noqa: E402

PROGRAMS = ("sum", "primes", "strings", "channel", "mutex")


def best(cmd, n=3):
    out, times = None, []
    for _ in range(n):
        t = time.perf_counter()
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        times.append(time.perf_counter() - t)
    return min(times), out.strip()


def rust(name, out_dir):
    """Build bench/threads/rust/<name>.rs with optimisations, or return None when rustc is missing."""
    rustc = shutil.which("rustc") or os.path.expanduser("~/.cargo/bin/rustc")
    if not os.path.exists(rustc):
        return None
    exe = os.path.join(out_dir, name)
    src = os.path.join(HERE, "rust", name + ".rs")
    subprocess.run([rustc, "-C", "opt-level=3", "-C", "codegen-units=1", src, "-o", exe], check=True)
    return exe


def row(label, exe, counts):
    times, answers = [], set()
    for n in counts:
        t, out = best([exe, str(n)])
        times.append(t)
        answers.add(out)
    assert len(answers) == 1, f"{label}: answers differ: {answers}"
    cols = "".join(f"{t * 1e3:8.0f}ms" for t in times)
    print(f"{label:16s}{cols}   {times[0] / times[-1]:6.2f}x   {next(iter(answers))}")
    return answers.pop()


def main():
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    counts = [n for n in (1, 2, 4, 8, 16, 32, 64) if n <= cpus]
    print(f"{cpus} processors")
    print(f"{'program':16s}" + "".join(f"{f'{n} thr':>10s}" for n in counts) + "   speed-up   answer")
    with tempfile.TemporaryDirectory() as tmp:
        for name in PROGRAMS:
            path = os.path.join(HERE, name + ".nls")
            exe = build(open(path, encoding="utf-8").read(), path=path)
            answer = row(name, exe, counts)
            rexe = rust(name, tmp)
            if rexe:
                assert row(name + " (Rust)", rexe, counts) == answer, f"{name}: Rust prints another answer"


if __name__ == "__main__":
    main()
