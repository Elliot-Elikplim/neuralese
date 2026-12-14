"""Compare a pass of the self-hosted compiler (compiler/) with the Python compiler over a corpus of programs.

    python tests/selfhost/compare.py tokens            # record the corpus if missing, build nlsc, compare
    python tests/selfhost/compare.py tokens --record   # record the corpus again first
    python tests/selfhost/compare.py resolved          # modules and names: each program at the path it was compiled at

The corpus is every program the test suite compiles (recorded by recorder.py), plus every .nls file in examples/,
bench/, lib/std/ and compiler/. A program matches when both compilers print the same text for it. Prints the count
matched, the first differences, and the time each compiler took. Exit status 1 when any program differs. The
resolved stage leaves out programs built with project packages, which the self-hosted compiler does not load yet.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import dump  # noqa: E402

from neuralese.compiler import resolve  # noqa: E402

CORPUS = os.path.join(ROOT, "build", "corpus")
RUNTIME_DIR = os.path.join(ROOT, "src", "neuralese", "runtime")


def record(corpus: str) -> None:
    env = {
        **os.environ,
        "NEURALESE_CORPUS": corpus,
        "PYTHONPATH": os.pathsep.join([os.path.join(ROOT, "src"), os.path.join(ROOT, "tests")]),
    }
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "selfhost.recorder", "--ignore=tests/selfhost"],
        cwd=ROOT,
        env=env,
        check=False,
    )


def programs(corpus: str) -> list:
    files = sorted(glob.glob(os.path.join(corpus, "*.nls")))
    for d in ("examples", "bench", "lib/std", "compiler"):
        files += sorted(glob.glob(os.path.join(ROOT, d, "**", "*.nls"), recursive=True))
    return files


def compiled_at(path: str):
    """Where a program was compiled: the path recorded beside a corpus program (None for none), or the file itself.
    False for a program built with project packages."""
    meta = os.path.splitext(path)[0] + ".json"
    if not os.path.exists(meta):
        return path
    with open(meta, encoding="utf-8") as f:
        m = json.load(f)
    return False if m["packages"] else m["path"]


def build_nlsc() -> str:
    """The self-hosted compiler for the current compiler/*.nls: NEURALESE_NLSC, or from the build cache, built from
    the C seed the first time (selfhost.nlsc). Building it again for every test module took about a minute each."""
    from neuralese.compiler import selfhost

    return selfhost.nlsc()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(dump.STAGES))
    ap.add_argument("--record", action="store_true", help="record the corpus again")
    ap.add_argument("--corpus", default=CORPUS)
    ap.add_argument("--show", type=int, default=5, help="differences to print")
    a = ap.parse_args()
    if a.record or not glob.glob(os.path.join(a.corpus, "*.nls")):
        record(a.corpus)
    nlsc = build_nlsc()
    files = programs(a.corpus)
    same, diffs, t_py, t_nls, skipped = 0, [], 0.0, 0.0, 0
    env = {**os.environ, "NEURALESE_STD": resolve.STD, "NEURALESE_RUNTIME": RUNTIME_DIR}
    for path in files:
        with open(path, encoding="utf-8", newline="") as f:  # keep a \r inside a string as it is
            src = f.read()
        args, at = [nlsc, a.stage, path], None
        if a.stage in ("resolved", "checked", "c"):
            at = compiled_at(path)
            if at is False:
                skipped += 1
                continue
            args.append(at or "-")
        t = time.perf_counter()
        want = dump.STAGES[a.stage](src, at) + "\n"
        t_py += time.perf_counter() - t
        t = time.perf_counter()
        r = subprocess.run(args, capture_output=True, text=True, env=env)
        t_nls += time.perf_counter() - t
        if r.returncode == 0 and r.stdout == want:
            same += 1
        else:
            diffs.append((path, want, r.stdout + r.stderr))
    print(f"{a.stage}: {same} of {len(files) - skipped} programs match")
    if skipped:
        print(f"left out: {skipped} programs built with project packages")
    print(f"time: Python {t_py * 1000:.0f} ms in process; nlsc {t_nls * 1000:.0f} ms including process start")
    for path, want, got in diffs[: a.show]:
        wl, gl = want.splitlines(), got.splitlines()
        k = next((i for i, (x, y) in enumerate(zip(wl, gl)) if x != y), min(len(wl), len(gl)))
        print(f"\n{os.path.relpath(path, ROOT)} line {k + 1}")
        print(f"  python: {wl[k] if k < len(wl) else '(end)'}")
        print(f"  nlsc:   {gl[k] if k < len(gl) else '(end)'}")
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
