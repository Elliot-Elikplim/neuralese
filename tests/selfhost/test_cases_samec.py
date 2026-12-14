"""Both compilers on every program in tests/cases: nltest builds those programs with the self-hosted compiler only, so
this keeps the check that tests/selfhost/samec.py makes for the pytest suite (the Python compiler and nlsc give the
same C, the same JavaScript and the same errors). It stays in Python because the Python compiler it compares with is
Python (docs/decisions/0026-test-runner.md).

One test per case file; the steps of its cases are compiled by both compilers in a few worker processes.
"""

from __future__ import annotations

import glob
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
FILES = sorted(glob.glob(os.path.join(ROOT, "tests", "cases", "**", "*.nlt"), recursive=True))


# The web target's newer parts are in the self-hosted compiler only (docs/reference/web.md): a `web` step, and a
# program that imports std.web, std.webgl or std.webgpu or declares an extern component, a JavaScript function, a
# page, a site block or a theme,
# have nothing in the Python compiler to compare with. Nor do programs on std.gpu or std.nn, whose kernels
# (`@kernel pub fn`) only the self-hosted compiler reads, or with `@device` functions, which only it knows; a program
# compiled at a path counts its own modules there.
SELF_HOSTED_ONLY = re.compile(
    r'^(import std\.(web|webgl|webgpu|gpu|nn)\b|extern component |extern fn [^\n]*\) ?(-> \S+ )?from "|page "|site \{|theme \{|@device\b)',
    re.M,
)
LOCAL_IMPORT = re.compile(r"^import (\w+)\b", re.M)


def self_hosted_only(text: str, at: str | None) -> bool:
    """Whether the program, or a module of its own next to the path it is compiled at, needs the self-hosted compiler."""
    if SELF_HOSTED_ONLY.search(text):
        return True
    if not at:
        return False
    here = os.path.dirname(os.path.join(ROOT, at))
    for name in LOCAL_IMPORT.findall(text):
        mod = os.path.join(here, name + ".nls")
        if name != "std" and os.path.exists(mod):
            with open(mod, encoding="utf-8") as f:
                if SELF_HOSTED_ONLY.search(f.read()):
                    return True
    return False


def unescape_one(m) -> str:
    e = m.group(1)
    return chr(int(e[1:], 16)) if e[0] == "x" else {"\\": "\\", "r": "\r", "t": "\t", "0": "\0"}[e]


def steps(path: str) -> list[tuple]:
    """(case name, program, path it is compiled at, line, nlsc command, files, expected output) for every step of
    every case in the file, read the way tests/runner/cases.nls reads it; the last three only for steps of kind nlsc."""
    out, case, src, at, line, sec, acc, files = [], "", None, None, 0, None, [], {}

    def close():
        nonlocal src
        if sec is None:
            return
        words = sec.split()
        text = "".join(ln + "\n" for ln in acc)
        flags = set()
        while len(words) > 1 and words[-1] in ("nonl", "escaped"):
            flags.add(words.pop())
        if "nonl" in flags and text.endswith("\n"):
            text = text[:-1]
        if "escaped" in flags:
            text = re.sub(r"\\(x[0-9a-fA-F]{2}|.)", unescape_one, text)
        if words[0] == "src" and ("web" in words[1:] or self_hosted_only(text, at)):
            out.append(None)  # nothing to compare: dropped below
        elif words[0] == "src":
            cmd = next((w[5:] for w in words if w.startswith("nlsc=")), None)
            out.append((case, text, at, line, cmd, dict(files)))
        elif words[0] == "file" and len(words) == 2:
            files[words[1]] = text
        elif words[0] == "out" and out and out[-1] and out[-1][4] and len(out[-1]) == 6:
            out[-1] = (*out[-1], text)

    with open(path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    for i, ln in enumerate(lines, 1):
        if ln.startswith(("=== ", "--- ")):
            close()
            sec, acc = None, []
            if ln.startswith("=== "):
                case = ln[4:].strip()
                files = {}
            else:
                sec = ln[4:].strip()
                if sec.split()[0] == "src":
                    at = next((w[3:] for w in sec.split() if w.startswith("at=")), None)
                    line = i
        elif sec is not None:
            acc.append(ln[1:] if ln.startswith("\\") else ln)
    close()
    return [j for j in out if j is not None]


def both(job):
    """Compile one program with both compilers (samec, installed in each worker, compares them); None when they
    agree, else what differs."""
    import sys

    sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))
    import neuralese.compiler as compiler
    from selfhost import samec

    samec.install()
    name, src, at, line, cmd, files = job[:6]
    if cmd:
        return reference(name, src, at, line, cmd, files, job[6] if len(job) > 6 else None)
    path = os.path.join(ROOT, at) if at else None
    try:
        for to in (compiler.to_c, compiler.to_js):
            try:
                to(src, path)
            except (compiler.SyntaxErr, compiler.TypeErr, compiler.Unsupported):
                pass  # the same error from both: samec compared them before raising
    except samec.Mismatch as e:
        return f"{name} (line {line}): {e}"
    return None


def python_output(src, at, cmd, files) -> str:
    """What the Python compiler gives for a step of kind nlsc (tests/selfhost/dump.py), in a fresh folder holding the
    case's files, with $WORK standing for that folder."""
    import shutil
    import tempfile

    from selfhost import dump

    tmp = tempfile.mkdtemp(prefix="nltest-ref-")
    try:
        for rel, text in files.items():
            p = os.path.join(tmp, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write(text.replace("$WORK", tmp))
        path = at.replace("$WORK", tmp) if at and at != "-" else None
        if path:  # nltest writes the program there and reads it from there
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(src)
        return (getattr(dump, cmd)(src, path) + "\n").replace(tmp, "$WORK")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def reference(name, src, at, line, cmd, files, want):
    """None when a step of kind nlsc still expects what the Python compiler gives, else what is wrong; the case is
    then brought up to date with python tests/selfhost/test_cases_samec.py --refresh."""
    if python_output(src, at, cmd, files) == want:
        return None
    return f"{name} (line {line}): the Python compiler's {cmd} output is no longer the case's expected output"


@pytest.mark.parametrize("path", FILES, ids=[os.path.relpath(f, os.path.join(ROOT, "tests", "cases")) for f in FILES])
def test_both_compilers_agree(path):
    jobs = steps(path)
    if not jobs:
        pytest.skip("only programs for the self-hosted compiler's web target")
    if os.environ.get("NEURALESE_SAMEC") == "0":
        pytest.skip("NEURALESE_SAMEC=0")
    from selfhost import samec

    samec.nlsc()  # built once here, before the workers ask for it
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1), mp_context=multiprocessing.get_context("spawn")) as pool:
        bad = [r for r in pool.map(both, jobs) if r]
    assert not bad, "\n".join(bad)


def refresh(path: str) -> int:
    """Write the Python compiler's current output into the expected output of every step of kind nlsc in a case
    file; returns how many changed. For a deliberate change to the Python compiler's dumps:
    python tests/selfhost/test_cases_samec.py --refresh."""
    import sys

    sys.path.insert(0, os.path.join(ROOT, "tests", "runner"))
    from casefile import section

    jobs = [j for j in steps(path) if j[4]]
    with open(path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    changed, k, i = 0, 0, 0
    while i < len(lines) and k < len(jobs):
        ln = lines[i]
        if ln.startswith("--- src") and "nlsc=" in ln:
            name, src, at, line, cmd, files, want = jobs[k]
            k += 1
            j = i + 1
            while j < len(lines) and not lines[j].startswith(("--- out", "=== ")):
                j += 1
            if j < len(lines) and lines[j].startswith("--- out"):
                end = j + 1
                while end < len(lines) and not lines[end].startswith(("--- ", "=== ")):
                    end += 1
                got = python_output(src, at, cmd, files)
                if got != want:
                    lines[j:end] = section("out", got)
                    changed += 1
                i = j
        i += 1
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return changed


if __name__ == "__main__":
    import sys

    sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "tests")]
    if sys.argv[1:] != ["--refresh"]:
        sys.exit("usage: python tests/selfhost/test_cases_samec.py --refresh")
    for f in FILES:
        n = refresh(f)
        if n:
            print(f"{os.path.relpath(f, ROOT)}: {n} expected outputs written again")
