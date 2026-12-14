"""Move the tests that compare a pass of nlsc with the Python compiler's (tests/selfhost: tokens, tree, resolved,
checked) to nltest cases of kind nlsc, and prove the move kept every outcome.

    python tests/runner/convert_dumps.py [--keep]

Migration tooling, deleted with the last batch (docs/decisions/0026-test-runner.md). Each moved test becomes a case
whose expected output is what the Python compiler gives (tests/selfhost/dump.py), the text the pytest test compared
nlsc's output with; tests/selfhost/test_cases_samec.py checks that it still is. As convert.py does, it runs the tests
under pytest and the cases under nltest and compares the outcome of every test, checks that nltest fails every case
with its expected output broken, and only then removes the Python tests.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "tests"), os.path.join(ROOT, "src")]

import convert  # noqa: E402

# test file -> {test function: (nlsc command, how its parameter gives the files)}
MOVES = {
    "tests/selfhost/test_lexer.py": {"test_tokens_match": ("tokens", "src")},
    "tests/selfhost/test_parser.py": {"test_tree_matches": ("tree", "src")},
    "tests/selfhost/test_check.py": {"test_checked_matches": ("checked", "main"), "test_modules": ("checked", "files")},
    "tests/selfhost/test_resolve.py": {"test_resolved_matches": ("resolved", "files")},
}
# Left in Python: tests/selfhost/test_derive.py, whose largest case expects 520 KB of output (many(70)), and
# tests/selfhost/test_cgen.py, which compares whole C files.

COLLECTOR = """
import json, os
_out = os.environ["NLTEST_ITEMS"]
_items = []


def pytest_collection_modifyitems(items):
    for it in items:
        cs = getattr(it, "callspec", None)
        _items.append({"nodeid": it.nodeid, "fn": it.originalname, "params": dict(cs.params) if cs else {}})
    with open(_out, "w", encoding="utf-8") as f:
        json.dump(_items, f)
"""


def expected(cmd: str, src: str, files: dict, at: str | None) -> str:
    """What the Python compiler gives, as the pytest tests compute it: in a fresh folder holding the files, with
    $WORK standing for that folder."""
    from selfhost import dump

    tmp = tempfile.mkdtemp(prefix="nltest-dump-")
    try:
        for rel, text in files.items():
            p = os.path.join(tmp, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)
        path = at.replace("$WORK", tmp) if at else None
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(src)
        out = getattr(dump, cmd)(src, path) + "\n"
        return out.replace(tmp, "$WORK")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def case_lines(name: str, cmd: str, how: str, value) -> list[str]:
    files, at = {}, None
    if how == "src":
        src = value
    elif how == "main":
        src, at = value, "$WORK/main.nls"
    else:
        files = {k: v for k, v in value.items() if k != "main.nls"}
        src, at = value["main.nls"], "$WORK/main.nls"
    out = [f"=== {name}"]
    for rel, text in files.items():
        if " " in rel:
            raise convert.Unmovable(f"a space in {rel}")
        out += convert.section(f"file {rel}", text)
    out += convert.section(f"src nlsc={cmd}" + (f" at={at}" if at else ""), src)
    out += convert.section("out", expected(cmd, src, files, at))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nltest", default=os.path.join(ROOT, "build", "nltest"))
    ap.add_argument("--nlsc", default=os.environ.get("NLSC", ""))
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="nltest-convert-")
    with open(os.path.join(tmp, "nltest_collector.py"), "w") as f:
        f.write(COLLECTOR)
    env = {
        **os.environ,
        "NLTEST_ITEMS": os.path.join(tmp, "items.json"),
        "PYTHONPATH": os.pathsep.join([tmp, os.environ.get("PYTHONPATH", "")]),
    }
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--collect-only", "-p", "nltest_collector", "-p", "no:cacheprovider", *MOVES],
        cwd=ROOT, env=env, stdin=subprocess.DEVNULL, capture_output=True,
    )  # fmt: skip
    items = json.load(open(env["NLTEST_ITEMS"]))
    status = 0
    for test_file, fns in MOVES.items():
        mine = [it for it in items if it["nodeid"].startswith(test_file + "::") and it["fn"] in fns]
        stem = os.path.basename(test_file)[len("test_") : -len(".py")]
        target = os.path.join(ROOT, "tests", "cases", "selfhost", stem + ".nlt")
        rel_target = os.path.relpath(target, ROOT)
        lines = [f"# Moved from {test_file}. Each expected output is the Python compiler's (tests/selfhost/dump.py)."]
        names = []
        for it in mine:
            name = it["nodeid"].split("::", 1)[1]
            cmd, how = fns[it["fn"]]
            value = next(iter(it["params"].values()))
            lines += case_lines(name, cmd, how, value)
            names.append(name)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        t0 = time.time()
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={tmp}/py.xml",
             *(f"{test_file}::{fn}" for fn in fns)],
            cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True,
        )  # fmt: skip
        t_py = time.time() - t0
        nl = [a.nltest, "--root", ROOT, "-q", *(["--nlsc", a.nlsc] if a.nlsc else [])]
        t0 = time.time()
        subprocess.run(
            [*nl, "--junit", f"{tmp}/nl.xml", rel_target], cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True
        )
        t_nl = time.time() - t0
        py, got = convert.junit(f"{tmp}/py.xml"), convert.junit(f"{tmp}/nl.xml")
        differ = [n for n in names if py.get(n) != got.get(n)]
        # nltest must fail every case when its expected output is broken
        broken = os.path.join(tmp, "broken")
        shutil.rmtree(broken, ignore_errors=True)
        shutil.copytree(os.path.join(ROOT, "tests", "cases"), os.path.join(broken, "tests", "cases"))
        for d in ("lib", "src", "examples"):
            os.symlink(os.path.join(ROOT, d), os.path.join(broken, d))
        bt = os.path.join(broken, rel_target)
        with open(bt, encoding="utf-8") as f:
            text = f.read()
        with open(bt, "w", encoding="utf-8") as f:
            f.write(convert.broken_copy(text))
        subprocess.run(
            [a.nltest, "--root", broken, "-q", "--junit", f"{tmp}/br.xml", *(["--nlsc", a.nlsc] if a.nlsc else []), rel_target],
            cwd=broken, stdin=subprocess.DEVNULL, capture_output=True,
        )  # fmt: skip
        br = convert.junit(f"{tmp}/br.xml")
        caught = sum(1 for n in names if br.get(n) == "failed")
        passed = sum(1 for n in names if py.get(n) == "passed")
        print(f"{test_file}: {len(names)} tests, {passed} passed under pytest; outcomes differ for {len(differ)}; "
              f"nltest failed {caught} of {len(names)} with the expected output broken; pytest {t_py:.1f}s, nltest {t_nl:.1f}s")  # fmt: skip
        for n in differ[:10]:
            print(f"  differs: {n}: pytest {py.get(n)}, nltest {got.get(n)}")
        if differ or caught != len(names) or len(py) < len(names):
            os.remove(target)
            status = 1
            continue
        if not a.keep:
            convert.remove_functions(test_file, set(fns))
    shutil.rmtree(tmp, ignore_errors=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
