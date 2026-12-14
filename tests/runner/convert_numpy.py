"""Move tests that compare a program's results with another implementation (NumPy, hashlib, OpenSSL) to nltest
cases whose expected output is that implementation's result, stored once: with the tolerance the test allowed for
numbers (an `out-close` section), exactly for text. Migration tooling, deleted with convert.py.

    python tests/runner/convert_numpy.py tests/compiler/test_tensors.py --only test_a,test_b

It runs the tests under pytest with the module's helpers wrapped: `results(decls, exprs)` gives the program,
`check(decls, cases, rtol)` and `np.isclose(got, want, rtol, atol)` give NumPy's values and the tolerance, and `ok()`
and direct `run()` calls are kept as steps (a direct run keeps its exit code and panic line). Then, as convert.py
does, it runs the cases under nltest, compares every test's outcome, checks that nltest fails every case with its
expected output broken, and only then deletes the Python tests.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

from casefile import section
from convert import ROOT, breakable, broken_copy, junit, remove_functions

PLUGIN = r"""
import json, os
import numpy
import pytest

_out = os.environ["NLTEST_RECORD"]
_calls = {}
_over = json.loads(os.environ["NLTEST_OVERRIDES"])


def fmt(v):
    return repr(float(v))


def want_text(wants):
    text = ""
    for w in wants:
        w = numpy.asarray(w)
        text += str([int(n) for n in w.shape]) + "\n"
        text += "[" + ", ".join(fmt(v) for v in w.astype(numpy.float64).ravel()) + "]\n"
    return text


class NpProxy:
    def __init__(self, steps):
        self._steps = steps

    def __getattr__(self, name):
        return getattr(numpy, name)

    def isclose(self, a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
        p = self._steps[-1]
        p["want"] = want_text([b])
        p["rtol"], p["atol"] = float(rtol), float(atol)
        return numpy.isclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    mod = item.module
    steps = []
    saved = {n: getattr(mod, n) for n in ("results", "check", "ok", "run", "np") if hasattr(mod, n)}
    depth = [0]

    def results(decls, exprs):
        body = decls + "\n" + "\n".join(f"let r{k} = {e}\nprint(r{k}.shape())\nprint(r{k}.to_list())" for k, e in enumerate(exprs))
        steps.append({"kind": "program", "src": mod.main(body), "want": None})
        depth[0] += 1
        try:
            return saved["results"](decls, exprs)
        finally:
            depth[0] -= 1

    def check(decls, cases, rtol):
        r = saved["check"](decls, cases, rtol)
        p = steps[-1]
        p["want"] = want_text([w for _, w in cases])
        p["rtol"] = p["atol"] = float(rtol)
        return r

    def ok(src, out, *a, **k):
        steps.append({"kind": "ok", "src": src, "out": out})
        return saved["ok"](src, out, *a, **k)

    def run(src, *a, **k):
        out, err, code = saved["run"](src, *a, **k)
        if depth[0] == 0:
            if a or set(k) - {"sanitize"}:
                steps.append({"kind": "unsupported"})
            else:
                steps.append({"kind": "asan" if k.get("sanitize") else "run", "src": src, "code": code, "out": out,
                              "panic": next((ln for ln in err.splitlines() if ln.startswith("panic")), "")})
        return out, err, code

    if "results" in saved:
        mod.results = results
    if "check" in saved:
        mod.check = check
    if "ok" in saved:
        mod.ok = ok
    if "run" in saved:
        mod.run = run
    if "np" in saved:
        mod.np = NpProxy(steps)
    try:
        yield
    finally:
        for n, v in saved.items():
            setattr(mod, n, v)
    name = item.nodeid.split("::", 1)[1]
    o = _over.get(name.split("[")[0])
    if o:
        for st in steps:
            if st.get("kind") == "run":
                st["close"] = o
    _calls[item.nodeid] = steps


def pytest_sessionfinish(session):
    with open(_out, "w", encoding="utf-8") as f:
        json.dump(_calls, f)
"""

# Direct runs checked with a tolerance in the test: (expected output, rtol, atol)
OVERRIDES = {
    # abs(float(out) - 1e7 * float32(0.1)) < 1e-3
    "test_large_f32_sum_is_accurate": [repr(1e7 * float.fromhex("0x1.99999ap-4")) + "\n", 0.0, 1e-3],
}


def tol(x: float) -> str:
    return "0" if x == 0 else repr(x)


def case_text(name: str, steps: list) -> list[str]:
    out = [f"=== {name}"]
    for st in steps:
        k = st["kind"]
        if k == "unsupported" or (k == "program" and st["want"] is None):
            raise ValueError("a check this tool cannot write as a case")
        if k == "program":
            for kind in ("run", "asan"):
                out += section(f"src {kind}", st["src"])
                out += ["--- code", "0"]
                out += section(f"out-close {tol(st['rtol'])} {tol(st['atol'])}", st["want"])
                out += ["--- err-not", "ERROR", "runtime error"]
        elif k == "ok":
            out += section("src", st["src"]) + section("out", st["out"])
        else:
            out += section(f"src {k}", st["src"]) + ["--- code", str(st["code"])]
            if "close" in st:
                want, r, a = st["close"]
                out += section(f"out-close {tol(r)} {tol(a)}", want)
            elif st["code"] == 101 and st["panic"]:
                out += ["--- panic", st["panic"]]
            else:
                out += section("out", st["out"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--only", required=True)
    ap.add_argument("--nltest", default=os.path.join(ROOT, "build", "nltest"))
    ap.add_argument("--nlsc", default=os.environ.get("NLSC", ""))
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    src_file = os.path.relpath(os.path.abspath(a.file), ROOT)
    os.chdir(ROOT)
    names = a.only.split(",")
    area = os.path.basename(os.path.dirname(src_file))
    stem = os.path.basename(src_file)[len("test_") : -len(".py")]
    target = os.path.join(ROOT, "tests", "cases", area, stem + ".nlt")
    existing = open(target, encoding="utf-8").read() if os.path.exists(target) else ""
    tmp = tempfile.mkdtemp(prefix="nltest-numpy-")
    with open(os.path.join(tmp, "nltest_numpy.py"), "w") as f:
        f.write(PLUGIN)
    record = os.path.join(tmp, "calls.json")
    env = {
        **os.environ,
        "NLTEST_RECORD": record,
        "NLTEST_OVERRIDES": json.dumps(OVERRIDES),
        "PYTHONPATH": os.pathsep.join([tmp, os.path.join(ROOT, "tests"), os.path.join(ROOT, "src")]),
    }
    t0 = time.time()
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "nltest_numpy", "-p", "no:cacheprovider",
         f"--junitxml={tmp}/pytest.xml", *(f"{src_file}::{n}" for n in names)],
        cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
    )  # fmt: skip
    t_py = time.time() - t0
    if r.returncode not in (0, 1):
        raise SystemExit(f"pytest stopped with exit code {r.returncode}")
    calls = json.load(open(record))
    py = junit(f"{tmp}/pytest.xml")
    texts, left = {}, set()
    for nodeid, steps in calls.items():
        name = nodeid.split("::", 1)[1]
        if py.get(name) != "passed" or not steps:
            print(f"{name}: {py.get(name)} under pytest, or nothing recorded; left in Python")
            left.add(name.split("[")[0])
            continue
        try:
            texts[name] = case_text(name, steps)
        except ValueError as e:
            print(f"{name}: {e}; left in Python")
            left.add(name.split("[")[0])
    head = [existing.rstrip("\n")] if existing else [f"# Moved from {src_file}. Format: tests/runner/README.md."]

    def write(names):
        lines = list(head)
        for n in names:
            lines += texts[n]
        with open(target, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def kept():
        return [n for n in texts if n.split("[")[0] not in left]

    if not kept():
        print("nothing moved")
        return 1
    write(kept())
    rel_target = os.path.relpath(target, ROOT)
    nl_cmd = [a.nltest, "--root", ROOT, "-q", "--junit", f"{tmp}/nltest.xml", *(["--nlsc", a.nlsc] if a.nlsc else [])]
    t0 = time.time()
    subprocess.run([*nl_cmd, rel_target], cwd=ROOT, stdin=subprocess.DEVNULL)
    t_nl = time.time() - t0
    nl = junit(f"{tmp}/nltest.xml")
    for name in kept():
        p, n = py.get(name), nl.get(name, "missing")
        print(f"{name[:70]:70} {p:8} {n}{'' if p == n else '   <- differs, left in Python'}")
        if p != n:
            left.add(name.split("[")[0])
    write(kept())
    broken = os.path.join(tmp, "broken")
    shutil.copytree(os.path.join(ROOT, "tests", "cases"), os.path.join(broken, "tests", "cases"))
    for d in ("lib", "src", "examples"):
        os.symlink(os.path.join(ROOT, d), os.path.join(broken, d))
    bt = os.path.join(broken, rel_target)
    text = open(bt, encoding="utf-8").read()
    open(bt, "w", encoding="utf-8").write(broken_copy(text))
    rb = subprocess.run(
        [a.nltest, "--root", broken, "-q", "--junit", f"{tmp}/broken.xml", *(["--nlsc", a.nlsc] if a.nlsc else []), rel_target],
        cwd=broken, stdin=subprocess.DEVNULL, capture_output=True, text=True,
    )  # fmt: skip
    if not os.path.exists(f"{tmp}/broken.xml"):
        raise SystemExit(
            f"nltest gave no results with the expectations broken:\n{rb.stdout[-2000:]}{rb.stderr[-2000:]}"
        )
    br = junit(f"{tmp}/broken.xml")
    for name in kept():
        if not breakable(texts[name]) or br.get(name) != "failed":
            print(f"{name}: did not fail with its expectations broken; left in Python")
            left.add(name.split("[")[0])
    moved = kept()
    if not moved:
        open(target, "w", encoding="utf-8").write(existing) if existing else os.remove(target)
        print("nothing moved")
        return 1
    write(moved)
    print(f"\n{len(moved)} tests moved to {rel_target}, each with the same outcome under both runners and failing")
    print(f"with its expectations broken; left in Python: {', '.join(sorted(left)) or 'none'}")
    print(f"pytest {t_py:.1f}s (with recording), nltest {t_nl:.1f}s")
    if not a.keep:
        remove_functions(src_file, {n.split("[")[0] for n in moved})
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
