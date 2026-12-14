"""Move pytest tests to nltest case files, one test file at a time, and prove the move kept every outcome.

    python tests/runner/convert.py tests/compiler/test_basics.py [--nltest build/nltest] [--keep]

This is migration tooling (docs/decisions/0022-test-runner.md): it is deleted once every test has moved. For the
given file it

1. picks the test functions it can move: those whose body only builds programs and calls ok() (no assert, no run(),
   no fixtures), so that the program, its input and its expected output are the whole test;
2. runs them under pytest with ok() recorded, and writes each one as a case in tests/cases/<area>/<name>.nlt with the
   same name (parametrized ones keep their [id]);
3. runs the new cases under nltest and compares the outcome of every test with pytest's: passed, failed, skipped;
4. checks that nltest catches a broken expectation: a copy of the case file with every expected output changed must
   fail every case;
5. removes the moved functions from the Python file (the whole file when nothing is left), unless --keep.

Prints the per-test comparison and the time each runner took. Exits 1 when any outcome differs.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

from casefile import escape, section  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))

# Calls a movable test may make besides the recorded ones: building strings and lists only.
PURE = {
    "main", "str", "range", "len", "join", "format", "enumerate", "zip", "repr", "int", "float", "list", "dict",
    "sorted", "replace", "upper", "lower", "strip", "split", "items", "keys", "values", "append", "extend", "map",
    "min", "max", "sum", "any", "all", "chr", "ord", "hex", "dedent", "abs", "rstrip", "lstrip", "tuple", "reversed",
    "escape", "panic_line", "write_text", "mkdir", "splitlines",
}  # fmt: skip
RECORDED = {"ok", "run", "tsan", "to_c", "raises"}
# tests/gpu's fixtures for the stand-in driver and cuBLAS: a test taking them runs its programs against the fakes, which
# nltest builds itself (fake: in the case's headers).
GPU_FIXTURES = {"fake", "fake_blas"}


def parametrized(fn: ast.FunctionDef) -> set:
    """The argument names that @pytest.mark.parametrize gives the function."""
    names = set()
    for d in fn.decorator_list:
        if isinstance(d, ast.Call) and getattr(d.func, "attr", "") == "parametrize" and d.args:
            first = d.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                names |= {x.strip() for x in first.value.split(",")}
    return names


def call_name(c: ast.Call) -> str:
    f = c.func
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else "?"


def run_names(fn: ast.FunctionDef) -> set:
    """Names bound by `a, b, c = run(...)`."""
    names = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and call_name(n.value) == "run":
            t = n.targets[0]
            if len(n.targets) == 1 and isinstance(t, ast.Tuple) and len(t.elts) == 3:
                names |= {e.id for e in t.elts if isinstance(e, ast.Name)}
    return names


def specs(test: ast.expr, names: set):
    """The checks an assert makes, as (kind, variable, value expression), or None when it says something nltest
    cannot check."""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        out = []
        for v in test.values:
            s = specs(v, names)
            if s is None:
                return None
            out += s
        return out
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        return None
    left, op, right = test.left, test.ops[0], test.comparators[0]
    if isinstance(op, ast.Eq):
        if isinstance(left, ast.Tuple) and isinstance(right, ast.Tuple) and len(left.elts) == len(right.elts):
            out = []
            for x, y in zip(left.elts, right.elts):
                s = specs(ast.Compare(left=x, ops=[ast.Eq()], comparators=[y]), names)
                if s is None:
                    return None
                out += s
            return out
        if isinstance(left, ast.Name) and left.id in names and not uses(right, names):
            return [("eq", left.id, right)]
        var = split_lines_of(left, names)
        if var is not None and isinstance(right, (ast.List, ast.BinOp)) and not uses(right, names):
            # out.splitlines() == [...] (or lines(out)): the program printed exactly those lines, each ending in a
            # newline; recorded as the whole output, which the outcome comparison then checks
            joined = ast.Call(ast.Attribute(ast.Constant("\n"), "join", ast.Load()), [right], [])
            return [("eq", var, ast.BinOp(joined, ast.Add(), ast.Constant("\n")))]
        if (
            isinstance(left, ast.Call)
            and call_name(left) == "panic_line"
            and len(left.args) == 1
            and isinstance(left.args[0], ast.Name)
            and left.args[0].id in names
            and not uses(right, names)
        ):
            return [("panic", left.args[0].id, right)]
        return None
    if isinstance(op, (ast.In, ast.NotIn)) and isinstance(right, ast.Name) and right.id in names:
        if uses(left, names):
            return None
        return [("has" if isinstance(op, ast.In) else "not", right.id, left)]
    return None


def split_lines_of(e: ast.expr, names: set):
    """The name in out.splitlines() or lines(out), when it is one run() gave."""
    if not isinstance(e, ast.Call) or e.keywords:
        return None
    if isinstance(e.func, ast.Attribute) and e.func.attr == "splitlines" and not e.args:
        v = e.func.value
    elif isinstance(e.func, ast.Name) and e.func.id == "lines" and len(e.args) == 1:
        v = e.args[0]
    else:
        return None
    return v.id if isinstance(v, ast.Name) and v.id in names else None


def uses(e: ast.expr, names: set) -> bool:
    return any(isinstance(n, ast.Name) and n.id in names for n in ast.walk(e))


def raises_spec(w: ast.With):
    """(exception expression, match expression or None, whether match came from re.escape, the to_c call)."""
    if len(w.items) != 1 or len(w.body) != 1:
        return None
    ce = w.items[0].context_expr
    if not (isinstance(ce, ast.Call) and call_name(ce) == "raises" and ce.args):
        return None
    body = w.body[0]
    if not (isinstance(body, ast.Expr) and isinstance(body.value, ast.Call) and call_name(body.value) == "to_c"):
        return None
    match, escaped = None, False
    for k in ce.keywords:
        if k.arg != "match":
            return None
        match = k.value
        if isinstance(match, ast.Call) and call_name(match) == "escape" and len(match.args) == 1:
            match, escaped = match.args[0], True
    return ce.args[0], match, escaped, body.value


def helpers(tree: ast.Module) -> set:
    """Module-level functions that only pass their arguments on to recorded calls (like both() calling ok() and
    tsan()): their calls are recorded where they happen, so a test may call them."""
    found = set()
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or fn.name.startswith("test_") or fn.decorator_list:
            continue
        good, records = True, False
        for n in (m for stmt in fn.body for m in ast.walk(stmt)):
            if isinstance(n, (ast.Assert, ast.With, ast.Try, ast.Raise, ast.Return, ast.Lambda, ast.Global)):
                good = False
            if isinstance(n, ast.Call):
                name = call_name(n)
                if name in ("ok", "tsan"):
                    records = True
                elif name not in PURE:
                    good = False
        if good and records:
            found.add(fn.name)
    return found


def pure_helpers(tree: ast.Module) -> set:
    """Module-level functions that only build a value from their arguments (like prog() wrapping a program's body):
    a test may call them, as it calls str.replace."""
    found = set()
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or fn.name.startswith("test_") or fn.decorator_list:
            continue
        body = [st for st in fn.body if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant))]
        if len(body) != 1 or not isinstance(body[0], ast.Return) or body[0].value is None:
            continue
        if all(call_name(c) in PURE for c in ast.walk(body[0].value) if isinstance(c, ast.Call)):
            found.add(fn.name)
    return found


def movable(fn: ast.FunctionDef, helper_names: set = frozenset()) -> bool:
    if (
        not fn.name.startswith("test_")
        or not {x.arg for x in fn.args.args} <= parametrized(fn) | {"tmp_path"} | GPU_FIXTURES
    ):
        return False
    if any(not (isinstance(d, ast.Call) and getattr(d.func, "attr", "") == "parametrize") for d in fn.decorator_list):
        return False  # skip marks and other decorators change the outcome
    names = run_names(fn)
    recorded = False
    unpacked = {
        id(n.value)
        for n in ast.walk(fn)
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Call)
        and call_name(n.value) == "run"
        and len(n.targets) == 1
        and isinstance(n.targets[0], ast.Tuple)
        and len(n.targets[0].elts) == 3
        and all(isinstance(e, ast.Name) for e in n.targets[0].elts)
    }
    for stmt in fn.body:
        for n in ast.walk(stmt):
            if isinstance(n, (ast.Try, ast.Raise, ast.Global, ast.Nonlocal, ast.Lambda, ast.Return, ast.Yield)):
                return False
            if isinstance(n, ast.With) and raises_spec(n) is None:
                return False
            if isinstance(n, ast.Assert) and specs(n.test, names) is None:
                return False
            if isinstance(n, ast.Call):
                name = call_name(n)
                if name == "run" and id(n) not in unpacked:
                    return False  # run() whose result is not unpacked into three names
                if name in RECORDED or name in helper_names:
                    recorded = True
                elif name not in PURE:
                    return False
    return recorded


def plan(path: str) -> list[str]:
    tree = ast.parse(open(path, encoding="utf-8").read())
    h = helpers(tree) | pure_helpers(tree)
    return [fn.name for fn in tree.body if isinstance(fn, ast.FunctionDef) and movable(fn, h)]


class Instrument(ast.NodeTransformer):
    """Adds a recording call before each run() assignment, assert and pytest.raises block; the original statement
    still runs, so the test passes or fails exactly as before."""

    def __init__(self, names):
        self.names = names

    def visit_Assign(self, n):
        if isinstance(n.value, ast.Call) and call_name(n.value) == "run":
            t = n.targets[0]
            call = n.value
            n.value = ast.Call(
                func=ast.Name("_nl_run", ast.Load()),
                args=[ast.Tuple([ast.Constant(e.id) for e in t.elts], ast.Load()), *call.args],
                keywords=call.keywords,
            )
        return n

    def visit_Assert(self, n):
        out = []
        for kind, var, value in specs(n.test, self.names):
            out.append(
                ast.Expr(
                    ast.Call(ast.Name("_nl_expect", ast.Load()), [ast.Constant(kind), ast.Constant(var), value], [])
                )
            )
        return [*out, n]

    def visit_With(self, n):
        exc, match, escaped, call = raises_spec(n)
        args = [exc, match if match is not None else ast.Constant(None), ast.Constant(escaped), *call.args]
        rec = ast.Expr(ast.Call(ast.Name("_nl_error", ast.Load()), args, call.keywords))
        return [rec, n]


def instrumented(src_file: str, name: str):
    tree = ast.parse(open(src_file, encoding="utf-8").read())
    fn = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name)
    new = Instrument(run_names(fn)).visit(fn)
    new.decorator_list = []
    mod = ast.Module([new], [])
    ast.fix_missing_locations(mod)
    return compile(mod, src_file, "exec")


RECORDER = """
import json, os, re, inspect
import pytest

import support
from neuralese.compiler import SyntaxErr, TypeErr
from runner_convert import instrumented

_out = os.environ["NLTEST_RECORD"]
_names = set(json.loads(os.environ["NLTEST_NAMES"]))
_calls = {}


def _step(kind, src, stdin="", path=None, args=(), env=None):
    return {"kind": kind, "src": src, "stdin": stdin, "path": path, "args": [str(a) for a in args],
            "env": {str(k): str(v) for k, v in (env or {}).items()}, "names": [], "expect": [], "files": {}, "dirs": []}


def _snapshot(tmp):
    # every folder and file under tmp: name -> None for a folder, the text for a file ("<not text>" when it is not
    # text or is a link)
    out = {}
    if tmp is None:
        return out
    for dirpath, dirnames, filenames in os.walk(tmp):
        for d in dirnames:
            p = os.path.join(dirpath, d)
            out[os.path.relpath(p, tmp)] = "<not text>" if os.path.islink(p) else None
        for f in filenames:
            p = os.path.join(dirpath, f)
            try:
                out[os.path.relpath(p, tmp)] = "<not text>" if os.path.islink(p) else open(p, encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                out[os.path.relpath(p, tmp)] = "<not text>"
    return out


def _work(x, tmp):
    # x with the test's tmp_path written as $WORK, in every string inside it
    if isinstance(x, str):
        return x.replace(tmp, "$WORK")
    if isinstance(x, list):
        return [_work(v, tmp) for v in x]
    if isinstance(x, dict):
        return {_work(k, tmp): _work(v, tmp) for k, v in x.items()}
    return x


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    mod = item.module
    steps = _calls.setdefault(item.nodeid, [])
    tmp = item.funcargs.get("tmp_path")
    tmp_root = os.path.dirname(os.path.dirname(str(tmp))) if tmp is not None else None
    state = [{}]

    def setup(s):
        # the files and folders the test made since the last program ran: made again before this step
        now = _snapshot(tmp)
        for k, v in now.items():
            if k not in state[0] or state[0][k] != v:
                if v is None:
                    s["dirs"].append(k)
                elif v == "<not text>":
                    s["kind"] = "unsupported"
                else:
                    s["files"][k] = v
        if any(k not in now for k in state[0]):
            s["kind"] = "unsupported"  # the test removed something

    def after():
        state[0] = _snapshot(tmp)

    saved = {k: mod.__dict__.get(k) for k in ("ok", "tsan", "_nl_run", "_nl_expect", "_nl_error")}
    real_ok, real_tsan = mod.__dict__.get("ok"), mod.__dict__.get("tsan")

    def ok(src, expected, stdin="", path=None):
        s = _step("ok", src, stdin, path)
        s["out"] = expected
        setup(s)
        steps.append(s)
        try:
            return real_ok(src, expected, stdin, path)
        finally:
            after()

    def tsan(src, expected, stdin=""):
        s = _step("tsan", src, stdin)
        s["out"] = expected
        setup(s)
        steps.append(s)
        try:
            return real_tsan(src, expected, stdin)
        finally:
            after()

    def _nl_run(names, *a, **kw):
        own = inspect.signature(mod.run)
        if "fake_dir" in own.parameters or "sanitize" not in own.parameters:
            s = _gpu_step(own, a, kw)
        else:
            b = inspect.signature(support.run).bind(*a, **kw)
            b.apply_defaults()
            v = b.arguments
            san = v["sanitize"]
            kind = {False: "run", True: "asan"}.get(san, "unsupported")
            s = _step(kind, v["src"], v["stdin"], v["path"], v["args"], v["env"])
        s["names"] = list(names)
        setup(s)
        steps.append(s)
        try:
            return mod.run(*a, **kw)
        finally:
            after()

    def _gpu_step(own, a, kw):
        # tests/gpu's run(src, fake_dir, path=None, **env), test_device's run(src, path=None, **env) and the plain
        # run(src, **env): the program, where it is compiled, its environment, and what it runs against
        b = own.bind(*a, **kw)
        b.apply_defaults()
        v = dict(b.arguments)
        env = {}
        for p in own.parameters.values():
            if p.kind == p.VAR_KEYWORD:
                env = dict(v.get(p.name, {}))
        s = _step("run", v["src"], "", v.get("path"), (), env)
        if "fake_dir" in own.parameters:
            if v["fake_dir"] != item.funcargs.get("fake"):
                s["kind"] = "unsupported"
            s["fake"] = ["cuda"]
            blas = item.funcargs.get("fake_blas")
            if blas is not None and env.get("NLS_CUDA_LIBS") == blas:
                del env["NLS_CUDA_LIBS"]
                s["fake"].append("cublas")
            if any(str(x).startswith(str(tmp_root)) for x in env.values() if tmp_root):
                s["kind"] = "unsupported"
        elif mod.__name__.endswith("test_device"):
            s["needs"] = ["gpu"]
        s["env"] = {str(k): str(x) for k, x in env.items()}
        return s

    def _nl_expect(kind, var, value):
        last = next((s for s in reversed(steps) if s["names"]), None)
        if last is None or var not in last["names"]:
            steps.append(_step("unsupported", ""))
            return
        role = ("out", "err", "code")[last["names"].index(var)]
        last["expect"].append([kind, role, value])

    def _nl_error(exc, match, escaped, src, path=None, *rest):
        if rest:
            steps.append(_step("unsupported", ""))
            return
        classes = exc if isinstance(exc, tuple) else (exc,)
        cls = "" if set(classes) == {SyntaxErr, TypeErr} else "type" if classes == (TypeErr,) else "syntax" if classes == (SyntaxErr,) else None
        if cls is None or (match is not None and not escaped and re.escape(match) != match):
            steps.append(_step("unsupported", ""))
            return
        s = _step("error", src, "", path)
        s["error"] = match or ""
        s["class"] = cls
        setup(s)
        steps.append(s)
        after()

    for k, v in {"ok": ok, "tsan": tsan, "_nl_run": _nl_run, "_nl_expect": _nl_expect, "_nl_error": _nl_error}.items():
        mod.__dict__[k] = v
    fn_name = item.originalname or item.name
    if fn_name in _names:
        ns = {}
        exec(instrumented(mod.__file__, fn_name), mod.__dict__, ns)
        item.obj = ns[fn_name]
    try:
        yield
    finally:
        if tmp is not None:
            steps[:] = _work(steps, str(tmp))
        for k, v in saved.items():
            if v is None:
                mod.__dict__.pop(k, None)
            else:
                mod.__dict__[k] = v


def pytest_sessionfinish(session):
    with open(_out, "w", encoding="utf-8") as f:
        json.dump(_calls, f, default=repr)
"""


def rel_path(p: str | None) -> str | None:
    if p is None:
        return None
    a = os.path.normpath(os.path.abspath(p))
    if not a.startswith(ROOT + os.sep):
        raise ValueError(f"a program compiled at {p}, outside the repository")
    return os.path.relpath(a, ROOT)


class Unmovable(Exception):
    pass


def case_text(name: str, steps: list[dict]) -> list[str]:
    """The case for a recorded test; Unmovable when a step is something nltest does not check the same way."""
    out = [f"=== {name}"]
    needs = sorted({n for st in steps for n in st.get("needs", [])})
    fakes = [f for f in ("cuda", "cublas", "nccl") if any(f in st.get("fake", []) for st in steps)]
    if any("fake" in st for st in steps) and not all("fake" in st for st in steps):
        raise Unmovable("some programs run against the stand-in driver and some do not")
    if needs:
        out.append("needs: " + " ".join(needs))
    if fakes:
        out.append("fake: " + " ".join(fakes))
    for st in steps:
        kind = st["kind"]
        if kind == "unsupported":
            raise Unmovable("a check nltest cannot make the same way")
        at = st["path"] if st["path"] and st["path"].startswith("$WORK/") else rel_path(st["path"])
        if at and (" " in at or "\t" in at):
            raise Unmovable(f"a space in the path {at}")
        head = "src" + ("" if kind == "ok" else f" {kind}") + (f" at={at}" if at else "")
        out += section(head, st["src"])
        for d in st["dirs"]:
            out.append(f"--- dir {d}")
        for name, text in st["files"].items():
            if " " in name:
                raise Unmovable(f"a space in the file name {name}")
            out += section(f"file {name}", text)
        if st["stdin"]:
            out += section("stdin", st["stdin"])
        if st["args"]:
            if any("\n" in a for a in st["args"]):
                raise Unmovable("a line break in an argument")
            out += ["--- args", *escape("".join(a + "\n" for a in st["args"]))[0]]
        if st["env"]:
            if any("\n" in k + v or "=" in k for k, v in st["env"].items()):
                raise Unmovable("an environment variable nltest cannot write")
            out += ["--- env", *escape("".join(f"{k}={v}\n" for k, v in st["env"].items()))[0]]
        if kind in ("ok", "tsan"):
            out += section("out", st["out"])
        elif kind == "error":
            cls = st["class"]
            if "\n" in st["error"]:
                raise Unmovable("a line break in an expected error")
            out += [f"--- error{' ' + cls if cls else ''}", *escape(st["error"] + "\n")[0]]
        else:
            secs = {}
            for k, role, value in st["expect"]:
                if k == "has" and isinstance(value, str) and value.rstrip(" ") != value and value.strip():
                    # "panic at line 3: " in err: a contained text keeps its meaning without the spaces at its end,
                    # which a case file cannot keep (editors drop them)
                    value = value.rstrip(" ")
                if k == "eq" and role == "code" and isinstance(value, int) and not isinstance(value, bool):
                    if secs.get("code", [value])[0] != value:
                        raise Unmovable("two different exit codes")
                    secs["code"] = [value]
                elif k == "eq" and role == "out" and isinstance(value, str):
                    if "out" in secs and secs["out"][0] != value:
                        raise Unmovable("two different outputs")
                    secs["out"] = [value]
                elif k == "panic" and role == "err" and isinstance(value, str) and "\n" not in value and value:
                    secs["panic"] = [value]
                elif (
                    k in ("has", "not")
                    and role in ("out", "err")
                    and isinstance(value, str)
                    and value.strip() == value
                    and value
                    and "\n" not in value
                ):
                    secs.setdefault(f"{role}-{k}", []).append(value)
                else:
                    raise Unmovable(f"assert {k} on {role} with {value!r}")
            for sec in ("out", "code", "panic", "out-has", "out-not", "err-has", "err-not"):
                if sec not in secs:
                    continue
                if sec == "out":
                    out += section("out", secs["out"][0])
                elif sec == "code":
                    out += ["--- code", str(secs["code"][0])]
                else:
                    out += [f"--- {sec}", *(escape(v + "\n")[0][0] for v in dict.fromkeys(secs[sec]))]
    return out


def broken_copy(text: str) -> str:
    """The case file with every expectation it can break broken: a line added to each expected output, the exit code
    and the expected panic, error and contained texts changed."""
    lines = text.split("\n")
    out, sec, first = [], None, False
    for ln in lines:
        if ln.startswith(("=== ", "--- ")):
            sec = ln[4:].split()[0] if ln.startswith("--- ") else None
            out.append(ln)
            first = True
            if sec in ("out", "out-close"):
                out.append("nltest: a line no program prints")
            continue
        if sec == "code" and first:
            ln = str(int(ln) + 1000)
        elif sec in ("panic", "error") and first:
            ln = ln + " (nltest: changed)"
        elif sec in ("out-has", "err-has"):
            ln = ln + " (nltest: changed)"
        first = False
        out.append(ln)
    return "\n".join(out)


def breakable(case_lines: list[str]) -> bool:
    return any(
        ln.split()[1] in ("out", "out-close", "code", "panic", "error", "out-has", "err-has")
        for ln in case_lines
        if ln.startswith("--- ")
    )


def junit(path: str) -> dict:
    r = {}
    for tc in ET.parse(path).getroot().iter("testcase"):
        if tc.find("failure") is not None or tc.find("error") is not None:
            s = "failed"
        elif tc.find("skipped") is not None:
            s = "skipped"
        else:
            s = "passed"
        r[tc.get("name")] = s
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--nltest", default=os.path.join(ROOT, "build", "nltest"))
    ap.add_argument("--nlsc", default=os.environ.get("NLSC", ""))
    ap.add_argument("--keep", action="store_true", help="leave the Python tests in place")
    ap.add_argument("--only", help="a comma-separated list of function names to move")
    a = ap.parse_args()
    src_file = os.path.relpath(os.path.abspath(a.file), ROOT)
    names = plan(src_file)
    if a.only:
        want = set(a.only.split(","))
        names = [n for n in names if n in want]
    if not names:
        print(f"{src_file}: nothing to move")
        return 0
    area = os.path.basename(os.path.dirname(src_file))
    stem = os.path.basename(src_file)[len("test_") : -len(".py")]
    target = os.path.join(ROOT, "tests", "cases", area, stem + ".nlt")
    existing = ""
    if os.path.exists(target):
        existing = open(target, encoding="utf-8").read()
    tmp = tempfile.mkdtemp(prefix="nltest-convert-")
    with open(os.path.join(tmp, "nltest_recorder.py"), "w") as f:
        f.write(RECORDER)
    shutil.copy(os.path.abspath(__file__), os.path.join(tmp, "runner_convert.py"))
    shutil.copy(os.path.join(HERE, "casefile.py"), os.path.join(tmp, "casefile.py"))
    record = os.path.join(tmp, "calls.json")
    ids = [f"{src_file}::{n}" for n in names]
    env = {
        **os.environ,
        "NLTEST_RECORD": record,
        "NLTEST_NAMES": json.dumps(names),
        "PYTHONPATH": os.pathsep.join(
            [tmp, os.path.join(ROOT, "tests"), os.path.join(ROOT, "src"), os.environ.get("PYTHONPATH", "")]
        ),
    }
    t0 = time.time()
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "nltest_recorder", "-p", "no:cacheprovider",
         f"--junitxml={tmp}/pytest.xml", *ids],
        cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
    )  # fmt: skip
    t_pytest = time.time() - t0
    if r.returncode not in (0, 1):
        raise SystemExit(f"pytest stopped with exit code {r.returncode}")
    calls = json.load(open(record))
    py = junit(f"{tmp}/pytest.xml")
    lines = [existing.rstrip("\n")] if existing else [f"# Moved from {src_file}. Format: tests/runner/README.md."]
    texts, unbreakable, left = {}, [], set()
    for nodeid, cs in calls.items():
        name = nodeid.split("::", 1)[1]
        if not cs or py.get(name) != "passed":
            print(f"{name}: {'compiled nothing' if not cs else py.get(name, 'did not run')}; left in Python")
            left.add(name.split("[")[0])
            continue
        try:
            texts[name] = case_text(name, cs)
            if sum(len(ln) + 1 for ln in texts[name]) > 64 * 1024:
                raise Unmovable("over 64 KB as a case (its data is made by code)")
        except Unmovable as e:
            print(f"{name}: {e}; left in Python")
            left.add(name.split("[")[0])
    # a parametrized function moves only as a whole
    moved = [m for m in texts if m.split("[")[0] not in left]
    if not moved:
        print(f"{src_file}: nothing moved")
        return 0
    for name in moved:
        lines += texts[name]
        if not breakable(texts[name]):
            unbreakable.append(name)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    nl_cmd = [a.nltest, "--root", ROOT, "-q", "--junit", f"{tmp}/nltest.xml"]
    if a.nlsc:
        nl_cmd += ["--nlsc", a.nlsc]
    rel_target = os.path.relpath(target, ROOT)
    t0 = time.time()
    subprocess.run([*nl_cmd, rel_target], cwd=ROOT, stdin=subprocess.DEVNULL)
    t_nl = time.time() - t0
    nl = junit(f"{tmp}/nltest.xml")
    differ = 0
    print(f"\n{'test':70} pytest   nltest")
    for name in moved:
        p, n = py.get(name, "missing"), nl.get(name, "missing")
        mark = "" if p == n else "   <- differs"
        differ += p != n
        print(f"{name[:70]:70} {p:8} {n}{mark}")
    # A broken expectation must fail: change the last line of every expected output.
    broken = os.path.join(tmp, "broken")
    shutil.copytree(os.path.join(ROOT, "tests", "cases"), os.path.join(broken, "tests", "cases"))
    for d in ("lib", "src", "examples", "tests/gpu"):
        os.symlink(os.path.join(ROOT, d), os.path.join(broken, d))
    bt = os.path.join(broken, rel_target)
    text = open(bt, encoding="utf-8").read()
    open(bt, "w", encoding="utf-8").write(broken_copy(text))
    subprocess.run(
        [a.nltest, "--root", broken, "-q", "--junit", f"{tmp}/broken.xml", *(["--nlsc", a.nlsc] if a.nlsc else []), rel_target],
        cwd=broken, stdin=subprocess.DEVNULL, capture_output=True,
    )  # fmt: skip
    br = junit(f"{tmp}/broken.xml")
    can = [n for n in moved if n not in unbreakable]
    caught = sum(1 for name in can if br.get(name) == "failed")
    print(f"\n{len(moved)} tests moved to {rel_target}; outcomes differ for {differ}")
    print(f"with every expectation broken, nltest failed {caught} of {len(can)}")
    if unbreakable:
        print(f"no expectation to break (they check only that the program builds and runs): {', '.join(unbreakable)}")
    print(f"pytest {t_pytest:.1f}s (with recording), nltest {t_nl:.1f}s")
    if differ or caught != len(can):
        if existing:
            open(target, "w", encoding="utf-8").write(existing)
        else:
            os.remove(target)
        return 1
    if not a.keep:
        remove_functions(src_file, {n.split("[")[0] for n in moved})
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


def remove_functions(path: str, names: set) -> None:
    text = open(path, encoding="utf-8").read()
    tree = ast.parse(text)
    lines = text.split("\n")
    cut = []
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.name in names:
            start = min([fn.lineno, *(d.lineno for d in fn.decorator_list)]) - 1
            cut.append((start, fn.end_lineno))
    for s, e in sorted(cut, reverse=True):
        del lines[s:e]
    lines = drop_unused(lines, loaded(tree))
    rest = ast.parse("\n".join(lines))
    if not any(isinstance(n, ast.FunctionDef) and n.name.startswith("test_") for n in rest.body):
        os.remove(path)
        print(f"removed {path}: every test moved")
        return
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    subprocess.run(["ruff", "check", "--fix", "--select", "F401,F811,I001", "-q", path], cwd=ROOT)
    subprocess.run(["ruff", "format", "-q", path], cwd=ROOT)


def loaded(tree) -> set:
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def drop_unused(lines: list[str], before: set) -> list[str]:
    """Remove module-level constants and helper functions that the moved tests were the only users of."""
    lines = list(lines)
    while True:
        tree = ast.parse("\n".join(lines))
        now = loaded(tree)
        gone = None
        for n in tree.body:
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                name = n.targets[0].id
            elif isinstance(n, ast.FunctionDef) and not n.name.startswith("test_"):
                name = n.name
            else:
                continue
            if name in before and name not in now:
                start = min([n.lineno, *(d.lineno for d in getattr(n, "decorator_list", []))]) - 1
                gone = (start, n.end_lineno)
                break
        if gone is None:
            return lines
        del lines[gone[0] : gone[1]]


if __name__ == "__main__":
    sys.exit(main())
