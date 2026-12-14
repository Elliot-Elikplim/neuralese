"""Helpers for the compiler tests: build a program, run it, and compare its output.

`ok` runs every program twice, once optimised and once under AddressSanitizer, UndefinedBehaviorSanitizer and
LeakSanitizer, so each output test is also a memory-safety test.
"""

import os
import shutil
import subprocess

import neuralese.compiler as compiler
from neuralese.compiler import build
from neuralese.compiler.codegen_js import Unsupported

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
EX = os.path.join(ROOT, "examples")


def clean_environ() -> dict:
    """The environment without the runtime's own settings (NLS_*) and the stand-in drivers' (FAKE_*). A test that runs
    a program against tests/gpu's fakes starts from this, so a variable a developer set for real work, such as
    NLS_CUDA_LIBS pointing at a real cuBLAS or NLS_CUBLAS=off, cannot change what the test sees."""
    return {k: v for k, v in os.environ.items() if not k.startswith(("NLS_", "FAKE_"))}


ENV = {**os.environ, "ASAN_OPTIONS": "detect_leaks=1:abort_on_error=0", "UBSAN_OPTIONS": "halt_on_error=1"}
# Node.js for the JavaScript back end: every program test also runs there and must print the same output.
# NEURALESE_NODE names the node binary; NEURALESE_NODE=0 turns the JavaScript runs off.
NODE = os.environ.get("NEURALESE_NODE") or shutil.which("node")
if NODE == "0":
    NODE = None
JS_DIR = os.path.join(os.environ.get("NEURALESE_CACHE", "/tmp/neuralese-cache"), "js")


def run(src, stdin="", sanitize=False, path=None, args=(), env=None):
    """Build and run `src` with command-line `args` and extra environment variables `env`; returns (stdout, stderr,
    exit code)."""
    exe = build(src, sanitize=sanitize, path=path)
    r = subprocess.run(
        [exe, *args], input=stdin, capture_output=True, text=True, env={**ENV, **(env or {})}, timeout=60
    )
    if not sanitize:
        same_on_js(src, (r.stdout, r.stderr, r.returncode), stdin, path, args, env)
    return r.stdout, r.stderr, r.returncode


def panic_line(err):
    """The "panic at ..." line of a program's stderr, or None."""
    return next((ln for ln in err.splitlines() if ln.startswith("panic at ")), None)


def same_on_js(src, native, stdin="", path=None, args=(), env=None):
    """The JavaScript build prints the same stdout, exits with the same code and panics with the same message."""
    res = run_js(src, stdin, path, args, env)
    if res is None:
        return
    out, err, code = native
    jout, jerr, jcode = res
    assert jcode == code, f"JavaScript build: exit {jcode}, native {code}\n{jerr}"
    assert jout == out, "JavaScript build: different output"
    assert panic_line(jerr) == panic_line(err), f"JavaScript build: {panic_line(jerr)!r} vs {panic_line(err)!r}"


def run_js(src, stdin="", path=None, args=(), env=None):
    """Compile `src` to JavaScript and run it on Node; returns (stdout, stderr, exit code), or None when there is no
    Node or the program uses something the JavaScript target does not have (codegen_js.Unsupported)."""
    if not NODE:
        return None
    try:
        js = compiler.to_js(src, path)  # looked up here: tests/selfhost/samec.py wraps it
    except Unsupported:
        return None
    import hashlib

    os.makedirs(JS_DIR, exist_ok=True)
    f = os.path.join(JS_DIR, hashlib.sha256(js.encode()).hexdigest()[:16] + ".js")
    if os.path.exists(f):
        os.utime(f)  # mark the hit, as build() does
    else:
        with open(f + f".{os.getpid()}.tmp", "w", encoding="utf-8") as h:
            h.write(js)
        os.replace(f + f".{os.getpid()}.tmp", f)
    r = subprocess.run(
        [NODE, "--stack-size=4000", f, *args],
        input=stdin.encode("utf-8"),
        capture_output=True,
        env={**ENV, **(env or {})},
        timeout=60,
    )
    return r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace"), r.returncode


def ok(src, expected, stdin="", path=None):
    """Same output from the optimised build, the sanitized build and the JavaScript build, and no memory errors."""
    for san in (False, True):
        out, err, code = run(src, stdin, san, path)
        assert code == 0, f"exit {code}\n{err}"
        assert out == expected, f"sanitize={san}"
        assert "ERROR" not in err and "runtime error" not in err, err
    res = run_js(src, stdin, path)
    if res is not None:
        out, err, code = res
        assert code == 0, f"JavaScript build: exit {code}\n{err}"
        assert out == expected, "JavaScript build"


def main(body, extra=""):
    """Wrap statements in `fn main()`, with optional declarations before it."""
    return f"{extra}\nfn main() {{\n{body}\n}}\n"


def tsan(src, expected, stdin=""):
    """Same output under ThreadSanitizer, with no data race reported: for programs that use threads."""
    out, err, code = run(src, stdin, "thread")
    assert code == 0, f"exit {code}\n{err}"
    assert out == expected
    assert "ThreadSanitizer" not in err, err
