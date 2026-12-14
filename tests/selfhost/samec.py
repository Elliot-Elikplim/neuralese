"""Both compilers, every program: while the test suite runs, each program it compiles with to_c is also compiled by
the self-hosted compiler (compiler/, built once per session), and the test fails unless both give the same C, or the
same error. The same holds for to_js, which every program test also runs (tests/support.py): both compilers must
give the same JavaScript, the same error, or the same reason the JavaScript target cannot run the program. And for
codegen_web.to_web, which the web tests run: both must give the same JavaScript module for the page.

This is what keeps compiler/ from falling behind: a change to the Python compiler that the self-hosted one lacks
fails the first test that compiles a program using it. Port the change (compiler/UPSTREAM.md lists what was ported
from where) rather than turning this off.

Left out: GPU programs, which only the self-hosted compiler builds. A program with a component is compared too: both
compilers check it and give the same error, since a component runs in the browser and has no C version.
NEURALESE_SAMEC=0 turns the check off for a quick local run.
"""

from __future__ import annotations

import os
import re
import threading

import neuralese.compiler as compiler
from neuralese.compiler import selfhost

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
RUNTIME_DIR = os.path.join(ROOT, "src", "neuralese", "runtime")

_lock = threading.Lock()
_nlsc: list = []  # the built compiler's path, once built


class Mismatch(AssertionError):
    pass


def nlsc() -> str:
    """The self-hosted compiler, built with the Python one the first time (kept in the build cache by the hash of
    its sources, and shared with `neuralese build`, see neuralese/compiler/selfhost.py)."""
    from neuralese.compiler import selfhost

    with _lock:
        if not _nlsc:
            _nlsc.append(selfhost.nlsc())
        return _nlsc[0]


def self_hosted(src: str, path, packages=None, cmd: str = "c") -> str:
    """What nlsc prints for the program: its C (or JavaScript, with cmd "js" or "web"), or error<TAB>line<TAB>col<TAB>message
    (or unsupported<TAB>line<TAB>message<TAB>text)."""
    nlsc()
    r = selfhost.run_nlsc([cmd, "{src}", path or "-"], src, packages, capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0:
        raise Mismatch(f"the self-hosted compiler failed on this program:\n{r.stdout}{r.stderr}")
    return r.stdout[:-1] if r.stdout.endswith("\n") else r.stdout


def compare(src: str, path, want: str, packages=None, cmd: str = "c") -> None:
    got = self_hosted(src, path, packages, cmd)
    if got == want:
        return
    wl, gl = want.splitlines(), got.splitlines()
    k = next((i for i, (x, y) in enumerate(zip(wl, gl)) if x != y), min(len(wl), len(gl)))
    raise Mismatch(
        "the Python compiler and the self-hosted one (compiler/) disagree on this program; port the change to "
        f"compiler/ (see compiler/UPSTREAM.md)\n  line {k + 1}\n"
        f"  python: {wl[k] if k < len(wl) else '(end)'}\n"
        f"  nlsc:   {gl[k] if k < len(gl) else '(end)'}"
    )


# GPU programs (decision 0012) are built by the self-hosted compiler only: the Python one has no GPU back end.
# std.kplan is std.gpu's kernels (decision 0025).
GPU = re.compile(r"^\s*@kernel\b|^import std\.(gpu|kplan)\b|\.to\(\"(cpu|cuda)", re.M)


def left_out(src: str, packages) -> bool:
    """Programs the Python compiler is not compared on: those for the GPU, which the Python compiler does not
    build."""
    return bool(GPU.search(src))


def install() -> None:
    if os.environ.get("NEURALESE_SAMEC") == "0" or getattr(compiler, "_samec", False):
        return
    real = compiler.to_c

    def to_c(src, path=None, packages=None):
        if left_out(src, packages):
            return real(src, path, packages)
        try:
            out = real(src, path, packages)
        except compiler.SyntaxErr as e:
            compare(src, path, f"error\t{e.line}\t{e.col}\t{e}", packages)
            raise
        except compiler.TypeErr as e:
            compare(src, path, f"error\t{e.line}\t0\t{e}", packages)
            raise
        compare(src, path, out, packages)
        return out

    def checked(real, cmd):
        """real (to_js or to_web) with nlsc's output for the same program compared to it."""

        def wrapped(src, path=None, packages=None, *rest, **kw):
            if left_out(src, packages) or rest or kw:  # a web page root other than App: nlsc web takes App only
                return real(src, path, packages, *rest, **kw)
            try:
                out = real(src, path, packages)
            except compiler.SyntaxErr as e:
                compare(src, path, f"error\t{e.line}\t{e.col}\t{e}", packages, cmd)
                raise
            except compiler.TypeErr as e:
                compare(src, path, f"error\t{e.line}\t0\t{e}", packages, cmd)
                raise
            except compiler.Unsupported as e:
                compare(src, path, f"unsupported\t{e.line}\t{e.msg}\t{e}", packages, cmd)
                raise
            compare(src, path, out, packages, cmd)
            return out

        return wrapped

    from neuralese.compiler import codegen_web

    compiler.to_c = to_c
    compiler.to_js = checked(compiler.to_js, "js")
    codegen_web.to_web = checked(codegen_web.to_web, "web")
    compiler._samec = True
