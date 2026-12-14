"""The Neuralese compiler: source to C11 to a native executable, or to one JavaScript file.

Pipeline: syntax (lex and parse) -> resolve (imports and module names) -> typecheck (types, generics, closures)
-> codegen (C with the runtime inlined) -> the system C compiler; or codegen_js (JavaScript with its runtime
inlined) in place of the last two. See docs/compiler.md."""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile

from .codegen import generate
from .codegen_js import Unsupported, to_js
from .resolve import load
from .syntax import SyntaxErr
from .typecheck import TypeErr, check

__all__ = [
    "SyntaxErr",
    "TypeErr",
    "Unsupported",
    "check_source",
    "to_c",
    "compile_c",
    "to_js",
    "compile_js",
    "compile_web",
    "build",
    "BuildError",
]

CACHE = os.environ.get("NEURALESE_CACHE", os.path.join(tempfile.gettempdir(), "neuralese-cache"))
RELEASE = ["-O2", "-std=c11", "-w"]
SANITIZE = ["-O1", "-g", "-std=c11", "-w", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
# ThreadSanitizer, for programs with threads: reports any memory two threads touch without ordering (data races)
TSAN = ["-O1", "-g", "-std=c11", "-w", "-fsanitize=thread", "-fno-omit-frame-pointer"]


class BuildError(Exception):
    pass


def check_source(src: str, path: str | None = None, packages=None):
    """Parse, resolve and type-check a program, components included; returns the checker."""
    return check(load(src, path, packages))


def to_c(src: str, path: str | None = None, packages=None) -> str:
    """Neuralese source -> one C file (raises SyntaxErr or TypeErr with the line). `path` is where the source
    lives: imports are found next to it. `packages` (neuralese.pkg.Packages) adds the project's dependencies."""
    checked = check_source(src, path, packages)
    if checked.prog.components:  # front-end code (decision 0006) runs in the browser
        c = checked.prog.components[0]
        raise TypeErr(
            f"component {c.name} runs in the browser and has no native version; build it for the web with "
            "`neuralese build --web` (docs/reference/web.md)",
            c.line,
        )
    return generate(checked)


def compile_c(src: str, path: str | None = None, packages=None) -> str:
    """The C for a program from the compiler the commands use: the self-hosted one (compiler/*.nls) for every
    program it takes, else to_c. NEURALESE_COMPILER=python picks the Python compiler. See selfhost.py."""
    from . import selfhost

    if selfhost.takes(src, packages):
        return selfhost.to_c(src, path, packages)
    return to_c(src, path, packages)


def compile_js(src: str, path: str | None = None, packages=None) -> str:
    """The JavaScript for a program from the compiler the commands use, as compile_c chooses: the self-hosted one
    for every program it takes, else to_js. Raises SyntaxErr, TypeErr or Unsupported."""
    from . import selfhost

    if selfhost.takes(src, packages):
        return selfhost.to_js(src, path, packages)
    return to_js(src, path, packages)


def compile_web(src: str, path: str | None = None, packages=None) -> str:
    """The JavaScript module for a web program from the compiler the commands use, as compile_c chooses: the
    self-hosted one for every program it takes, else codegen_web.to_web. Raises SyntaxErr, TypeErr or
    Unsupported."""
    from . import codegen_web, selfhost

    if selfhost.takes(src, packages):
        return selfhost.to_web(src, path, packages)
    return codegen_web.to_web(src, path, packages)


def check_program(src: str, path: str | None = None, packages=None) -> None:
    """Type check a program, components included, with the compiler the commands use (as compile_c chooses);
    raises SyntaxErr or TypeErr. `neuralese check` runs this."""
    from . import selfhost

    if selfhost.takes(src, packages):
        selfhost.check(src, path, packages)
    else:
        check_source(src, path, packages)


def build(
    src: str,
    out: str | None = None,
    sanitize: bool | str = False,
    cc: str = "cc",
    path: str | None = None,
    packages=None,
    compiler: str = "python",
) -> str:
    """Compile to an executable; returns its path. Cached by the hash of the C source, the packages' C sources and
    the flags. sanitize: True for AddressSanitizer and UndefinedBehaviorSanitizer, "thread" for ThreadSanitizer.
    compiler="auto" takes the C from compile_c (the commands do), "python" from to_c."""
    c = compile_c(src, path, packages) if compiler == "auto" else to_c(src, path, packages)
    flags = TSAN if sanitize == "thread" else SANITIZE if sanitize else RELEASE
    if (
        c.startswith("#define NLS_THREADS")
        or "#define NLS_DATA_RUNTIME" in c
        or "\n#define NLS_TENSOR_RUNTIME 1\n" in c  # tensors keep worker threads
    ):
        flags = [*flags, "-pthread"]
    c_sources = [f for p in (packages.by_name.values() if packages else []) for f in p.c_sources]
    h = hashlib.sha256((c + " ".join(flags)).encode())
    for f in c_sources:
        try:
            with open(f, "rb") as fh:
                h.update(f.encode() + b"\0" + fh.read())
        except OSError as e:
            raise BuildError(f"cannot read C source {f}: {e.strerror}") from None
    key = h.hexdigest()[:16]
    os.makedirs(CACHE, exist_ok=True)
    exe = out or os.path.join(CACHE, f"prog_{key}")
    if not out and os.path.exists(exe):
        # Mark the hit, so a cache kept between runs (CI) can drop what no run uses any more.
        try:
            os.utime(exe)
        except OSError:
            pass
        return exe
    # Several processes (pytest-xdist workers) can build the same program at once: each writes and compiles under
    # its own temporary names, and os.replace puts finished files in place whole.
    tmp = f".{os.getpid()}.tmp"
    cfile = os.path.join(CACHE, f"prog_{key}.c")
    with open(cfile + tmp, "w", encoding="utf-8") as f:
        f.write(c)
    os.replace(cfile + tmp, cfile)
    r = subprocess.run(
        [
            cc,
            *flags,
            cfile,
            *c_sources,
            "-o",
            exe + tmp,
            "-lm",
            *(["-ldl"] if "\n#define NLS_GPU_RUNTIME 1\n" in c or "\n#define NLS_DIST_RUNTIME 1\n" in c else []),
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode:
        what = "C compiler failed" + ("" if c_sources else " (a compiler bug, please report)")
        raise BuildError(f"{what}:\n{r.stderr[:4000]}")
    os.replace(exe + tmp, exe)
    return exe
