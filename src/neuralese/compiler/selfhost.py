"""The self-hosted compiler (compiler/*.nls, docs/decisions/0007-self-hosted-compiler.md) behind `neuralese c`,
`neuralese build` and `neuralese run`.

It gives the same C as the Python compiler (tests/selfhost/samec.py checks that on every test run), so the
commands use it for every program it takes: programs with no project packages and no component. The rest, and
every program when NEURALESE_COMPILER=python, go through the Python compiler. The compiler is built from its
sources by bootstrap/build.sh with only a C compiler (decision 0034) the first time and kept in the build cache,
keyed by the hash of everything that goes into it; NEURALESE_NLSC names one already built (make test sets it)."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import threading

from .codegen import RUNTIME_DIR
from .resolve import STD
from .syntax import SyntaxErr
from .typecheck import TypeErr

_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # src/neuralese, or the installed package
_REPO = os.path.join(os.path.dirname(os.path.dirname(_PKG)), "compiler")
_BOOTSTRAP = (os.path.join(_PKG, "bootstrap"), os.path.join(os.path.dirname(os.path.dirname(_PKG)), "bootstrap"))

_lock = threading.Lock()
_built: dict = {}


def source_dir() -> str | None:
    """Where compiler/main.nls is: NEURALESE_SELFHOST_SRC, the copy inside the installed package, or the
    repository's compiler/ folder."""
    for d in (os.environ.get("NEURALESE_SELFHOST_SRC"), os.path.join(_PKG, "selfhost"), _REPO):
        if d and os.path.isfile(os.path.join(d, "main.nls")):
            return os.path.abspath(d)
    return None


def takes(src: str, packages=None) -> bool:
    """Whether `neuralese c`, `build` and `run` compile this program with the self-hosted compiler."""
    if os.environ.get("NEURALESE_COMPILER", "self") == "python":
        return False
    return source_dir() is not None


def bootstrap_dir() -> str | None:
    """Where bootstrap/build.sh and the C seed bootstrap/nlsc.c are: the copy inside the installed package, or the
    repository's bootstrap/ folder."""
    for d in _BOOTSTRAP:
        if os.path.isfile(os.path.join(d, "build.sh")) and os.path.isfile(os.path.join(d, "nlsc.c")):
            return d
    return None


def _key(src_dir: str, boot: str) -> str:
    """The hash of what nlsc is made from: its sources, the standard library, the runtime and the bootstrap (the
    seed and the script that builds from it)."""
    h = hashlib.sha256()
    for top, ext in ((src_dir, ".nls"), (STD, ".nls"), (RUNTIME_DIR, ""), (boot, "")):
        for root, dirs, files in os.walk(top):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for f in sorted(files):
                if f.endswith(ext):
                    p = os.path.join(root, f)
                    with open(p, "rb") as fh:
                        h.update(os.path.relpath(p, top).encode() + b"\0" + fh.read() + b"\0")
    return h.hexdigest()[:16]


def nlsc() -> str:
    """The self-hosted compiler's executable: NEURALESE_NLSC when set, else built from its sources with the C seed
    (bootstrap/build.sh) if the cache has none for its current sources."""
    from . import CACHE, BuildError

    given = os.environ.get("NEURALESE_NLSC")
    if given:
        return given
    src_dir = source_dir()
    if src_dir is None:
        raise FileNotFoundError("the self-hosted compiler's sources (compiler/main.nls) are not installed")
    boot = bootstrap_dir()
    if boot is None:
        raise FileNotFoundError("the compiler's C seed (bootstrap/nlsc.c and bootstrap/build.sh) is not installed")
    with _lock:
        key = _key(src_dir, boot)
        if key in _built:
            return _built[key]
        exe = os.path.join(CACHE, f"nlsc_{key}")
        if not os.path.exists(exe):
            os.makedirs(CACHE, exist_ok=True)
            tmp = f"{exe}.{os.getpid()}.tmp"
            print("building the Neuralese compiler from compiler/*.nls (once per version)", file=sys.stderr)
            env = {
                **os.environ,
                "NEURALESE_SELFHOST_SRC": src_dir,
                "NEURALESE_STD": STD,
                "NEURALESE_RUNTIME": RUNTIME_DIR,
            }
            r = subprocess.run(["sh", os.path.join(boot, "build.sh"), tmp], env=env, capture_output=True, text=True)
            if r.returncode:
                raise BuildError(f"building the compiler failed:\n{(r.stdout + r.stderr)[-4000:]}")
            os.replace(tmp, exe)  # whole, as other processes may be building it too
        _built[key] = exe
        return exe


def _error(cls, text: str, line: int, col: int):
    """An error whose text is exactly what nlsc printed (it already names the line and any imported file)."""
    e = cls.__new__(cls)
    Exception.__init__(e, text)
    e.line, e.msg, e.raw = line, text.split(": ", 1)[-1], line
    if cls is SyntaxErr:
        e.col = col
    return e


def packages_text(packages) -> str:
    """The packages file nlsc reads (NEURALESE_PACKAGES, see compiler/resolve.nls): one package a line, the project
    first, as name, root, src folder and the names of its dependencies, separated by tabs."""
    rows = [packages.root, *(p for n, p in packages.by_name.items() if p is not packages.root)]
    for p in rows:
        for v in (p.name, p.root, p.src):
            if "\t" in v or "\n" in v:
                raise ValueError(f"package {p.name}: a tab or line break in {v!r}")
    return "".join(f"{p.name}\t{os.path.abspath(p.root)}\t{os.path.abspath(p.src)}\t{' '.join(p.deps)}\n" for p in rows)


def run_nlsc(args: list, src: str, packages=None, **kw):
    """Run nlsc with the program in a temporary file (its path replaces "{src}" in args), the standard library and
    runtime of this installation, and the project's packages."""
    exe = nlsc()
    made = []
    try:
        fd, name = tempfile.mkstemp(suffix=".nls")
        made.append(name)
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(src)
        env = {**os.environ, "NEURALESE_STD": STD, "NEURALESE_RUNTIME": RUNTIME_DIR, "NEURALESE_PACKAGES": ""}
        if packages is not None:
            fd, pk = tempfile.mkstemp(suffix=".packages")
            made.append(pk)
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
                f.write(packages_text(packages))
            env["NEURALESE_PACKAGES"] = pk
        return subprocess.run([exe, *(name if a == "{src}" else a for a in args)], env=env, **kw)
    finally:
        for f in made:
            os.unlink(f)


def to_c(src: str, path: str | None = None, packages=None) -> str:
    """The C for a program from the self-hosted compiler; raises SyntaxErr or TypeErr as to_c does."""
    return _output("c", src, path, packages)


def to_js(src: str, path: str | None = None, packages=None) -> str:
    """The JavaScript for a program from the self-hosted compiler; raises SyntaxErr, TypeErr or Unsupported as
    codegen_js.to_js does."""
    return _js_output("js", src, path, packages)


def to_web(src: str, path: str | None = None, packages=None) -> str:
    """The JavaScript module for a web program (its App component is the page) from the self-hosted compiler;
    raises SyntaxErr, TypeErr or Unsupported as codegen_web.to_web does."""
    return _js_output("web", src, path, packages)


def _js_output(cmd: str, src: str, path: str | None, packages) -> str:
    """What `nlsc js` or `nlsc web` prints, with an unsupported line raised as Unsupported."""
    out = _output(cmd, src, path, packages)
    if out.startswith("unsupported\t"):
        raise_output(out)
    return out


def raise_output(out: str) -> None:
    """Raise the error or unsupported line nlsc printed as SyntaxErr, TypeErr or Unsupported."""
    if out.startswith("error\t"):
        _, line, col, text = out.split("\t", 3)
        raise _error(TypeErr if col == "0" else SyntaxErr, text, int(line), int(col))
    if out.startswith("unsupported\t"):
        from .codegen_js import Unsupported

        _, line, msg, text = out.split("\t", 3)
        e = Unsupported.__new__(Unsupported)
        Exception.__init__(e, text)  # as nlsc showed it, with the file of an imported module
        e.msg, e.line = msg, int(line)
        raise e


def check(src: str, path: str | None = None, packages=None) -> None:
    """Load and type check a program with the self-hosted compiler, components included; raises SyntaxErr or
    TypeErr as check_source does."""
    _output("check", src, path, packages)


def _output(cmd: str, src: str, path: str | None, packages) -> str:
    """What `nlsc CMD` prints for the program, with an error line raised as SyntaxErr or TypeErr."""
    at = os.path.abspath(path) if path else "-"
    r = run_nlsc([cmd, "{src}", at], src, packages, capture_output=True, text=True)
    if r.returncode:
        from . import BuildError

        raise BuildError(f"the self-hosted compiler stopped (exit code {r.returncode}): {r.stderr.strip()[:2000]}")
    out = r.stdout[:-1] if r.stdout.endswith("\n") else r.stdout  # print adds a line break
    if out.startswith("error\t"):
        _, line, col, text = out.split("\t", 3)
        # The type checker reports column 0; the lexer and parser give the column.
        raise _error(TypeErr if col == "0" else SyntaxErr, text, int(line), int(col))
    return out
