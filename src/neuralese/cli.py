"""The `neuralese` command.

Programs (files with `fn main()`):
  neuralese check  prog.nls                     parse and type-check
  neuralese build  prog.nls [-o prog]           compile to a native executable
  neuralese run    prog.nls [args...]           build and run; stdin, stdout and the exit code pass through
  neuralese c      prog.nls [-o prog.c]         print the generated C
  neuralese js     prog.nls [-o prog.js]        compile to one JavaScript file (no OS modules; docs/reference/js.md)
  neuralese run    --js prog.nls [args...]      compile to JavaScript and run it with Node.js

Web programs (files with an App component; docs/reference/web.md):
  neuralese web    app.nls [-o app.mjs]         print the JavaScript module (it imports React)
  neuralese build  --web app.nls [-o dist]      bundle into a folder: index.html with a strict CSP and one script

Tensor kernels (files without `fn main()`):
  neuralese check  kernel.nls                   check; print the NLZ instruction count
  neuralese nlz    kernel.nls [-o out.json]     compile to NLZ version 0
  neuralese c      kernel.nls [-o kernel.c]     compile to C (inputs need shapes: x: [4, 8])
  neuralese run    kernel.nls x=data.npy n=10   run natively and print the outputs (-o DIR: write DIR/name.npy;
                                                --interp uses the NLZ reference interpreter)

Projects (a folder with neuralese.toml; see docs/reference/packages.md):
  neuralese new    NAME                         a project folder with a manifest and src/main.nls
  neuralese add    NAME --git URL [--version V | --rev C] [--dev]   or   neuralese add NAME --path DIR [--dev]
  neuralese remove NAME                         drop a dependency
  neuralese fetch  [--locked]                   resolve, download, verify and write neuralese.lock
  neuralese tree                                the resolved dependency graph
  neuralese vendor                              copy the locked packages into vendor/
  neuralese test   [--locked]                   build and run every tests/*.nls with the dev dependencies
  neuralese check | build | run | c             with no file, the project's src/main.nls

Exit codes: 0 success, 1 compile or package error, 2 usage error; `run` returns the program's own code (101 on a
panic); `test` returns 1 if any test fails.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

from . import __version__


def _count(body) -> int:
    return sum(1 + (_count(i[-1].get("body", [])) if i[1] == "loop" else 0) for i in body)


PROJECT_CMDS = ("new", "add", "remove", "fetch", "tree", "vendor", "test")


def _runs_kernel(argv) -> bool:
    """Whether the command runs a tensor kernel: the command in Neuralese does, natively with std.kernels or with
    --interp in the NLZ reference interpreter (compiler/nlzi.nls)."""
    if not argv or argv[0] != "run":
        return False
    if "--interp" in argv:
        return True
    file = next((x for x in argv[1:] if x.endswith(".nls")), None)
    if file is None or not os.path.isfile(file):
        return False
    with open(file, encoding="utf-8") as f:
        return not PROGRAM.search(f.read())


PROGRAM = re.compile(r"^\s*fn\s+main\s*\(|^\s*(pub\s+)?component\s+[A-Z]", re.M)


def _self_hosted(argv) -> int:
    """Run the command in Neuralese (`nlsc neuralese`, compiler/cli.nls) with this installation's standard library
    and runtime; it prints and exits as the rest of this file does."""
    from .compiler.codegen import RUNTIME_DIR
    from .compiler.resolve import STD
    from .compiler.selfhost import nlsc

    env = {**os.environ, "NEURALESE_STD": STD, "NEURALESE_RUNTIME": RUNTIME_DIR, "NEURALESE_VERSION": __version__}
    sys.stdout.flush()
    sys.stderr.flush()
    return subprocess.call([nlsc(), "neuralese", *argv], env=env)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    from .compiler import selfhost

    kernel = _runs_kernel(argv)
    if kernel:
        return _self_hosted(argv)  # natively with std.kernels, or --interp in the reference interpreter (nlzi.nls)
    if selfhost.takes("") and not kernel:
        return _self_hosted(argv)
    if argv and argv[0] in PROJECT_CMDS:
        return project_main(argv)
    if argv and argv[0] == "launch":
        return launch_main(argv[1:])
    ap = argparse.ArgumentParser(prog="neuralese", description="Compile and run Neuralese programs and kernels.")
    ap.add_argument("--version", action="version", version=f"neuralese {__version__}")
    ap.add_argument("cmd", choices=["check", "nlz", "c", "plan", "js", "web", "run", "build", *PROJECT_CMDS])
    ap.add_argument("file", nargs="?", help="a .nls file; leave out inside a project to use src/main.nls")
    ap.add_argument("inputs", nargs="*", help="run: program arguments, or name=number or name=file.npy for kernels")
    ap.add_argument("-o", "--out")
    ap.add_argument("--interp", action="store_true", help="run: use the NLZ reference interpreter")
    ap.add_argument(
        "--js", action="store_true", help="run: compile to JavaScript and run with Node.js (before the file)"
    )
    ap.add_argument("--locked", action="store_true", help="fail if neuralese.lock does not match neuralese.toml")
    ap.add_argument("--web", action="store_true", help="build: bundle a web program into a folder (before the file)")
    # `--js` and `--web` go before the file (`run --js prog.nls args...`); take them out here, since older argparse
    # versions cannot put an option between two positional arguments, and anything after the file belongs to the
    # program.
    end = next((i for i, x in enumerate(argv) if x.endswith(".nls")), len(argv))
    js, web = "--js" in argv[:end], "--web" in argv[:end]
    argv = [x for i, x in enumerate(argv) if i >= end or x not in ("--js", "--web")]
    a = ap.parse_args(argv)
    a.js, a.web = js, web
    if a.file is not None and not a.file.endswith(".nls") and not os.path.isfile(a.file):
        a.inputs.insert(0, a.file)  # `neuralese run arg1 arg2` inside a project
        a.file = None
    a.packages = None
    if a.file is None or _project_of(a.file):
        from .pkg import PackageError, Project, find_project

        root = find_project(os.getcwd() if a.file is None else os.path.dirname(os.path.abspath(a.file)))
        if root is None:
            print("give a .nls file, or run this inside a project (a folder with neuralese.toml)", file=sys.stderr)
            return 2
        try:
            proj = Project(root)
            if a.file is None:
                a.file = os.path.join(proj.manifest.src, "main.nls")
                if not os.path.isfile(a.file):
                    print(f"{root}: no src/main.nls to build", file=sys.stderr)
                    return 2
                if a.cmd == "build" and not a.out:
                    a.out = os.path.join(root, proj.manifest.name)
            dev = os.path.abspath(a.file).startswith(os.path.join(root, "tests") + os.sep)
            a.packages = proj.packages(locked=a.locked, dev=dev)
        except PackageError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    src = open(a.file, encoding="utf-8").read()
    if PROGRAM.search(src):
        return program_main(a, src)
    return kernel_main(a)


def launch_main(argv) -> int:
    """`neuralese launch -n N FILE [ARGS...]`: FILE as N ranks, one process each (std.launch, through nlsc)."""
    usage = (
        "usage: neuralese launch -n N [--nodes M --node K --addr HOST:PORT] FILE [ARGS...]"
        "  (FILE is a .nls program, built first, or an executable)"
    )
    if len(argv) < 3 or argv[0] not in ("-n", "--nprocs") or not argv[1].isdigit():
        print(usage, file=sys.stderr)
        return 2
    n, at, nodes = argv[1], 2, []
    while at + 1 < len(argv) and argv[at] in ("--nodes", "--node", "--addr"):
        if argv[at] != "--addr" and not argv[at + 1].isdigit():
            print(usage, file=sys.stderr)
            return 2
        nodes += argv[at : at + 2]
        at += 2
    if at >= len(argv):
        print(usage, file=sys.stderr)
        return 2
    file, rest = argv[at], argv[at + 1 :]
    from .compiler import BuildError, SyntaxErr, TypeErr, Unsupported, build
    from .compiler.selfhost import nlsc

    if file.endswith(".nls"):
        packages = None
        if _project_of(file):
            from .pkg import PackageError, Project, find_project

            try:
                packages = Project(find_project(os.path.dirname(os.path.abspath(file)))).packages()
            except PackageError as e:
                print(f"error: {e}", file=sys.stderr)
                return 1
        try:
            src = open(file, encoding="utf-8").read()
            file = build(src, path=file, packages=packages, compiler="auto")
        except (SyntaxErr, TypeErr, BuildError, Unsupported) as e:
            msg = str(e)
            print(f"{argv[at]}: {msg}" if msg.startswith("line ") else msg, file=sys.stderr)
            return 1
    return subprocess.call([nlsc(), "launch", n, *nodes, file, *rest])


def _project_of(file: str) -> bool:
    from .pkg import find_project

    return find_project(os.path.dirname(os.path.abspath(file))) is not None


def project_main(argv) -> int:
    from .pkg import PackageError, Project, find_project, manifest
    from .pkg.project import read_manifest
    from .pkg.project import tags as pkg_tags

    ap = argparse.ArgumentParser(prog="neuralese", description="Manage a Neuralese project and its packages.")
    ap.add_argument("cmd", choices=PROJECT_CMDS)
    ap.add_argument("name", nargs="?")
    ap.add_argument("--git", help="add: an https git URL")
    ap.add_argument("--version", dest="req", help="add: the lowest version to accept, such as 1.2")
    ap.add_argument("--rev", help="add: a commit hash instead of a version")
    ap.add_argument("--path", help="add: a package folder on this machine")
    ap.add_argument("--dev", action="store_true", help="add: only for neuralese test")
    ap.add_argument("--locked", action="store_true", help="fail if neuralese.lock does not match neuralese.toml")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "new":
            return _new(a.name)
        root = find_project(os.getcwd())
        if root is None:
            print(
                "not inside a project (no neuralese.toml here or above); start one with neuralese new NAME",
                file=sys.stderr,
            )
            return 2
        if a.cmd in ("add", "remove") and not a.name:
            print(f"neuralese {a.cmd} needs a package name", file=sys.stderr)
            return 2
        if a.cmd == "add":
            if bool(a.git) == bool(a.path):
                print("neuralese add needs --git URL or --path DIR", file=sys.stderr)
                return 2
            manifest.check_name(a.name, "the dependency name")
            if a.path:
                spec = {"path": os.path.relpath(os.path.abspath(a.path), root).replace(os.sep, "/")}
            elif a.rev:
                spec = {"git": a.git, "rev": a.rev}
            else:
                req = a.req
                if req is None:
                    if not a.git.startswith("https://"):
                        raise PackageError(f"git sources must be https URLs, not {a.git!r}")
                    tags = pkg_tags(a.git)
                    if not tags:
                        raise PackageError(f"{a.git} has no version tags (vMAJOR.MINOR.PATCH); give --rev COMMIT")
                    req = str(max(tags))
                spec = {"git": a.git, "version": req}
            return _edit(root, a.name, spec, a.dev, f"added {a.name}")
        if a.cmd == "remove":
            m = read_manifest(root)
            if a.name not in m.deps and a.name not in m.dev_deps:
                raise PackageError(f"{a.name} is not a dependency of {m.name}")
            return _edit(root, a.name, None, a.name in m.dev_deps, f"removed {a.name}")
        proj = Project(root)
        if a.cmd == "fetch":
            lock = proj.fetch(locked=a.locked)
            print(f"{len(lock.packages)} package{'s' if len(lock.packages) != 1 else ''} locked")
        elif a.cmd == "tree":
            print("\n".join(proj.tree()))
        elif a.cmd == "vendor":
            names = proj.vendor()
            print(f"vendored {len(names)} package{'s' if len(names) != 1 else ''} into vendor/")
        else:
            return _test(proj, a.locked)
    except PackageError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def _new(name) -> int:
    from .pkg import manifest

    if not name:
        print("neuralese new needs a project name", file=sys.stderr)
        return 2
    manifest.check_name(name, "the project name")
    if os.path.exists(name):
        print(f"{name} already exists", file=sys.stderr)
        return 1
    os.makedirs(os.path.join(name, "src"))
    os.makedirs(os.path.join(name, "tests"))
    with open(os.path.join(name, manifest.MANIFEST), "w", encoding="utf-8") as f:
        f.write(f'[package]\nname = "{name}"\nversion = "0.1.0"\n\n[dependencies]\n')
    with open(os.path.join(name, "src", "main.nls"), "w", encoding="utf-8") as f:
        f.write('fn main() {\n    print("hello from ' + name + '")\n}\n')
    with open(os.path.join(name, ".gitignore"), "w", encoding="utf-8") as f:
        f.write(f"/{name}\n")
    print(f"created {name}: neuralese run inside it builds and runs src/main.nls")
    return 0


def _edit(root, name, spec, dev, done) -> int:
    """Change one dependency line, then fetch; put the manifest back if the fetch fails."""
    from .pkg import Project, manifest
    from .pkg.project import set_dependency

    path = os.path.join(root, manifest.MANIFEST)
    with open(path, encoding="utf-8") as f:
        before = f.read()
    set_dependency(root, name, spec, dev)
    try:
        lock = Project(root).fetch()
    except BaseException:
        with open(path, "w", encoding="utf-8") as f:
            f.write(before)
        raise
    e = lock.packages.get(name)
    print(f"{done}" + (f" {e.version}" if e else ""))
    return 0


def _test(proj, locked) -> int:
    from .compiler import BuildError, SyntaxErr, TypeErr, build

    tests_dir = os.path.join(proj.root, "tests")
    files = sorted(f for f in os.listdir(tests_dir) if f.endswith(".nls")) if os.path.isdir(tests_dir) else []
    if not files:
        print("no tests: put programs with fn main() in tests/*.nls; a test passes when it exits with 0")
        return 0
    packages = proj.packages(locked=locked, dev=True)
    failed = 0
    for name in files:
        path = os.path.join(tests_dir, name)
        try:
            with open(path, encoding="utf-8") as f:
                exe = build(f.read(), path=path, packages=packages, compiler="auto")
            code = subprocess.call([exe], cwd=proj.root)
        except (SyntaxErr, TypeErr, BuildError) as e:
            msg = str(e)
            print(f"FAIL {name}: {msg}" if not msg.startswith("line ") else f"FAIL {name}: {name} {msg}")
            failed += 1
            continue
        print(f"ok   {name}" if code == 0 else f"FAIL {name} (exit code {code})")
        failed += code != 0
    print(f"{len(files) - failed} passed, {failed} failed")
    return 1 if failed else 0


def kernel_main(a) -> int:
    from .kernels import NeuraleseError, NeuraleseSyntaxError, compile_source
    from .kernels.codegen_c import CompileError, compile_c

    if a.cmd in ("js", "web") or a.js or a.web:
        print("the JavaScript and web targets are for programs (files with fn main() or components)", file=sys.stderr)
        return 2
    try:
        prog = compile_source(open(a.file, encoding="utf-8").read())
        if a.cmd == "check":
            n = _count(prog["body"]) + sum(_count(w["body"]) for w in prog["words"].values())
            print(f"ok: {len(prog['words'])} words, {n} instructions")
        elif a.cmd in ("nlz", "c"):
            text = json.dumps(prog, indent=1) if a.cmd == "nlz" else compile_c(prog).source
            if a.out:
                open(a.out, "w", encoding="utf-8").write(text)
            else:
                sys.stdout.write(text + "\n")
        else:
            return _self_hosted(
                ["run", a.file, *a.inputs, *(["-o", a.out] if a.out else []), *(["--interp"] if a.interp else [])]
            )
    except (NeuraleseError, NeuraleseSyntaxError, CompileError) as e:
        print(f"{a.file}: {e}", file=sys.stderr)
        return 1
    return 0


def program_main(a, src: str) -> int:
    from .compiler import BuildError, SyntaxErr, TypeErr, Unsupported, build, check_program, compile_c, compile_js

    try:
        if a.cmd == "check":
            check_program(src, a.file, a.packages)
            print("ok")
        elif a.cmd == "c":
            text = compile_c(src, a.file, a.packages)
            if a.out:
                open(a.out, "w", encoding="utf-8").write(text)
            else:
                sys.stdout.write(text)
        elif a.cmd == "build" and a.web:
            from .compiler.web import WebBuildError, build_web

            try:
                r = build_web(src, a.file, a.out or "dist", a.packages)
            except WebBuildError as e:
                print(e, file=sys.stderr)
                return 1
            kb = 1024
            print(os.path.join(r["dir"], "index.html"))
            print(f"{r['script']}: {r['script_bytes'] / kb:.1f} KB, {r['script_gzip'] / kb:.1f} KB gzipped")
            if "style" in r:
                print(f"{r['style']}: {r['style_bytes'] / kb:.1f} KB")
            for note in r.get("notes", []):
                print(f"note: {note}", file=sys.stderr)
        elif a.cmd == "web":
            from .compiler import compile_web

            text = compile_web(src, a.file, a.packages)
            if a.out:
                open(a.out, "w", encoding="utf-8").write(text)
            else:
                sys.stdout.write(text)
        elif a.cmd == "build":
            exe = build(src, a.out or os.path.splitext(a.file)[0], path=a.file, packages=a.packages, compiler="auto")
            print(exe)
        elif a.cmd == "js":
            text = compile_js(src, a.file, a.packages)
            if a.out:
                open(a.out, "w", encoding="utf-8").write(text)
            else:
                sys.stdout.write(text)
        elif a.cmd == "run" and a.js:
            return _run_js(compile_js(src, a.file, a.packages), a.inputs)
        elif a.cmd == "run":
            return subprocess.call([build(src, path=a.file, packages=a.packages, compiler="auto"), *a.inputs])
        else:
            print(f"{a.cmd} is for tensor kernels; programs use check, c, js, web, build, run", file=sys.stderr)
            return 2
    except (SyntaxErr, TypeErr, BuildError, Unsupported) as e:
        msg = str(e)  # errors in imported files already name their file
        print(f"{a.file}: {msg}" if msg.startswith("line ") else msg, file=sys.stderr)
        return 1
    return 0


def _run_js(text: str, args) -> int:
    """Run a compiled JavaScript program with Node.js (NEURALESE_NODE names the binary); returns its exit code."""
    import hashlib
    import shutil

    from .compiler import CACHE

    node = os.environ.get("NEURALESE_NODE") or shutil.which("node")
    if not node or node == "0":
        print("run --js needs Node.js: install it or set NEURALESE_NODE to the node binary", file=sys.stderr)
        return 1
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, "prog_" + hashlib.sha256(text.encode()).hexdigest()[:16] + ".js")
    if not os.path.exists(f):
        with open(f + ".tmp", "w", encoding="utf-8") as h:
            h.write(text)
        os.replace(f + ".tmp", f)
    return subprocess.call([node, "--stack-size=4000", f, *args])


if __name__ == "__main__":
    sys.exit(main())
