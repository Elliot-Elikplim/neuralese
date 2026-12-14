"""The web build: a program with components -> a folder to serve (docs/decisions/0006-front-end-programs.md).

The web generator (compiler/jsgen.nls, or codegen_web.py) writes one JavaScript module that imports React; this file
bundles it with esbuild into one script, names the script by its hash, and writes an index.html whose
Content-Security-Policy allows only that script (decision 15): no inline script, no eval, nothing from another origin.

React, react-dom and esbuild come from npm. They are found in a node_modules folder next to the program or above it,
or in the folder NEURALESE_WEB_MODULES names. Nothing is downloaded by the compiler.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import html
import os
import shutil
import subprocess

NEEDED = ("react", "react-dom", "esbuild")
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; "
    "connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'"
)


class WebBuildError(Exception):
    pass


def find_modules(start: str) -> str:
    """The node_modules folder that has React, react-dom and esbuild."""
    env = os.environ.get("NEURALESE_WEB_MODULES")
    if env:
        if not _has_all(env):
            raise WebBuildError(f"NEURALESE_WEB_MODULES ({env}) needs {', '.join(NEEDED)} in it")
        return env
    d = os.path.abspath(start)
    while True:
        nm = os.path.join(d, "node_modules")
        if _has_all(nm):
            return nm
        up = os.path.dirname(d)
        if up == d:
            break
        d = up
    raise WebBuildError(
        "the web build needs React and esbuild from npm: run `npm install react react-dom esbuild` in the program's "
        "folder, or set NEURALESE_WEB_MODULES to a node_modules folder that has them"
    )


def _has_all(nm: str) -> bool:
    return all(os.path.isfile(os.path.join(nm, p, "package.json")) for p in NEEDED)


def bundle(js: str, modules: str, minify: bool = True) -> str:
    """One browser script from the module codegen_web.py wrote, with React inside it."""
    exe = os.path.join(modules, ".bin", "esbuild")
    if not os.path.exists(exe):
        exe = shutil.which("esbuild") or exe
    cmd = [
        exe,
        "--bundle",
        "--format=iife",
        "--platform=browser",
        "--target=es2020",
        "--external:fs",  # the runtime reads files only under Node.js
        "--define:process.env.NODE_ENV=" + ('"production"' if minify else '"development"'),
        "--sourcefile=app.js",
        "--log-level=error",
        "--charset=utf8",
    ]
    if minify:
        cmd.append("--minify")
    env = dict(os.environ, NODE_PATH=modules)
    r = subprocess.run(cmd, input=js, capture_output=True, text=True, env=env, cwd=os.path.dirname(modules))
    if r.returncode:
        raise WebBuildError(f"esbuild failed:\n{r.stderr.strip()}")
    return r.stdout


def page(title: str, script: str, integrity: str) -> str:
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f'<meta http-equiv="Content-Security-Policy" content="{CSP}">\n'
        '<meta name="referrer" content="strict-origin-when-cross-origin">\n'
        f"<title>{html.escape(title)}</title>\n"
        f'<script defer src="{script}" integrity="{integrity}"></script>\n'
        "</head>\n"
        "<body>\n"
        '<div id="app"></div>\n'
        "</body>\n"
        "</html>\n"
    )


def build_web(src: str, path: str, out_dir: str, packages=None, title: str | None = None) -> dict:
    """Compile, bundle and write out_dir/index.html and out_dir/app.<hash>.js; returns the file sizes. The
    self-hosted compiler does the whole build (`nlsc build-web`, compiler/webbuild.nls) for every program it
    takes; NEURALESE_COMPILER=python keeps the build below."""
    from . import compile_web, selfhost

    if selfhost.takes(src, packages):
        return _self_hosted(src, path, out_dir, packages, title)

    js = compile_web(src, path, packages)
    code = bundle(js, find_modules(os.path.dirname(os.path.abspath(path))))
    data = code.encode("utf-8")
    name = f"app.{hashlib.sha256(data).hexdigest()[:12]}.js"
    integrity = "sha384-" + base64.b64encode(hashlib.sha384(data).digest()).decode()
    os.makedirs(out_dir, exist_ok=True)
    for old in os.listdir(out_dir):  # scripts from earlier builds
        if old.startswith("app.") and old.endswith(".js") and old != name:
            os.remove(os.path.join(out_dir, old))
    with open(os.path.join(out_dir, name), "wb") as f:
        f.write(data)
    doc = page(title or os.path.splitext(os.path.basename(path))[0], name, integrity)
    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(doc)
    return {
        "dir": out_dir,
        "script": name,
        "script_bytes": len(data),
        "script_gzip": len(gzip.compress(data, 9)),
        "html_bytes": len(doc.encode("utf-8")),
    }


def _self_hosted(src: str, path: str, out_dir: str, packages, title: str | None) -> dict:
    """build_web through `nlsc build-web`: one line of JSON with the sizes, or the error line nlsc prints."""
    import json

    from . import selfhost

    at = os.path.abspath(path)
    r = selfhost.run_nlsc(
        ["build-web", "{src}", at, os.path.abspath(out_dir), title if title else "-"],
        src,
        packages,
        capture_output=True,
        text=True,
    )
    if r.returncode:
        from . import BuildError

        raise BuildError(f"the self-hosted compiler stopped (exit code {r.returncode}): {r.stderr.strip()[:2000]}")
    out = r.stdout[:-1] if r.stdout.endswith("\n") else r.stdout
    if out.startswith("error\tbuild\t"):
        raise WebBuildError(out.split("\t", 2)[2])
    if out.startswith(("error\t", "unsupported\t")):
        selfhost.raise_output(out)
    got = json.loads(out)
    got["dir"] = out_dir
    return got
