"""The JavaScript back end (codegen_js.py). Every program test in this folder already runs on Node through `ok` and
`run` (support.py) and must match the native build; the tests here cover what only the JavaScript target has: the
integer range, struct copies through shared containers, float text, the `js` command and the errors for modules that
need the operating system."""

import os

import pytest

from neuralese.cli import main as cli_main
from support import NODE, main, run, run_js

needs_node = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


@needs_node
def test_js_command(tmp_path, capfd, monkeypatch):
    monkeypatch.setenv("NEURALESE_CACHE", str(tmp_path / "cache"))
    prog = tmp_path / "prog.nls"
    prog.write_text('fn main() -> int {\n  print("hi", 2 + 3)\n  return 7\n}\n')
    out_js = tmp_path / "prog.js"
    assert cli_main(["js", str(prog), "-o", str(out_js)]) == 0
    assert out_js.read_text().startswith('"use strict"')
    capfd.readouterr()
    assert cli_main(["run", "--js", str(prog)]) == 7
    assert capfd.readouterr().out == "hi 5\n"
    bad = tmp_path / "bad.nls"
    bad.write_text('import std.fs\nfn main() { print(fs.exists("x")) }\n')
    assert cli_main(["js", str(bad)]) == 1
    assert "std.fs needs the operating system" in capfd.readouterr().err


@needs_node
def test_stdin_args_and_exit_code():
    src = main('let line = input()\nprint("got", line.trim())\nif line.len() > 3 { panic("long") }')
    assert run_js(src, "ab\n") == ("got ab\n", "", 0)
    out, err, code = run_js(src, "abcdef\n")
    assert (out, code) == ("got abcdef\n", 101) and "panic at line 5: long" in err


def test_examples_match_native():
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "examples")
    for name in ("first.nls", "shapes.nls"):
        path = os.path.join(here, name)
        run(open(path, encoding="utf-8").read(), path=path)  # compares with the JavaScript build


@needs_node
def test_std_json_on_js():
    """std.json's helpers written in C natively (nls_json_ws, nls_json_text, ...) have JavaScript versions."""
    body = (
        'let j = json.parse("{\\"a\\": [1, -2.5e3, true, null, \\"cafe\\"], \\"big\\": 9007199254740993}").unwrap()\n'
        "print(json.stringify(j))\n"
        "print(json.pretty(j, 2))\n"
        'print(j.get("big").unwrap().as_int().unwrap() + 1)'
    )
    src = "import std.json\n\n" + main(body)
    assert run_js(src) is not None  # not refused as needing the operating system
    out, _, code = run(src)  # and the same as the native build
    assert code == 0 and '"big":9007199254740993' in out and "9007199254740994" in out
