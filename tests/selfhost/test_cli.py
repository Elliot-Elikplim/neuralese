"""The neuralese command in Neuralese (`nlsc neuralese`, compiler/cli.nls) against the Python command: each case
runs `python -m neuralese` once as it runs by default, which hands the work to nlsc, and once with
NEURALESE_COMPILER=python, which keeps all of it in src/neuralese/cli.py, and checks that the exit code, the output
and the errors match."""

import os
import shutil
import subprocess
import sys

import pytest

from selfhost import samec

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLES = os.path.join(ROOT, "examples")

PROG = 'import std.os\n\nfn main() -> int {\n    print("hi", os.args().len())\n    return 4\n}\n'
TYPE_ERR = "fn main() {\n    let x: int = true\n}\n"
SYNTAX_ERR = "fn main() {\n    let x = 1 +\n}\n"
PANIC = "fn main() {\n    let xs = [1, 2]\n    print(xs[5])\n}\n"
COMPONENT = 'component App() {\n    <p>"hello"</p>\n}\n'


@pytest.fixture(scope="module", autouse=True)
def built():
    samec.nlsc()  # build it once, outside the commands


def run(cwd, args, compiler, home):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "NEURALESE_HOME": str(home)}
    env.pop("NEURALESE_COMPILER", None)
    env.pop("NEURALESE_PACKAGES", None)
    if compiler:
        env["NEURALESE_COMPILER"] = compiler
    r = subprocess.run([sys.executable, "-m", "neuralese", *args], capture_output=True, text=True, env=env, cwd=cwd)
    return r.returncode, r.stdout, r.stderr


def both(tmp_path, args, setup=None, compare_err=True):
    """Run args in two copies of a folder (setup makes it), with the Neuralese command and with the Python one."""
    got = []
    for compiler in (None, "python"):
        d = tmp_path / (compiler or "self")
        d.mkdir(parents=True)
        if setup:
            setup(d)
        got.append(run(d, args, compiler, tmp_path / f"home-{compiler or 'self'}"))
    (code, out, err), (want_code, want_out, want_err) = got
    out, want_out = out.replace("/self/", "/X/"), want_out.replace("/python/", "/X/")
    err, want_err = err.replace("/self/", "/X/"), want_err.replace("/python/", "/X/")
    assert (code, out) == (want_code, want_out), (err, want_err)
    if compare_err:
        assert err == want_err
    return code, out, err


def files(**texts):
    def setup(d):
        for name, text in texts.items():
            p = d / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)

    return setup


@pytest.mark.parametrize(
    "args",
    [
        ["check", "p.nls"],
        ["c", "p.nls"],
        ["run", "p.nls", "one", "two words"],
        ["build", "p.nls", "-o", "q"],
        ["js", "p.nls"],
        ["check", "t.nls"],
        ["run", "t.nls"],
        ["c", "s.nls"],
        ["build", "s.nls"],
        ["run", "panic.nls"],
        ["c", "app.nls"],
        ["web", "t.nls"],
    ],
)
def test_programs(tmp_path, args):
    both(
        tmp_path,
        args,
        files(**{"p.nls": PROG, "t.nls": TYPE_ERR, "s.nls": SYNTAX_ERR, "panic.nls": PANIC, "app.nls": COMPONENT}),
    )


def test_output_file(tmp_path):
    code, out, _ = both(tmp_path, ["c", "p.nls", "-o", "p.c"], files(**{"p.nls": PROG}))
    assert code == 0 and out == ""
    assert (tmp_path / "self" / "p.c").read_text() == (tmp_path / "python" / "p.c").read_text()


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_run_js(tmp_path):
    both(tmp_path, ["run", "--js", "p.nls", "a"], files(**{"p.nls": PROG}))


@pytest.mark.parametrize("name", ["hello.nls", "attention.nls", "gated_rnn.nls"])
@pytest.mark.parametrize("cmd", ["check", "nlz", "c"])
def test_kernels(tmp_path, name, cmd):
    with open(os.path.join(EXAMPLES, "kernels", name), encoding="utf-8") as f:
        text = f.read()
    both(tmp_path, [cmd, name], files(**{name: text}))


def test_kernel_errors(tmp_path):
    both(tmp_path / "syntax", ["check", "k.nls"], files(**{"k.nls": "x = y +\n"}))
    both(tmp_path / "js", ["js", "k.nls"], files(**{"k.nls": "out = x * 2\n"}))


def test_usage_errors(tmp_path):
    for args in (["frobnicate", "p.nls"], ["check", "p.nls", "-q"], [], ["check", "-o"]):
        both(tmp_path / "-".join(args or ["none"]), args, files(**{"p.nls": PROG}), compare_err=False)


def test_program_options(tmp_path):
    """After the file, run passes everything to the program, options too (argparse in cli.py cannot)."""
    (tmp_path / "p.nls").write_text(PROG)
    assert run(tmp_path, ["run", "p.nls", "-q", "--x", "-o", "y"], None, tmp_path / "home")[:2] == (4, "hi 5\n")


def test_outside_a_project(tmp_path):
    both(tmp_path / "a", ["run"])
    both(tmp_path / "b", ["tree"])
    both(tmp_path / "c", ["add", "x", "--path", "y"])


def project(d):
    (d / "proj" / "src").mkdir(parents=True)
    (d / "proj" / "tests").mkdir()
    (d / "proj" / "neuralese.toml").write_text('[package]\nname = "proj"\nversion = "0.1.0"\n\n[dependencies]\n')
    (d / "proj" / "src" / "main.nls").write_text("import helper\n\nfn main() {\n    print(helper.twice(21))\n}\n")
    (d / "helper" / "src").mkdir(parents=True)
    (d / "helper" / "neuralese.toml").write_text('[package]\nname = "helper"\nversion = "0.2.0"\n')
    (d / "helper" / "src" / "helper.nls").write_text("pub fn twice(n: int) -> int { return 2 * n }\n")
    (d / "proj" / "tests" / "a_ok.nls").write_text("fn main() -> int { return 0 }\n")
    (d / "proj" / "tests" / "b_fails.nls").write_text("fn main() -> int { return 3 }\n")
    (d / "proj" / "tests" / "c_bad.nls").write_text(TYPE_ERR)


def test_new(tmp_path):
    both(tmp_path, ["new", "hello"])
    for d in ("self", "python"):
        assert sorted(os.listdir(tmp_path / d / "hello")) == [".gitignore", "neuralese.toml", "src", "tests"]
    assert (tmp_path / "self" / "hello" / "src" / "main.nls").read_text() == (
        tmp_path / "python" / "hello" / "src" / "main.nls"
    ).read_text()
    both(tmp_path / "bad", ["new", "Bad-Name"])
    both(tmp_path / "none", ["new"])


def test_project_commands(tmp_path):
    def cmd(name, args, *steps):
        if True:
            got = []
            for compiler in (None, "python"):
                d = tmp_path / name / (compiler or "self")
                d.mkdir(parents=True)
                project(d)
                for s in steps:
                    assert run(d / "proj", s, "python", d / "home")[0] == 0
                got.append(run(d / "proj", args, compiler, d / "home"))
            (code, out, err), (want_code, want_out, want_err) = got
            norm = lambda s, c: s.replace(str(tmp_path / name / c), "X")  # noqa: E731
            assert (code, norm(out, "self"), norm(err, "self")) == (
                want_code,
                norm(want_out, "python"),
                norm(want_err, "python"),
            )
            return code, norm(out, "self")

    add = ["add", "helper", "--path", "../helper"]
    assert cmd("add", add)[1] == "added helper 0.2.0\n"
    assert cmd("run", ["run"], add) == (0, "42\n")
    assert cmd("build", ["build"], add)[0] == 0
    assert cmd("fetch", ["fetch"], add)[1] == "1 package locked\n"
    assert cmd("locked", ["fetch", "--locked"], add)[0] == 0
    assert cmd("tree", ["tree"], add)[1] == "proj 0.1.0\n  helper 0.2.0\n"
    assert cmd("vendor", ["vendor"], add)[1] == "vendored 0 packages into vendor/\n"
    code, out = cmd("test", ["test"], add)
    assert code == 1 and out.splitlines()[0] == "ok   a_ok.nls" and out.endswith("1 passed, 2 failed\n")
    assert cmd("remove", ["remove", "helper"], add)[1] == "removed helper\n"
    assert cmd("remove-missing", ["remove", "nope"], add)[0] == 1
    assert cmd("add-bad", ["add", "Nope", "--path", "../helper"])[0] == 1
    assert cmd("add-missing", ["add", "nope", "--path", "../nowhere"])[0] == 1
    assert cmd("add-neither", ["add", "nope"])[0] == 2
    assert cmd("unfetched", ["run"])[0] == 1  # main.nls imports helper, which is not a dependency yet


def test_launch(tmp_path):
    prog = "import std.dist\n\nfn main() {\n    let g = dist.init().unwrap()\n    print(g.size())\n}\n"
    code, out, _ = both(tmp_path, ["launch", "-n", "2", "p.nls"], files(**{"p.nls": prog}))
    assert code == 0 and out == "2\n2\n"
    both(tmp_path / "usage", ["launch", "p.nls"], files(**{"p.nls": prog}))
