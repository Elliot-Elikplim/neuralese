"""Projects end to end through the neuralese command: new, add, remove, fetch, tree, vendor, test, and programs
that import modules from path and git dependencies."""

import os
import shutil

import pytest

from neuralese.cli import main
from pkgsupport import package, write


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURALESE_CACHE", str(tmp_path / "build-cache"))
    monkeypatch.setenv("NEURALESE_HOME", str(tmp_path / "home"))


def cli(capfd, *args):
    code = main(list(args))
    out, err = capfd.readouterr()
    return code, out, err


def test_new_and_run(tmp_path, monkeypatch, capfd):
    monkeypatch.chdir(tmp_path)
    assert cli(capfd, "new", "hello")[0] == 0
    assert sorted(os.listdir("hello")) == [".gitignore", "neuralese.toml", "src", "tests"]
    monkeypatch.chdir(tmp_path / "hello" / "src")  # any folder inside the project
    code, out, err = cli(capfd, "run")
    assert (code, out) == (0, "hello from hello\n"), err
    monkeypatch.chdir(tmp_path / "hello")
    code, out, _ = cli(capfd, "build")
    assert code == 0 and out.strip() == str(tmp_path / "hello" / "hello") and os.access("hello", os.X_OK)
    assert cli(capfd, "new", "hello")[0] == 1
    monkeypatch.chdir(tmp_path)
    code, _, err = cli(capfd, "run")
    assert code == 2 and "neuralese.toml" in err


LIB = """import inner

pub struct Pair { a: int, b: int }

pub fn pair(a: int, b: int) -> Pair {
    return Pair { a: a, b: b }
}

pub fn sum(p: Pair) -> int {
    return inner.add(p.a, p.b)
}
"""


def test_imports_from_a_path_dependency(tmp_path, monkeypatch, capfd):
    lib = package(str(tmp_path / "geo"), "geo", "0.3.0", src=LIB)
    write(os.path.join(lib, "src", "inner.nls"), "pub fn add(a: int, b: int) -> int { return a + b }\n")
    write(
        os.path.join(lib, "src", "shapes.nls"), "import inner\npub fn twice(x: int) -> int { return inner.add(x, x) }\n"
    )
    package(str(tmp_path / "app"), "app", deps='[dependencies]\ngeo = { path = "../geo" }\n')
    write(
        str(tmp_path / "app" / "src" / "main.nls"),
        "import geo\nimport geo.shapes\nimport util\n"
        "fn main() {\n    let p = geo.pair(2, 5)\n    print(geo.sum(p), shapes.twice(p.b), util.neg(p.a))\n}\n",
    )
    write(str(tmp_path / "app" / "src" / "util.nls"), "pub fn neg(x: int) -> int { return 0 - x }\n")
    monkeypatch.chdir(tmp_path / "app")
    code, out, err = cli(capfd, "run")
    assert (code, out) == (0, "7 10 -2\n"), err
    code, out, err = cli(capfd, "run", "src/main.nls")  # a file inside a project uses its packages too
    assert (code, out) == (0, "7 10 -2\n"), err
    assert cli(capfd, "tree")[1] == "app 0.1.0\n  geo 0.3.0\n"


def test_import_errors(tmp_path, monkeypatch, capfd):
    package(str(tmp_path / "low"), "low")
    package(str(tmp_path / "mid"), "mid", deps='[dependencies]\nlow = { path = "../low" }\n')
    package(str(tmp_path / "app"), "app", deps='[dependencies]\nmid = { path = "../mid" }\n')
    monkeypatch.chdir(tmp_path / "app")
    main_nls = str(tmp_path / "app" / "src" / "main.nls")

    write(main_nls, 'import low\nfn main() { print("x") }\n')
    code, _, err = cli(capfd, "check")
    assert code == 1 and "low is not a dependency of app; add it to [dependencies] in app's neuralese.toml" in err

    write(main_nls, "import mid\nfn main() { print(mid.hello()) }\n")
    write(str(tmp_path / "app" / "src" / "mid.nls"), 'pub fn hello() -> str { return "local" }\n')
    code, _, err = cli(capfd, "check")
    assert code == 1 and "mid.nls has the same name as the dependency mid" in err
    os.remove(str(tmp_path / "app" / "src" / "mid.nls"))

    write(main_nls, 'import low2\nfn main() { print("x") }\n')
    write(str(tmp_path / "app" / "src" / "low2.nls"), "pub fn f() -> int { return 1 }\n")
    os.rename(str(tmp_path / "app" / "src" / "low2.nls"), str(tmp_path / "app" / "src" / "low.nls"))
    write(main_nls, "import low\nfn main() { print(low.f()) }\n")
    code, _, err = cli(capfd, "check")
    assert code == 1 and "same name as the package low this project builds with" in err

    write(main_nls, 'import mid.nothing\nfn main() { print("x") }\n')
    code, _, err = cli(capfd, "check")
    assert code == 1 and "package mid has no src/nothing.nls" in err


def test_private_names_stay_private_across_packages(tmp_path, monkeypatch, capfd):
    package(str(tmp_path / "lib"), "lib", src="fn secret() -> int { return 1 }\npub fn open() -> int { return 2 }\n")
    package(str(tmp_path / "app"), "app", deps='[dependencies]\nlib = { path = "../lib" }\n')
    write(str(tmp_path / "app" / "src" / "main.nls"), "import lib\nfn main() { print(lib.secret()) }\n")
    monkeypatch.chdir(tmp_path / "app")
    code, _, err = cli(capfd, "check")
    assert code == 1 and "secret" in err and "pub" in err


def test_c_sources(tmp_path, monkeypatch, capfd):
    lib = str(tmp_path / "fast")
    write(
        os.path.join(lib, "neuralese.toml"), '[package]\nname = "fast"\nversion = "1.0.0"\nc-sources = ["c/fast.c"]\n'
    )
    write(os.path.join(lib, "c", "fast.c"), "#include <stdint.h>\nint64_t fast_triple(int64_t x) { return 3 * x; }\n")
    write(
        os.path.join(lib, "src", "fast.nls"),
        "extern fn fast_triple(x: int) -> int\npub fn triple(x: int) -> int { return fast_triple(x) }\n",
    )
    package(str(tmp_path / "app"), "app", deps='[dependencies]\nfast = { path = "../fast" }\n')
    write(str(tmp_path / "app" / "src" / "main.nls"), "import fast\nfn main() { print(fast.triple(14)) }\n")
    monkeypatch.chdir(tmp_path / "app")
    code, out, err = cli(capfd, "run")
    assert (code, out) == (0, "42\n"), err
    # A change to the C file is a new build, not a stale cached one.
    write(os.path.join(lib, "c", "fast.c"), "#include <stdint.h>\nint64_t fast_triple(int64_t x) { return 4 * x; }\n")
    assert cli(capfd, "run")[1] == "56\n"


def test_git_workflow(tmp_path, monkeypatch, capfd, env):
    env("jsonx", "1.0.0", src='pub fn version() -> str { return "1.0" }\n')
    env("jsonx", "1.2.0", src='pub fn version() -> str { return "1.2" }\n')
    monkeypatch.chdir(tmp_path)
    cli(capfd, "new", "app")
    monkeypatch.chdir(tmp_path / "app")
    write("src/main.nls", "import jsonx\nfn main() { print(jsonx.version()) }\n")

    code, out, err = cli(capfd, "add", "jsonx", "--git", env.url("jsonx"))
    assert (code, out) == (0, "added jsonx 1.2.0\n"), err  # with no --version, the newest tag
    assert f'jsonx = {{ git = "{env.url("jsonx")}", version = "1.2.0" }}' in open("neuralese.toml").read()
    assert cli(capfd, "run")[1] == "1.2\n"
    assert cli(capfd, "fetch", "--locked")[:2] == (0, "1 package locked\n")

    # A failed add leaves the manifest as it was.
    before = open("neuralese.toml").read()
    code, _, err = cli(capfd, "add", "nothere", "--git", "https://example.test/nothere", "--version", "1.0")
    assert code == 1 and "git ls-remote failed" in err and open("neuralese.toml").read() == before

    # vendor/ makes builds work with no cache and no remote.
    assert cli(capfd, "vendor")[1] == "vendored 1 package into vendor/\n"
    shutil.rmtree(tmp_path / "home")
    shutil.rmtree(tmp_path / "remotes")
    assert cli(capfd, "run", "--locked")[1] == "1.2\n"

    assert cli(capfd, "remove", "jsonx")[:2] == (0, "removed jsonx\n")
    assert "jsonx" not in open("neuralese.toml").read() and "jsonx" not in open("neuralese.lock").read()
    code, _, err = cli(capfd, "remove", "jsonx")
    assert code == 1 and "not a dependency" in err


def test_test_command_and_dev_dependencies(tmp_path, monkeypatch, capfd):
    package(
        str(tmp_path / "check"),
        "check",
        src="pub fn equal(a: int, b: int) {\n"
        '    if a != b {\n        panic("expected " + str(a) + " to equal " + str(b))\n    }\n}\n',
    )
    monkeypatch.chdir(tmp_path)
    cli(capfd, "new", "app")
    monkeypatch.chdir(tmp_path / "app")
    assert cli(capfd, "test")[1].startswith("no tests")
    assert cli(capfd, "add", "check", "--path", "../check", "--dev")[0] == 0
    write("src/calc.nls", "pub fn double(x: int) -> int { return x * 2 }\n")
    write("tests/a_good.nls", "import calc\nimport check\nfn main() { check.equal(calc.double(4), 8) }\n")
    write("tests/b_bad.nls", "import calc\nimport check\nfn main() { check.equal(calc.double(4), 9) }\n")
    code, out, _ = cli(capfd, "test")
    assert code == 1
    assert "ok   a_good.nls" in out and "FAIL b_bad.nls (exit code 101)" in out and "1 passed, 1 failed" in out
    # Dev dependencies are not there for the program itself.
    write("src/main.nls", "import check\nfn main() { check.equal(1, 1) }\n")
    code, _, err = cli(capfd, "check")
    assert code == 1 and "cannot find module check" in err
