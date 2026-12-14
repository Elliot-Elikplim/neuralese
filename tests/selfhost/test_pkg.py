"""The package tools ported to Neuralese (compiler/toml.nls, semver.nls, manifest.nls, lockfile.nls,
pkgsrc.nls) against src/neuralese/pkg: the same values, the same
written form and the same errors."""

import json
import os
import shutil

import pytest

from neuralese.pkg import PackageError, lock, manifest, source, toml
from neuralese.pkg.semver import Requirement, Version
from pkgsupport import make_env
from selfhost.test_driver import nlsc

GOOD = [
    '# c\n[package]\nname = "a" # trailing\nversion = "1.0.0"\nlist = [1, 2,\n  3]\nflag = true\n'
    '[deps]\nx = { git = "https://h/x", version = "1.2" }\n"quoted key" = "a\\tb\\u00e9"\n'
    '[[pkg]]\nname = "p"\n[[pkg]]\nname = "q"\na.b = 1\n',
    "",
    "\n\n# only a comment\n",
    'a = "x"\r\nb = 2\r\n',
    "n = -12_000\np = +7\nz = 0\nb = false\n",
    'e = ""\nq = "\\"\\\\\\n\\t\\r"\nu = "caf\\u00E9 \\u0001"\nraw = "é 😀"\n',
    'arr = []\nnest = [[1, 2], ["a"], []]\ntrail = [1, 2, ]\n',
    "t = {}\nu = { a = 1, b.c = { d = true } }\n",
    "[a.b.c]\nx = 1\n[a]\ny = 2\n[a.b]\nz = 3\n",
    '[ "spaced" . key ]\nk-1_x = 1\n',
    "[[a]]\n[[a]]\nx = 1\n[[b.c]]\ny = 2\n",
    "x = 1 # c\n[t] # c\n[[u]] # c\n",
    "list = [ # c\n  1, # c\n  2\n]\n",
    "x=1\ny\t=\t2\n",
]

BAD = [
    'a = "x"\na = "y"\n',
    "a = \n",
    "[t]\n[t]\n",
    'a = "unterminated\n',
    "a = [1,\n",
    "a = 1 2\n",
    "= 1\n",
    "a 1\n",
    "[t\n",
    "[[t]\n",
    "[[t]]\n[t]\n",
    "a = 1\n[a]\n",
    "a = 1\na.b = 2\n",
    "x = { a = 1 b = 2 }\n",
    "x = { a = 1, a = 2 }\n",
    'x = "\\q"\n',
    'x = "\\u12"\n',
    'x = "\\é"\n',
    "x = nope\n",
    "x = [1 2]\n",
    "\n\n\nx = \n",
    "a = 1\n[[a]]\n",
    "x = { a = 1,\n b = 2 }\n",
]


def nls_toml(tmp, text):
    p = tmp / "t.toml"
    p.write_text(text, newline="")
    r = nlsc(tmp, "toml", "t.toml")
    assert r.returncode == 0, r.stderr
    return r.stdout[:-1]


def pairs(text):
    return json.loads(text, object_pairs_hook=list)


@pytest.mark.parametrize("text", GOOD)
def test_toml_reads_the_same(tmp_path, text):
    want = toml.loads(text, "t.toml")
    got_json, got_written = nls_toml(tmp_path, text).split("\n")
    assert pairs(got_json) == pairs(json.dumps(want))
    assert got_written == toml.value(want)


@pytest.mark.parametrize("text", BAD)
def test_toml_errors_the_same(tmp_path, text):
    with pytest.raises(PackageError) as e:
        toml.loads(text, "t.toml")
    assert nls_toml(tmp_path, text) == "error\t" + str(e.value)


VERSIONS = [
    "1.2.3",
    "0.0.0",
    " 1.10.0\t",
    "\u00a01.0.0\u3000",
    "1.x",
    "v1.2.3",
    "1.2.3.4",
    "01.2.3",
    "1.2",
    "",
    "1..2",
    "1.2.3.",
    "-1.2.3",
    "1.2.3 4",
    "caf\u00e9",
    "it's",
    "18446744073709551616.0.0",
]
REQUIREMENTS = [
    "1.2",
    "1",
    "0.3.1",
    "=1.2.3",
    " = 1.2.3 ",
    "=1.2",
    "1.x",
    "v1.2.3",
    "1.2.3.4",
    "01.2.3",
    ">=1.0",
    "",
    "=",
    "0",
    "0.0",
    "1.2.",
    "99999999999999999999",
]
CHECKS = [
    "1.2\t1.2.0",
    "1.2\t1.9.9",
    "1.2\t1.1.9",
    "1.2\t2.0.0",
    "0.3.1\t0.3.4",
    "0.3.1\t0.4.0",
    "0.3.1\t0.3.0",
    "=1.2.3\t1.2.3",
    "=1.2.3\t1.2.4",
    "0\t0.0.5",
    "0\t0.1.0",
    "0.0\t0.0.9",
    "2\t2.7.1",
    "2\t3.0.0",
]


def py_semver(line):
    kind, rest = line[0], line[2:]
    try:
        if kind == "v":
            return str(Version.parse(rest))
        if kind == "r":
            return str(Requirement.parse(rest))
        req, ver = rest.split("\t")
        return "true" if Requirement.parse(req).allows(Version.parse(ver)) else "false"
    except PackageError as e:
        return f"error\t{e}"


def test_semver_the_same(tmp_path):
    lines = [f"v {v}" for v in VERSIONS] + [f"r {r}" for r in REQUIREMENTS] + [f"a {c}" for c in CHECKS]
    (tmp_path / "s.txt").write_text("\n".join(lines) + "\n")
    r = nlsc(tmp_path, "semver", "s.txt")
    assert r.returncode == 0, r.stderr
    got = r.stdout[:-1].split("\n")
    want = [py_semver(line) for line in lines]
    # Past 64 bits nlsc reports the number as too large, where Python reads it.
    for i, line in enumerate(lines):
        if "18446744073709551616" in line or "99999999999999999999" in line:
            assert got[i].endswith("has a number too large for 64 bits")
            got[i] = want[i]
    assert got == want


HEAD = '[package]\nname = "app"\nversion = "1.0.0"\n'
MANIFESTS = [
    HEAD,
    HEAD + 'neuralese = "0.1"\nc-sources = ["c/a.c", "./b.c"]\n',
    HEAD + "neuralese = 3\n",
    HEAD + '[dependencies]\nx = { path = "../x" }\ny = { git = "https://h/y", version = "1.2" }\n'
    'z = { git = "https://h/z", rev = "abcdef0" }\n[dev-dependencies]\nw = { path = "/abs/w/../w2" }\n',
    HEAD + '[dependencies]\nv = { git = "https://h/v", version = 2 }\n',
    "",
    'name = "x"\n',
    "package = 1\n",
    HEAD + "[other]\n[more]\n",
    HEAD + "zeta = 1\nalpha = 2\n",
    '[package]\nname = "app"\n',
    '[package]\nname = "App"\nversion = "1.0.0"\n',
    '[package]\nname = 5\nversion = "1.0.0"\n',
    '[package]\nname = "std"\nversion = "1.0.0"\n',
    '[package]\nname = "app"\nversion = "1.0"\n',
    '[package]\nname = "app"\nversion = true\n',
    HEAD + 'c-sources = ["../out.c"]\n',
    HEAD + 'c-sources = ["a.h"]\n',
    HEAD + 'c-sources = "a.c"\n',
    HEAD + "dependencies = 1\n",
    HEAD + '[dependencies]\nBad = { path = "x" }\n',
    HEAD + '[dependencies]\nx = "1.2"\n',
    HEAD + "[dependencies]\nx = 3\n",
    HEAD + '[dependencies]\nx = { path = "x", zz = 1, aa = 2 }\n',
    HEAD + '[dependencies]\nx = { git = "https://h/x", path = "x" }\n',
    HEAD + "[dependencies]\nx = {}\n",
    HEAD + '[dependencies]\nx = { path = "x", version = "1" }\n',
    HEAD + '[dependencies]\nx = { git = "http://h/x", version = "1" }\n',
    HEAD + '[dependencies]\nx = { git = 4, version = "1" }\n',
    HEAD + '[dependencies]\nx = { git = "https://h/x" }\n',
    HEAD + '[dependencies]\nx = { git = "https://h/x", version = "1", rev = "abcdef0" }\n',
    HEAD + '[dependencies]\nx = { git = "https://h/x", rev = "ABCDEF0" }\n',
    HEAD + '[dependencies]\nx = { git = "https://h/x", version = ">1" }\n',
    HEAD + '[dependencies]\nx = { path = "x" }\n[dev-dependencies]\nx = { path = "y" }\n',
    HEAD + "[dev-dependencies]\nd = 1\n",
    "[package\n",
]


def py_manifest(root):
    try:
        m = manifest.read(str(root))
    except PackageError as e:
        return f"error\t{e}"
    return {
        "root": m.root,
        "name": m.name,
        "version": str(m.version),
        "neuralese": m.neuralese,
        "deps": [[n, d.describe()] for n, d in m.deps.items()],
        "dev_deps": [[n, d.describe()] for n, d in m.dev_deps.items()],
        "c_sources": m.c_sources,
        "src": m.src,
    }


@pytest.mark.parametrize("text", MANIFESTS)
def test_manifest_reads_the_same(tmp_path, text):
    root = tmp_path / "pkg"
    root.mkdir()
    if text:
        (root / "neuralese.toml").write_text(text)
    r = nlsc(tmp_path, "manifest", str(root))
    assert r.returncode == 0, r.stderr
    got = r.stdout[:-1]
    want = py_manifest(root)
    if isinstance(want, str):
        assert got == want
    else:
        assert pairs(got) == pairs(json.dumps(want))


FILE = '[package]\nname = "app"\nversion = "1.0.0"\n\n[dependencies]\nold = { path = "../old" }\n  b = { path = "b" }\n\n# end\n'
EDITS = [
    ("x", False, '{ path = "../x" }'),
    ("old", False, '{ git = "https://h/old", version = "2" }'),
    ("b", False, "-"),
    ("x", False, "-"),
    ("t", True, '{ path = "t" }'),
    ("t", True, "-"),
]
FILES = [
    FILE,
    '[package]\nname = "app"\nversion = "1.0.0"\n',
    '[package]\nname = "app"\nversion = "1.0.0"\n\n',
    '[package]\r\nname = "app"\r\n[dependencies]\r\n\r\n[dev-dependencies]\r\nt = { path = "u" }\r\n',
    "",
    "[dependencies] \n x=1\n[tail]\n",
]


@pytest.mark.parametrize("before", FILES)
@pytest.mark.parametrize("name,dev,spec", EDITS)
def test_dependency_lines_the_same(tmp_path, before, name, dev, spec):
    for side in ("py", "nls"):
        (tmp_path / side).mkdir()
        (tmp_path / side / "neuralese.toml").write_text(before, newline="")
    want_spec = None if spec == "-" else toml.loads("v = " + spec, "spec")["v"]
    manifest.write_dependency(str(tmp_path / "py"), name, want_spec, dev)
    r = nlsc(tmp_path, "setdep", str(tmp_path / "nls"), name, "dev" if dev else "main", spec)
    assert (r.returncode, r.stdout) == (0, "ok\n"), r.stderr
    want = (tmp_path / "py" / "neuralese.toml").read_bytes()
    assert (tmp_path / "nls" / "neuralese.toml").read_bytes() == want


PKG = '[[package]]\nname = "b"\nversion = "1.2.0"\nsource = "git+https://h/b"\n'
LOCKS = [
    None,
    "",
    'inputs = "abc"\n',
    'inputs = "abc"\n\n' + PKG + 'commit = "c0ffee1"\nhash = "h1"\ndependencies = ["z", "a"]\n\n'
    '[[package]]\nname = "a"\nversion = "0.1.0"\nsource = "path+../a"\n',
    PKG,
    '[[package]]\nversion = "1.0.0"\nsource = "x"\n',
    '[[package]]\nname = "a"\nsource = "x"\n',
    '[[package]]\nname = "a"\nversion = "1.0.0"\n',
    '[[package]]\nname = "a"\nversion = "1.0"\nsource = "x"\n',
    "inputs = [\n",
]
# Wrong types: lock.py's message is a Python error (or it stops with an exception), so only the wording around it is
# compared.
DAMAGED = [
    '[package]\nname = "a"\n',
    "package = 3\n",
    "package = [1]\n",
    '[[package]]\nname = 1\nversion = "1.0.0"\nsource = "x"\n',
    '[[package]]\nname = "a"\nversion = "1.0.0"\nsource = "x"\ndependencies = 2\n',
]


def py_lock(root):
    try:
        lk = lock.read(str(root))
    except PackageError as e:
        return f"error\t{e}"
    if lk is None:
        return None
    return {
        "inputs": lk.inputs,
        "packages": [
            [n, str(e.version), e.source, e.commit, e.hash, e.dependencies, e.git, e.path]
            for n, e in lk.packages.items()
        ],
    }


@pytest.mark.parametrize("text", LOCKS)
def test_lock_reads_and_writes_the_same(tmp_path, text):
    for side in ("py", "nls"):
        (tmp_path / side).mkdir()
        if text is not None:
            (tmp_path / side / "neuralese.lock").write_text(text)
    want = py_lock(tmp_path / "py")
    got = nlsc(tmp_path, "relock", str(tmp_path / "nls"))
    assert got.returncode == 0, got.stderr
    if isinstance(want, str):
        assert got.stdout[:-1] == want.replace(str(tmp_path / "py"), str(tmp_path / "nls"))
        return
    assert pairs(got.stdout[:-1]) == pairs(json.dumps(want))
    if want is not None:
        lock.write(str(tmp_path / "py"), lock.read(str(tmp_path / "py")))
        assert (tmp_path / "nls" / "neuralese.lock").read_bytes() == (tmp_path / "py" / "neuralese.lock").read_bytes()


@pytest.mark.parametrize("text", DAMAGED)
def test_lock_damaged(tmp_path, text):
    (tmp_path / "neuralese.lock").write_text(text)
    got = nlsc(tmp_path, "lock", str(tmp_path)).stdout[:-1]
    assert got.startswith(f"error\t{tmp_path / 'neuralese.lock'} is damaged (")
    assert got.endswith("); delete it and run neuralese fetch")


@pytest.fixture
def env(tmp_path, monkeypatch):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    return make_env(tmp_path, monkeypatch)


def pkgsrc(tmp_path, *args):
    r = nlsc(tmp_path, "pkgsrc", *args)
    assert r.returncode == 0, r.stderr
    return r.stdout[:-1]


def test_tags_the_same(tmp_path, env):
    first = env("a", "0.1.0")
    env("a", "0.2.0")
    env("a", "1.10.3")
    env.git("tag", "v01.2.3", first, cwd=tmp_path / "work" / "a")
    env.git("tag", "v1.2", first, cwd=tmp_path / "work" / "a")
    env.git("tag", "release", first, cwd=tmp_path / "work" / "a")
    env.git("push", "-q", "origin", "--tags", cwd=tmp_path / "work" / "a")
    want = [[str(v), c] for v, c in source.tags(env.url("a")).items()]
    assert len(want) == 3
    assert json.loads(pkgsrc(tmp_path, "tags", env.url("a"))) == want
    with pytest.raises(PackageError) as e:
        source.tags(env.url("missing"))
    assert pkgsrc(tmp_path, "tags", env.url("missing")) == f"error\t{e.value}"


def test_tree_hash_the_same(tmp_path):
    root = tmp_path / "t"
    for rel, data in [("a.txt", b"one"), ("src/b.nls", b"x\0y\xff"), ("src/deep/c", b""), ("sub/.git", b"gitfile")]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    (root / ".git" / "objects").mkdir(parents=True)
    (root / ".git" / "HEAD").write_text("ref")
    (root / "src" / "deep" / ".git").mkdir()
    (root / "src" / "deep" / ".git" / "x").write_text("left out")
    want = source.tree_hash(str(root))
    assert pkgsrc(tmp_path, "hash", str(root)) == want
    assert pkgsrc(tmp_path, "hash", str(root) + "/") == want
    os.symlink("a.txt", root / "src" / "link")
    with pytest.raises(PackageError) as e:
        source.tree_hash(str(root))
    assert pkgsrc(tmp_path, "hash", str(root)) == f"error\t{e.value}"


def fetch_both(tmp_path, monkeypatch, name, url, commit, tag, version):
    """source.fetch and store under one NEURALESE_HOME, nlsc pkgsrc fetch under another; both results."""
    monkeypatch.setenv("NEURALESE_HOME", str(tmp_path / "py-home"))
    try:
        folder, full = source.fetch(name, url, commit, None if tag == "-" else source.Version.parse(tag))
        dest = source.store(folder, name, source.Version.parse(version), full)
        want = [os.path.relpath(dest, tmp_path / "py-home"), full, source.tree_hash(dest)]
    except PackageError as e:
        want = f"error\t{e}"
    monkeypatch.setenv("NEURALESE_HOME", str(tmp_path / "nls-home"))
    got = pkgsrc(tmp_path, "fetch", name, url, commit or "-", tag, version)
    if not got.startswith("error\t"):
        dest, full = json.loads(got)
        assert not any(os.stat(os.path.join(d, n)).st_mode & 0o222 for d, _, ns in os.walk(dest) for n in ns)
        assert os.listdir(tmp_path / "nls-home" / "tmp") == []
        got = [os.path.relpath(dest, tmp_path / "nls-home"), full, source.tree_hash(dest)]
    return got, want


def test_fetch_the_same(tmp_path, env, monkeypatch):
    c1 = env("a", "1.0.0")
    c2 = env("a", "1.1.0", tag=False)
    url = env.url("a")
    for commit, tag in [
        (None, "1.0.0"),
        (c1, "1.0.0"),
        (c2, "-"),
        (c2[:10], "-"),
        ("f" * 40, "-"),
        ("abcdef1", "-"),
        (None, "9.9.9"),
    ]:
        got, want = fetch_both(tmp_path, monkeypatch, "a", url, commit, tag, "1.0.0")
        assert got == want, (commit, tag)
    env("a", "1.0.0", src='fn hello() -> str { return "moved" }\n')
    got, want = fetch_both(tmp_path, monkeypatch, "a", url, c1, "1.0.0", "1.0.0")
    assert got == want and "a published tag was moved" in want
