"""The project resolver ported to Neuralese (compiler/project.nls, `nlsc project`) against src/neuralese/pkg/project.py:
the same lock file byte for byte, the same packages, the same tree and the same errors. Each case is set up twice,
in two folders with their own package cache, and resolved once by each."""

import os
import shutil

import pytest

from neuralese.compiler import selfhost
from neuralese.pkg import PackageError, Project
from pkgsupport import dep, make_env, package

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or selfhost.source_dir() is None, reason="needs git and the self-hosted compiler"
)


def resolve(root, compiler, monkeypatch, home, action):
    monkeypatch.setenv("NEURALESE_COMPILER", compiler)
    monkeypatch.setenv("NEURALESE_HOME", home)
    p = Project(root)
    assert p.self_hosted == (compiler == "self")
    try:
        if action == "tree":
            got = p.tree()
        elif action == "vendor":
            got = p.vendor()
        else:
            pk = p.packages(dev=action == "dev")

            def rel(x):
                return "HOME" + x[len(home) :] if x.startswith(home) else os.path.relpath(x, root)

            got = {
                n: (str(q.version), rel(q.root), rel(q.src), sorted(q.deps), q.c_sources) for n, q in pk.by_name.items()
            }
            got["(root)"] = pk.root.name
    except PackageError as e:
        return ("error", str(e).replace(home, "HOME"))
    lock = os.path.join(root, "neuralese.lock")
    return got, open(lock).read() if os.path.isfile(lock) else None


def twice(tmp_path, monkeypatch, setup, action="packages"):
    env = make_env(tmp_path, monkeypatch)
    setup(env, str(tmp_path / "a"))
    shutil.copytree(tmp_path / "a", tmp_path / "b", symlinks=True)
    py = resolve(str(tmp_path / "a" / "app"), "python", monkeypatch, str(tmp_path / "home-py"), action)
    nl = resolve(str(tmp_path / "b" / "app"), "self", monkeypatch, str(tmp_path / "home-nl"), action)
    assert nl == py
    return nl


def paths(env, d):
    package(f"{d}/util", "util", "0.2.0")
    package(f"{d}/lib", "lib", "1.0.0", '[dependencies]\nutil = { path = "../util" }\n')
    package(f"{d}/check", "check")
    package(
        f"{d}/app",
        "app",
        deps='[dependencies]\nlib = { path = "../lib" }\n[dev-dependencies]\ncheck = { path = "../check" }\n',
    )


def mvs(env, d):
    for v in ["1.0.0", "1.1.0", "1.2.0", "1.3.0"]:
        env("base", v)
    env("left", "1.0.0", "[dependencies]\n" + dep(env, "base", "1.1"))
    env("right", "1.0.0", "[dependencies]\n" + dep(env, "base", "1.2"))
    package(
        f"{d}/app",
        "app",
        deps="[dependencies]\n" + dep(env, "left", "1.0") + dep(env, "right", "1.0") + dep(env, "base", "1.0"),
    )


def rev(env, d):
    commit = env("base", "1.5.0", tag=False)
    package(f"{d}/app", "app", deps=f'[dependencies]\nbase = {{ git = "{env.url("base")}", rev = "{commit[:10]}" }}\n')


def override(env, d):
    env("base", "1.0.0")
    env("left", "1.0.0", "[dependencies]\n" + dep(env, "base", "1.0"))
    package(f"{d}/base", "base", "1.9.0")
    package(f"{d}/app", "app", deps='[dependencies]\nbase = { path = "../base" }\n' + dep(env, "left", "1.0"))


def incompatible(env, d):
    env("base", "1.0.0")
    env("base", "2.0.0")
    env("left", "1.0.0", "[dependencies]\n" + dep(env, "base", "2.0"))
    package(f"{d}/app", "app", deps="[dependencies]\n" + dep(env, "left", "1.0") + dep(env, "base", "1.0"))


def missing(env, d):
    env("base", "1.0.0")
    package(f"{d}/app", "app", deps="[dependencies]\n" + dep(env, "base", "1.4"))


def wrong_name(env, d):
    env("base", "1.0.0")
    package(f"{d}/app", "app", deps=f'[dependencies]\nother = {{ git = "{env.url("base")}", version = "1.0" }}\n')


def git_path(env, d):
    env("bad", "1.0.0", '[dependencies]\nx = { path = "../x" }\n')
    package(f"{d}/app", "app", deps="[dependencies]\n" + dep(env, "bad", "1.0"))


@pytest.mark.parametrize("action", ["packages", "dev", "tree"])
def test_path_dependencies(tmp_path, monkeypatch, action):
    got, lock = twice(tmp_path, monkeypatch, paths, action)
    assert "path+../util" in lock


@pytest.mark.parametrize("action", ["packages", "tree", "vendor"])
def test_minimal_version_selection(tmp_path, monkeypatch, action):
    got, lock = twice(tmp_path, monkeypatch, mvs, action)
    assert 'version = "1.2.0"' in lock


def test_rev_dependency(tmp_path, monkeypatch):
    got, _ = twice(tmp_path, monkeypatch, rev)
    assert got["base"][0] == "1.5.0"


def test_project_path_overrides_a_git_package(tmp_path, monkeypatch):
    got, _ = twice(tmp_path, monkeypatch, override)
    assert got["base"][:2] == ("1.9.0", "../base")


@pytest.mark.parametrize(
    "setup, message",
    [
        (incompatible, "incompatible versions"),
        (missing, "needs base 1.4.0"),
        (wrong_name, "named base"),
        (git_path, "only the project and its path dependencies may use paths"),
    ],
)
def test_errors(tmp_path, monkeypatch, setup, message):
    got = twice(tmp_path, monkeypatch, setup)
    assert got[0] == "error" and message in got[1]
