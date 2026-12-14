"""The package library: TOML subset, versions, manifests, the lock file and resolution over path and git sources.

Git sources are https only. The tests serve local bare repositories under https://example.test/ by pointing git's
url.<base>.insteadOf at a temporary folder, so nothing goes over the network.
"""

import os
import stat

import pytest

from neuralese.pkg import PackageError, Project, find_project, lock, manifest, toml
from neuralese.pkg.semver import Requirement, Version
from pkgsupport import dep, package, write


def test_toml_subset():
    data = toml.loads(
        '# c\n[package]\nname = "a" # trailing\nversion = "1.0.0"\nlist = [1, 2,\n  3]\nflag = true\n'
        '[deps]\nx = { git = "https://h/x", version = "1.2" }\n"quoted key" = "a\\tb\\u00e9"\n'
        '[[pkg]]\nname = "p"\n[[pkg]]\nname = "q"\na.b = 1\n',
        "t.toml",
    )
    assert data["package"] == {"name": "a", "version": "1.0.0", "list": [1, 2, 3], "flag": True}
    assert data["deps"]["x"] == {"git": "https://h/x", "version": "1.2"}
    assert data["deps"]["quoted key"] == "a\tbé"
    assert data["pkg"] == [{"name": "p"}, {"name": "q", "a": {"b": 1}}]
    for bad in ['a = "x"\na = "y"\n', "a = \n", "[t]\n[t]\n", 'a = "unterminated\n', "a = [1,\n"]:
        with pytest.raises(PackageError, match="t.toml, line"):
            toml.loads(bad, "t.toml")
    assert toml.loads(toml.value({"s": 'q"\n', "n": [1, True]}).join(["v = ", ""]), "x") == {
        "v": {"s": 'q"\n', "n": [1, True]}
    }


def test_versions_and_requirements():
    assert Version.parse("1.2.3") < Version.parse("1.10.0")
    assert str(Version.parse("0.4.1")) == "0.4.1"
    r = Requirement.parse("1.2")
    assert r.allows(Version.parse("1.2.0")) and r.allows(Version.parse("1.9.9"))
    assert not r.allows(Version.parse("1.1.9")) and not r.allows(Version.parse("2.0.0"))
    z = Requirement.parse("0.3.1")
    assert z.allows(Version.parse("0.3.4")) and not z.allows(Version.parse("0.4.0"))
    e = Requirement.parse("=1.2.3")
    assert e.allows(Version.parse("1.2.3")) and not e.allows(Version.parse("1.2.4"))
    for bad in ["1.x", "v1.2.3", "1.2.3.4", "01.2.3", ">=1.0"]:
        with pytest.raises(PackageError):
            Requirement.parse(bad)


@pytest.mark.parametrize(
    "deps, message",
    [
        ('[dependencies]\nx = "1.0"\n', "names only a version"),
        ('[dependencies]\nx = { git = "http://h/x", version = "1.0" }\n', "https"),
        ('[dependencies]\nx = { git = "https://h/x" }\n', "exactly one of version or rev"),
        ('[dependencies]\nx = { path = "../x", git = "https://h/x" }\n', "exactly one of git or path"),
        ('[dependencies]\nx = { git = "https://h/x", rev = "main" }\n', "commit hash"),
        ('[dependencies]\nX = { path = "../x" }\n', "lowercase"),
        ('[dependencies]\nx = { path = "../x" }\n[dev-dependencies]\nx = { path = "../x" }\n', "both"),
        ("[extra]\n", "unknown tables"),
    ],
)
def test_manifest_errors(tmp_path, deps, message):
    package(str(tmp_path), "app", deps=deps)
    with pytest.raises(PackageError, match=message):
        manifest.read(str(tmp_path))


def test_manifest_c_sources_stay_inside(tmp_path):
    write(str(tmp_path / "neuralese.toml"), '[package]\nname = "a"\nversion = "1.0.0"\nc-sources = ["../x.c"]\n')
    with pytest.raises(PackageError, match="inside the package"):
        manifest.read(str(tmp_path))


def test_write_dependency_keeps_the_rest(tmp_path):
    package(str(tmp_path), "app", deps='# my deps\n[dependencies]\nb = { path = "../b" }\n\n[dev-dependencies]\n')
    manifest.write_dependency(str(tmp_path), "c", {"git": "https://h/c", "version": "1.0"})
    manifest.write_dependency(str(tmp_path), "b", None)
    text = open(tmp_path / "neuralese.toml").read()
    assert "# my deps" in text and "b =" not in text
    assert 'c = { git = "https://h/c", version = "1.0" }' in text
    assert list(manifest.read(str(tmp_path)).deps) == ["c"]


def test_find_project(tmp_path):
    package(str(tmp_path / "app"), "app")
    (tmp_path / "app" / "src" / "deep").mkdir()
    assert find_project(str(tmp_path / "app" / "src" / "deep")) == str(tmp_path / "app")
    assert find_project(str(tmp_path)) is None


def test_path_dependencies(tmp_path, env):
    package(str(tmp_path / "util"), "util", "0.2.0")
    package(str(tmp_path / "lib"), "lib", "1.0.0", '[dependencies]\nutil = { path = "../util" }\n')
    package(str(tmp_path / "app"), "app", deps='[dependencies]\nlib = { path = "../lib" }\n')
    pk = Project(str(tmp_path / "app")).packages()
    assert sorted(pk.by_name) == ["app", "lib", "util"]
    assert pk.by_name["lib"].deps == ["util"] and pk.root.deps == ["lib"]
    lk = lock.read(str(tmp_path / "app"))
    assert lk.packages["util"].source == "path+../util" and lk.packages["util"].hash == ""


def test_git_dependency_locks_and_verifies(tmp_path, env):
    first = env("jsonx", "1.0.0")
    env("jsonx", "1.1.0")
    package(str(tmp_path / "app"), "app", deps="[dependencies]\n" + dep(env, "jsonx", "1.0"))
    proj = Project(str(tmp_path / "app"))
    pk = proj.packages()
    # Minimal version selection: the lowest version that meets the requirement, not the newest.
    assert pk.by_name["jsonx"].version == Version.parse("1.0.0")
    e = lock.read(proj.root).packages["jsonx"]
    assert e.commit == first and e.hash.startswith("sha256:") and e.source == "git+" + env.url("jsonx")
    assert os.path.isfile(os.path.join(pk.by_name["jsonx"].src, "jsonx.nls"))
    mode = os.stat(os.path.join(pk.by_name["jsonx"].src, "jsonx.nls")).st_mode
    assert not mode & stat.S_IWUSR

    # A lock that matches the manifest is used as it is, so --locked succeeds.
    before = open(os.path.join(proj.root, "neuralese.lock")).read()
    Project(proj.root).packages(locked=True)
    assert open(os.path.join(proj.root, "neuralese.lock")).read() == before

    # Files changed in the cache are caught.
    f = os.path.join(pk.by_name["jsonx"].src, "jsonx.nls")
    os.chmod(f, 0o644)
    write(f, 'fn hello() -> str { return "changed" }\n')
    with pytest.raises(PackageError, match="do not match the hash"):
        Project(proj.root).packages()


def test_locked_refuses_a_stale_lock(tmp_path, env):
    env("jsonx", "1.0.0")
    package(str(tmp_path / "app"), "app")
    with pytest.raises(PackageError, match="no neuralese.lock"):
        Project(str(tmp_path / "app")).packages(locked=True)
    Project(str(tmp_path / "app")).packages()
    manifest.write_dependency(str(tmp_path / "app"), "jsonx", {"git": env.url("jsonx"), "version": "1.0"})
    with pytest.raises(PackageError, match="does not match"):
        Project(str(tmp_path / "app")).packages(locked=True)


def test_moved_tag_is_refused(tmp_path, env):
    env("jsonx", "1.0.0")
    package(str(tmp_path / "app"), "app", deps="[dependencies]\n" + dep(env, "jsonx", "1.0"))
    Project(str(tmp_path / "app")).packages()
    env("jsonx", "1.0.0", src='fn hello() -> str { return "other" }\n')  # same tag, new commit
    lk = lock.read(str(tmp_path / "app"))
    lk.inputs = "stale"  # force a fresh resolution against the remote
    lock.write(str(tmp_path / "app"), lk)
    with pytest.raises(PackageError, match="a published tag was moved"):
        Project(str(tmp_path / "app")).packages()


def test_minimal_version_selection_takes_the_highest_minimum(tmp_path, env):
    for v in ["1.0.0", "1.1.0", "1.2.0", "1.3.0"]:
        env("base", v)
    env("left", "1.0.0", "[dependencies]\n" + dep(env, "base", "1.1"))
    env("right", "1.0.0", "[dependencies]\n" + dep(env, "base", "1.2"))
    package(
        str(tmp_path / "app"),
        "app",
        deps="[dependencies]\n" + dep(env, "left", "1.0") + dep(env, "right", "1.0") + dep(env, "base", "1.0"),
    )
    proj = Project(str(tmp_path / "app"))
    pk = proj.packages()
    assert pk.by_name["base"].version == Version.parse("1.2.0")
    assert sorted(pk.by_name["left"].deps) == ["base"]
    assert proj.tree() == [
        "app 0.1.0",
        "  base 1.2.0",
        "  left 1.0.0",
        "    base 1.2.0 (shown above)",
        "  right 1.0.0",
        "    base 1.2.0 (shown above)",
    ]


def test_incompatible_major_versions(tmp_path, env):
    env("base", "1.0.0")
    env("base", "2.0.0")
    env("left", "1.0.0", "[dependencies]\n" + dep(env, "base", "2.0"))
    package(str(tmp_path / "app"), "app", deps="[dependencies]\n" + dep(env, "left", "1.0") + dep(env, "base", "1.0"))
    with pytest.raises(PackageError, match="incompatible versions: .*1.0.0 by app.*2.0.0 by left"):
        Project(str(tmp_path / "app")).packages()


def test_missing_version_and_wrong_name(tmp_path, env):
    env("base", "1.0.0")
    package(str(tmp_path / "app"), "app", deps="[dependencies]\n" + dep(env, "base", "1.4"))
    with pytest.raises(PackageError, match="needs base 1.4.0, but .* has 1.0.0"):
        Project(str(tmp_path / "app")).packages()
    package(
        str(tmp_path / "app2"),
        "app2",
        deps=f'[dependencies]\nother = {{ git = "{env.url("base")}", version = "1.0" }}\n',
    )
    with pytest.raises(PackageError, match="named base"):
        Project(str(tmp_path / "app2")).packages()


def test_git_package_cannot_use_paths(tmp_path, env):
    env("bad", "1.0.0", '[dependencies]\nx = { path = "../x" }\n')
    package(str(tmp_path / "app"), "app", deps="[dependencies]\n" + dep(env, "bad", "1.0"))
    with pytest.raises(PackageError, match="only the project and its path dependencies may use paths"):
        Project(str(tmp_path / "app")).packages()


def test_rev_dependency_and_project_path_override(tmp_path, env):
    commit = env("base", "1.5.0", tag=False)
    env("left", "1.0.0", "[dependencies]\n" + dep(env, "base", "1.0"))
    package(
        str(tmp_path / "app"),
        "app",
        deps=f'[dependencies]\nbase = {{ git = "{env.url("base")}", rev = "{commit[:10]}" }}\n',
    )
    pk = Project(str(tmp_path / "app")).packages()
    assert pk.by_name["base"].version == Version.parse("1.5.0")
    assert lock.read(str(tmp_path / "app")).packages["base"].commit == commit
    # The project's own path dependency replaces that package everywhere in the graph.
    package(str(tmp_path / "base"), "base", "1.9.0")
    package(
        str(tmp_path / "app3"), "app3", deps='[dependencies]\nbase = { path = "../base" }\n' + dep(env, "left", "1.0")
    )
    pk = Project(str(tmp_path / "app3")).packages()
    assert pk.by_name["base"].root == str(tmp_path / "base")


def test_dev_dependencies_only_in_dev_builds(tmp_path, env):
    package(str(tmp_path / "check"), "check")
    package(str(tmp_path / "app"), "app", deps='[dev-dependencies]\ncheck = { path = "../check" }\n')
    proj = Project(str(tmp_path / "app"))
    assert "check" not in proj.packages().by_name
    assert "check" in proj.packages(dev=True).by_name
