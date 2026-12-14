"""A project: its manifest, the resolved package graph (minimal version selection), fetching and the lock file.

The commands resolve, fetch, vendor and list packages with the self-hosted compiler (`nlsc project`, ported to
compiler/project.nls) whenever it is available, as compile_c chooses; this module is the reference the tests compare
it with, and what runs with NEURALESE_COMPILER=python."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
from dataclasses import dataclass, field

from . import lock as lockfile
from . import manifest as mf
from . import source
from .errors import PackageError
from .semver import Requirement, Version

VENDOR = "vendor"


@dataclass
class Package:
    """One package in a resolved build: where its files are and which packages its imports may name."""

    name: str
    version: Version
    root: str
    src: str
    deps: list = field(default_factory=list)
    c_sources: list = field(default_factory=list)


@dataclass
class Packages:
    """What the compiler needs: the project itself and every package it builds with, by name."""

    root: Package
    by_name: dict  # name -> Package, the project included


@dataclass
class _Node:
    name: str
    version: Version
    source: str
    commit: str = ""
    dir: str = ""
    manifest: mf.Manifest | None = None
    required_by: list = field(default_factory=list)


def find_project(start: str) -> str | None:
    """The nearest folder at or above `start` holding a neuralese.toml."""
    d = os.path.abspath(start)
    while True:
        if os.path.isfile(os.path.join(d, mf.MANIFEST)):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return None
        d = parent


def _self_hosted() -> bool:
    from ..compiler import selfhost

    return selfhost.takes("")


def _nlsc_project(*args: str):
    """The answer of `nlsc project ARGS...` as a value; raises PackageError with nlsc's message."""
    import json
    import subprocess

    from ..compiler import selfhost

    r = subprocess.run([selfhost.nlsc(), "project", *args], capture_output=True, text=True)
    out = r.stdout.rstrip("\n")
    if r.returncode != 0 or not out:
        raise PackageError(f"nlsc project failed: {(r.stderr or out).strip()}")
    if out.startswith("error\t"):
        raise PackageError(out[len("error\t") :])
    return json.loads(out)


def read_manifest(root: str) -> mf.Manifest:
    """The manifest in `root`, read by nlsc (manifest.nls) when it is available, else by manifest.read."""
    if not _self_hosted():
        return mf.read(root)
    import json
    import subprocess

    from ..compiler import selfhost

    r = subprocess.run([selfhost.nlsc(), "manifest", root], capture_output=True, text=True)
    out = r.stdout.rstrip("\n")
    if out.startswith("error\t"):
        raise PackageError(out[len("error\t") :])
    if r.returncode != 0 or not out:
        raise PackageError(f"nlsc manifest failed: {(r.stderr or out).strip()}")
    o = json.loads(out)

    def deps(rows):
        out = {}
        for name, d in rows:
            if d.startswith("path "):
                out[name] = mf.Dependency(name, path=d[len("path ") :])
            else:
                git, kind, what = d.split(" ", 2)
                if kind == "rev":
                    out[name] = mf.Dependency(name, git=git, rev=what)
                else:
                    out[name] = mf.Dependency(name, git=git, requirement=Requirement.parse(what))
        return out

    return mf.Manifest(
        o["root"],
        o["name"],
        Version.parse(o["version"]),
        o["neuralese"],
        deps(o["deps"]),
        deps(o["dev_deps"]),
        o["c_sources"],
    )


def tags(url: str) -> dict:
    """The repository's version tags as {Version: commit}, from nlsc (pkgsrc.nls) when it is available."""
    if not _self_hosted():
        return source.tags(url)
    import json
    import subprocess

    from ..compiler import selfhost

    r = subprocess.run([selfhost.nlsc(), "pkgsrc", "tags", url], capture_output=True, text=True)
    out = r.stdout.rstrip("\n")
    if out.startswith("error\t"):
        raise PackageError(out[len("error\t") :])
    if r.returncode != 0 or not out:
        raise PackageError(f"nlsc pkgsrc failed: {(r.stderr or out).strip()}")
    return {Version.parse(v): c for v, c in json.loads(out)}


def set_dependency(root: str, name: str, spec: dict | None, dev: bool = False):
    """Add, replace or remove one dependency line in neuralese.toml (`nlsc setdep`, or manifest.write_dependency)."""
    if not _self_hosted():
        return mf.write_dependency(root, name, spec, dev)
    import subprocess

    from ..compiler import selfhost
    from . import toml

    text = "-" if spec is None else toml.value(spec)
    r = subprocess.run(
        [selfhost.nlsc(), "setdep", root, name, "dev" if dev else "main", text], capture_output=True, text=True
    )
    out = r.stdout.rstrip("\n")
    if out.startswith("error\t"):
        raise PackageError(out[len("error\t") :])
    if r.returncode != 0 or out != "ok":
        raise PackageError(f"nlsc setdep failed: {(r.stderr or out).strip()}")


class Project:
    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        self.self_hosted = _self_hosted()
        self.manifest = read_manifest(self.root) if self.self_hosted else mf.read(self.root)

    # -- what the resolution starts from ----------------------------------------------------------------------------

    def _inputs(self) -> str:
        """A hash of the dependency tables the resolution starts from: the project's and those of its path
        dependencies. When it matches the lock's, the lock is used as it is, with no network."""
        h = hashlib.sha256()
        seen = set()

        def add(m: mf.Manifest, with_dev: bool):
            if m.root in seen:
                return
            seen.add(m.root)
            h.update(os.path.relpath(m.root, self.root).replace(os.sep, "/").encode() + b"\0")
            for d in sorted(m.deps.values(), key=lambda d: d.name):
                h.update(self._describe(d).encode() + b"\0" + d.name.encode() + b"\0")
                if d.path:
                    add(mf.read(d.path), False)
            if with_dev:
                for d in sorted(m.dev_deps.values(), key=lambda d: d.name):
                    h.update(b"dev\0" + self._describe(d).encode() + b"\0" + d.name.encode() + b"\0")
                    if d.path:
                        add(mf.read(d.path), False)

        add(self.manifest, True)
        return "sha256:" + h.hexdigest()

    def _describe(self, d) -> str:
        """A dependency as text that does not depend on where the project sits on disk."""
        if d.path:
            return "path " + os.path.relpath(d.path, self.root).replace(os.sep, "/")
        return d.describe()

    # -- resolving --------------------------------------------------------------------------------------------------

    def resolve(self, old: lockfile.Lock | None) -> dict:
        """Minimal version selection over the whole graph; returns {name: _Node}. Commits recorded in `old` are
        reused, so a tag that moved upstream is caught rather than followed."""
        known = old.packages if old else {}
        nodes: dict = {}  # (name, version) -> _Node
        tag_cache: dict = {}
        paths: dict = {}  # name -> absolute folder of a path dependency declared by the project
        for d in list(self.manifest.deps.values()) + list(self.manifest.dev_deps.values()):
            if d.path:
                paths[d.name] = d.path
        todo = [(self.manifest.name, d, True) for d in self.manifest.deps.values()]
        todo += [(self.manifest.name, d, True) for d in self.manifest.dev_deps.values()]
        exact: dict = {}  # name -> (Version, requirer)
        sources: dict = {}  # name -> (source, requirer)
        while todo:
            requirer, dep, from_path_pkg = todo.pop(0)
            if dep.name == self.manifest.name:
                raise PackageError(f"{requirer} depends on {dep.name}, the project itself")
            if dep.name in paths:
                node = self._path_node(dep.name, paths[dep.name], nodes)
            elif dep.path:
                if not from_path_pkg:
                    raise PackageError(
                        f"{requirer} uses a path dependency ({dep.name}); only the project and its path "
                        "dependencies may use paths"
                    )
                node = self._path_node(dep.name, dep.path, nodes)
            else:
                src = "git+" + dep.git
                prev = sources.setdefault(dep.name, (src, requirer))
                if prev[0] != src:
                    raise PackageError(
                        f"{dep.name} comes from two places: {prev[0][4:]} (required by {prev[1]}) and {dep.git} "
                        f"(required by {requirer})"
                    )
                node = self._git_node(dep, known, tag_cache, nodes, requirer)
                if dep.requirement and dep.requirement.exact:
                    prev_e = exact.setdefault(dep.name, (node.version, requirer))
                    if prev_e[0] != node.version:
                        raise PackageError(
                            f"{dep.name} is pinned to {prev_e[0]} by {prev_e[1]} and to {node.version} by {requirer}"
                        )
            node.required_by.append(requirer)
            if node.manifest is None:
                node.manifest = mf.read(node.dir)
                if node.manifest.name != node.name:
                    raise PackageError(
                        f"{requirer} asks for {node.name}, but the package at {node.source[4:] or node.dir} is "
                        f"named {node.manifest.name}"
                    )
                if node.source.startswith("path+") and node.manifest.version != node.version:
                    node.version = node.manifest.version
                is_path = node.source.startswith("path+")
                todo += [(node.name, d, is_path) for d in node.manifest.deps.values()]
        chosen: dict = {}
        by_name: dict = {}
        for n in nodes.values():
            by_name.setdefault(n.name, []).append(n)
        for name, ns in by_name.items():
            lines = {n.version.line() for n in ns}
            if len(lines) > 1:
                parts = "; ".join(f"{n.version} by {', '.join(sorted(set(n.required_by)))}" for n in ns)
                raise PackageError(f"{name} is required at incompatible versions: {parts}")
            best = max(ns, key=lambda n: n.version)
            if name in exact and exact[name][0] != best.version:
                raise PackageError(
                    f"{name} is pinned to {exact[name][0]} by {exact[name][1]}, but "
                    f"{', '.join(sorted({r for n in ns for r in n.required_by if n.version == best.version}))} "
                    f"needs {best.version}"
                )
            chosen[name] = best
        # The chosen versions' own dependencies decide the graph; versions only visited along the way drop out.
        reach, stack = set(), list(self.manifest.deps) + list(self.manifest.dev_deps)
        while stack:
            name = stack.pop()
            if name in reach:
                continue
            reach.add(name)
            stack += list(chosen[name].manifest.deps)
        return {k: v for k, v in chosen.items() if k in reach}

    def _path_node(self, name: str, folder: str, nodes: dict) -> _Node:
        for n in nodes.values():
            if n.name == name and n.source.startswith("path+"):
                return n
        if not os.path.isfile(os.path.join(folder, mf.MANIFEST)):
            raise PackageError(f"path dependency {name}: no {mf.MANIFEST} in {folder}")
        m = mf.read(folder)
        node = _Node(name, m.version, "path+" + os.path.relpath(folder, self.root).replace(os.sep, "/"), dir=folder)
        nodes[(name, m.version, "path")] = node
        return node

    def _git_node(self, dep, known: dict, tag_cache: dict, nodes: dict, requirer: str) -> _Node:
        locked = known.get(dep.name)
        if dep.rev:
            commit = dep.rev
            if locked and locked.git == dep.git and locked.commit.startswith(dep.rev):
                commit = locked.commit
            for n in nodes.values():
                if n.name == dep.name and n.commit.startswith(commit):
                    return n
            tmp, full = source.fetch(dep.name, dep.git, commit)
            m = mf.read(tmp)
            folder = source.store(tmp, dep.name, m.version, full)
            node = _Node(dep.name, m.version, "git+" + dep.git, full, folder)
            nodes[(dep.name, m.version)] = nodes.get((dep.name, m.version), node)
            return nodes[(dep.name, m.version)]
        req = dep.requirement
        if dep.git not in tag_cache:
            tag_cache[dep.git] = source.tags(dep.git)
        available = sorted(v for v in tag_cache[dep.git] if req.allows(v))
        if not available:
            have = ", ".join(str(v) for v in sorted(tag_cache[dep.git])) or "no version tags"
            raise PackageError(f"{requirer} needs {dep.name} {req}, but {dep.git} has {have}")
        v = available[0]  # minimal version selection: the lowest version that meets this requirement
        if (dep.name, v) in nodes:
            return nodes[(dep.name, v)]
        commit = tag_cache[dep.git][v]
        if locked and locked.git == dep.git and locked.version == v and locked.commit != commit:
            raise PackageError(
                f"{dep.name}: tag v{v} in {dep.git} now points to {commit[:12]}, not {locked.commit[:12]} as recorded "
                "in neuralese.lock; a published tag was moved"
            )
        folder = source.stored(dep.name, v, commit)
        if not os.path.isdir(folder):
            tmp, full = source.fetch(dep.name, dep.git, commit, tag=v)
            folder = source.store(tmp, dep.name, v, full)
        node = _Node(dep.name, v, "git+" + dep.git, commit, folder)
        nodes[(dep.name, v)] = node
        return node

    # -- the lock, and the packages a build uses --------------------------------------------------------------------

    def fetch(self, locked: bool = False) -> lockfile.Lock:
        """Bring the lock up to date with the manifest (or check that it is, with locked=True), make sure every
        locked package is in the cache with the recorded hash, and return the lock."""
        if self.self_hosted:
            _nlsc_project(self.root, "fetch", *(["locked"] if locked else []))
            return lockfile.read(self.root)
        old = lockfile.read(self.root)
        inputs = self._inputs()
        if old is not None and old.inputs == inputs:
            self._ensure(old)
            return old
        if locked:
            what = "there is no neuralese.lock" if old is None else "neuralese.lock does not match neuralese.toml"
            raise PackageError(f"{what}; run neuralese fetch and commit the lock")
        chosen = self.resolve(old)
        new = lockfile.Lock(inputs, {})
        for name, n in chosen.items():
            h = "" if n.source.startswith("path+") else source.tree_hash(n.dir)
            prev = old.packages.get(name) if old else None
            if prev and prev.source == n.source and prev.commit == n.commit and prev.hash and prev.hash != h:
                raise PackageError(
                    f"{name} {n.version}: its files do not match the hash in neuralese.lock (expected {prev.hash}, "
                    f"got {h})"
                )
            new.packages[name] = lockfile.Locked(name, n.version, n.source, n.commit, h, sorted(n.manifest.deps))
        lockfile.write(self.root, new)
        return new

    def _folder(self, e: lockfile.Locked) -> str:
        if e.path is not None:
            return os.path.normpath(os.path.join(self.root, e.path))
        vendored = os.path.join(self.root, VENDOR, e.name)
        if os.path.isdir(vendored):
            return vendored
        return source.stored(e.name, e.version, e.commit)

    def vendor(self) -> list:
        """Copy every locked git package into vendor/NAME, where builds use it with no network; returns the names."""
        if self.self_hosted:
            return _nlsc_project(self.root, "vendor")
        lock = self.fetch()
        dest_root = os.path.join(self.root, VENDOR)
        done = []
        for e in sorted(lock.packages.values(), key=lambda e: e.name):
            if e.path is not None:
                continue
            dest = os.path.join(dest_root, e.name)
            if os.path.isdir(dest):
                if source.tree_hash(dest) == e.hash:
                    done.append(e.name)
                    continue
                shutil.rmtree(dest)
            shutil.copytree(source.stored(e.name, e.version, e.commit), dest)
            for d, _, names in os.walk(dest):
                for n in names:
                    q = os.path.join(d, n)
                    os.chmod(q, os.stat(q).st_mode | stat.S_IWUSR)
            done.append(e.name)
        return done

    def _ensure(self, lock: lockfile.Lock):
        for e in lock.packages.values():
            if e.path is not None:
                continue
            folder = self._folder(e)
            if not os.path.isdir(folder):
                if not e.hash:
                    raise PackageError(f"neuralese.lock has no hash for {e.name}; delete the lock and fetch again")
                tmp, full = source.fetch(e.name, e.git, e.commit)
                if full != e.commit:
                    shutil.rmtree(tmp, ignore_errors=True)
                    raise PackageError(f"{e.name}: {e.git} returned commit {full[:12]}, expected {e.commit[:12]}")
                folder = source.store(tmp, e.name, e.version, e.commit)
            h = source.tree_hash(folder)
            if h != e.hash:
                raise PackageError(
                    f"{e.name} {e.version}: the files in {folder} do not match the hash in neuralese.lock "
                    f"(expected {e.hash}, got {h}); delete that folder to fetch it again"
                )

    def packages(self, locked: bool = False, dev: bool = False) -> Packages:
        """Fetch as needed and describe every package the build uses."""
        if self.self_hosted:
            flags = (["locked"] if locked else []) + (["dev"] if dev else [])
            got = _nlsc_project(self.root, "packages", *flags)
            by_name = {
                p["name"]: Package(
                    p["name"], Version.parse(p["version"]), p["root"], p["src"], p["deps"], p["c_sources"]
                )
                for p in got["packages"]
            }
            return Packages(by_name[got["root"]], by_name)
        lock = self.fetch(locked)
        m = self.manifest
        root_deps = sorted(m.deps) + (sorted(m.dev_deps) if dev else [])
        root = Package(m.name, m.version, m.root, m.src, root_deps, list(m.c_sources))
        by_name = {m.name: root}
        for e in lock.packages.values():
            folder = self._folder(e)
            pm = mf.read(folder)
            by_name[e.name] = Package(e.name, e.version, folder, pm.src, list(e.dependencies), list(pm.c_sources))
        if not dev:
            keep, stack = {m.name}, list(m.deps)
            while stack:
                n = stack.pop()
                if n not in keep:
                    keep.add(n)
                    stack += by_name[n].deps
            by_name = {k: v for k, v in by_name.items() if k in keep}
        return Packages(root, by_name)

    def tree(self) -> list:
        """The resolved graph as indented lines."""
        if self.self_hosted:
            return _nlsc_project(self.root, "tree")
        pk = self.packages(dev=True)
        lines = [f"{pk.root.name} {pk.root.version}"]

        def walk(names, depth, seen):
            for n in sorted(names):
                p = pk.by_name[n]
                again = n in seen
                lines.append("  " * depth + f"{n} {p.version}" + (" (shown above)" if again else ""))
                if not again:
                    seen.add(n)
                    walk(p.deps, depth + 1, seen)

        walk(pk.root.deps, 1, set())
        return lines
