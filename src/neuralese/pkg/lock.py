"""neuralese.lock: the exact packages a project builds with."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from . import toml
from .errors import PackageError
from .semver import Version

LOCK = "neuralese.lock"
HEADER = "# neuralese.lock: written by neuralese fetch. Commit it; do not edit it by hand.\n"


@dataclass
class Locked:
    name: str
    version: Version
    source: str  # "git+https://..." or "path+relative/folder"
    commit: str = ""
    hash: str = ""
    dependencies: list = field(default_factory=list)

    @property
    def git(self) -> str | None:
        return self.source[4:] if self.source.startswith("git+") else None

    @property
    def path(self) -> str | None:
        return self.source[5:] if self.source.startswith("path+") else None


@dataclass
class Lock:
    inputs: str  # hash of every manifest's dependency tables the resolution started from
    packages: dict  # name -> Locked


def read(root: str) -> Lock | None:
    path = os.path.join(root, LOCK)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        data = toml.loads(f.read(), path)
    try:
        pkgs = {}
        for p in data.get("package", []):
            e = Locked(
                p["name"],
                Version.parse(p["version"]),
                p["source"],
                p.get("commit", ""),
                p.get("hash", ""),
                list(p.get("dependencies", [])),
            )
            pkgs[e.name] = e
        return Lock(data.get("inputs", ""), pkgs)
    except (KeyError, TypeError) as e:
        raise PackageError(f"{path} is damaged ({e}); delete it and run neuralese fetch") from None


def write(root: str, lock: Lock):
    out = [HEADER, f"inputs = {toml.quote(lock.inputs)}\n"]
    for name in sorted(lock.packages):
        e = lock.packages[name]
        out.append("\n[[package]]\n")
        out.append(f"name = {toml.quote(e.name)}\nversion = {toml.quote(str(e.version))}\n")
        out.append(f"source = {toml.quote(e.source)}\n")
        if e.commit:
            out.append(f"commit = {toml.quote(e.commit)}\n")
        if e.hash:
            out.append(f"hash = {toml.quote(e.hash)}\n")
        out.append(f"dependencies = {toml.value(sorted(e.dependencies))}\n")
    text = "".join(out)
    path = os.path.join(root, LOCK)
    old = open(path, encoding="utf-8").read() if os.path.exists(path) else None
    if old != text:
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
