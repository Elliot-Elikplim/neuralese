"""neuralese.toml: a package's name, version and dependencies."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from . import toml
from .errors import PackageError
from .semver import Requirement, Version

MANIFEST = "neuralese.toml"
_NAME = re.compile(r"[a-z][a-z0-9_]*")


@dataclass
class Dependency:
    name: str
    git: str | None = None
    path: str | None = None  # absolute
    requirement: Requirement | None = None
    rev: str | None = None

    def describe(self) -> str:
        if self.path:
            return f"path {self.path}"
        return f"{self.git} " + (f"rev {self.rev}" if self.rev else f"version {self.requirement}")


@dataclass
class Manifest:
    root: str  # the folder holding neuralese.toml
    name: str
    version: Version
    neuralese: str | None = None
    deps: dict = field(default_factory=dict)  # name -> Dependency
    dev_deps: dict = field(default_factory=dict)
    c_sources: list = field(default_factory=list)  # absolute paths

    @property
    def src(self) -> str:
        return os.path.join(self.root, "src")


def check_name(name: str, what: str) -> str:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise PackageError(f"{what} {name!r} must be lowercase letters, digits and _, starting with a letter")
    if name == "std":
        raise PackageError(f"{what} cannot be std, the standard library's name")
    return name


def _deps(table, where: str, root: str) -> dict:
    if not isinstance(table, dict):
        raise PackageError(f"{where}: [{'dependencies'}] must be a table")
    out = {}
    for name, spec in table.items():
        check_name(name, "the dependency name")
        if isinstance(spec, str):
            raise PackageError(
                f"{where}: dependency {name} = {spec!r} names only a version; until the package index exists, give a"
                f' source: {name} = {{ git = "https://...", version = "{spec}" }}'
            )
        if not isinstance(spec, dict):
            raise PackageError(f'{where}: dependency {name} must be an inline table such as {{ path = "../{name}" }}')
        unknown = set(spec) - {"git", "path", "version", "rev"}
        if unknown:
            raise PackageError(f"{where}: dependency {name} has unknown keys: {', '.join(sorted(unknown))}")
        d = Dependency(name)
        if ("git" in spec) == ("path" in spec):
            raise PackageError(f"{where}: dependency {name} needs exactly one of git or path")
        if "path" in spec:
            if "version" in spec or "rev" in spec:
                raise PackageError(f"{where}: dependency {name} is a path; version and rev are for git sources")
            d.path = os.path.normpath(os.path.join(root, spec["path"]))
        else:
            url = spec["git"]
            if not isinstance(url, str) or not url.startswith("https://"):
                raise PackageError(f"{where}: dependency {name}: git sources must be https URLs, not {url!r}")
            d.git = url
            if ("version" in spec) == ("rev" in spec):
                raise PackageError(f"{where}: git dependency {name} needs exactly one of version or rev")
            if "rev" in spec:
                if not re.fullmatch(r"[0-9a-f]{7,40}", str(spec["rev"])):
                    raise PackageError(f"{where}: dependency {name}: rev must be a commit hash")
                d.rev = spec["rev"]
            else:
                d.requirement = Requirement.parse(str(spec["version"]))
        out[name] = d
    return out


def read(root: str) -> Manifest:
    """The manifest in folder `root`."""
    path = os.path.join(root, MANIFEST)
    try:
        with open(path, encoding="utf-8") as f:
            data = toml.loads(f.read(), path)
    except FileNotFoundError:
        raise PackageError(f"no {MANIFEST} in {root}") from None
    pkg = data.get("package")
    if not isinstance(pkg, dict):
        raise PackageError(f"{path}: needs a [package] table with name and version")
    unknown = set(data) - {"package", "dependencies", "dev-dependencies"}
    if unknown:
        raise PackageError(f"{path}: unknown tables: {', '.join(sorted(unknown))}")
    unknown = set(pkg) - {"name", "version", "neuralese", "c-sources"}
    if unknown:
        raise PackageError(f"{path}: [package] has unknown keys: {', '.join(sorted(unknown))}")
    if "name" not in pkg or "version" not in pkg:
        raise PackageError(f"{path}: [package] needs name and version")
    m = Manifest(root, check_name(pkg["name"], "the package name"), Version.parse(str(pkg["version"])))
    m.neuralese = pkg.get("neuralese")
    for c in pkg.get("c-sources", []):
        full = os.path.normpath(os.path.join(root, c))
        if not full.startswith(os.path.normpath(root) + os.sep) or not full.endswith(".c"):
            raise PackageError(f"{path}: c-sources must be .c files inside the package, not {c!r}")
        m.c_sources.append(full)
    m.deps = _deps(data.get("dependencies", {}), path, root)
    m.dev_deps = _deps(data.get("dev-dependencies", {}), path, root)
    for name in m.dev_deps:
        if name in m.deps:
            raise PackageError(f"{path}: {name} is in both dependencies and dev-dependencies")
    return m


def write_dependency(root: str, dep_line_name: str, spec: dict | None, dev: bool = False):
    """Add, replace (spec) or remove (spec None) one line in the [dependencies] table, keeping the rest of the file."""
    path = os.path.join(root, MANIFEST)
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    table = "[dev-dependencies]" if dev else "[dependencies]"
    start = next((i for i, ln in enumerate(lines) if ln.strip() == table), None)
    if start is None:
        if spec is None:
            return
        if lines and lines[-1].strip():
            lines.append("")
        lines += [table]
        start = len(lines) - 1
    end = next((i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")), len(lines))
    pat = re.compile(rf"\s*{re.escape(dep_line_name)}\s*=")
    at = next((i for i in range(start + 1, end) if pat.match(lines[i])), None)
    new = None if spec is None else f"{dep_line_name} = {toml.value(spec)}"
    if at is not None:
        if new is None:
            del lines[at]
        else:
            lines[at] = new
    elif new is not None:
        ins = end
        while ins > start + 1 and not lines[ins - 1].strip():
            ins -= 1
        lines.insert(ins, new)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
