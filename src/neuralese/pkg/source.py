"""Getting packages: git tags and commits, the shared package cache, and the hash over a package's files."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import subprocess
import tempfile

from .errors import PackageError
from .semver import Version

_TAG = re.compile(r"refs/tags/v(\d+\.\d+\.\d+)")


def home() -> str:
    return os.environ.get("NEURALESE_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "neuralese")


def cache_dir() -> str:
    return os.path.join(home(), "packages")


def _git(args: list, cwd: str | None = None) -> str:
    if shutil.which("git") is None:
        raise PackageError("git dependencies need git installed")
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, env=env)
    if r.returncode:
        raise PackageError(f"git {args[0]} failed: {(r.stderr or r.stdout).strip()[:500]}")
    return r.stdout


def tags(url: str) -> dict:
    """The repository's version tags, vMAJOR.MINOR.PATCH, as {Version: commit}."""
    out = {}
    for line in _git(["ls-remote", "--tags", "--refs", url]).splitlines():
        sha, _, ref = line.partition("\t")
        m = _TAG.fullmatch(ref.strip())
        if m:
            try:
                out[Version.parse(m.group(1))] = sha.strip()
            except PackageError:
                continue
    return out


def tree_hash(root: str) -> str:
    """SHA-256 over every file's path and contents, in path order, leaving out .git."""
    files = []
    for d, dirs, names in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x != ".git")
        for n in names:
            full = os.path.join(d, n)
            if os.path.islink(full):
                raise PackageError(f"{full} is a symbolic link; packages cannot contain links")
            files.append(os.path.relpath(full, root).replace(os.sep, "/"))
    h = hashlib.sha256()
    for rel in sorted(files):
        with open(os.path.join(root, rel), "rb") as f:
            data = f.read()
        h.update(rel.encode() + b"\0" + str(len(data)).encode() + b"\0" + data)
    return "sha256:" + h.hexdigest()


def stored(name: str, version: Version, commit: str) -> str:
    return os.path.join(cache_dir(), name, f"{version}-{commit[:12]}")


def fetch(name: str, url: str, commit: str | None, tag: Version | None = None) -> tuple:
    """Check out `url` at `commit` (or at tag vX.Y.Z) into a temporary folder; returns (folder, full commit). The
    caller moves it into the cache once it knows the version."""
    tmp = tempfile.mkdtemp(prefix=f"nls-{name}-", dir=_scratch())
    try:
        _git(["init", "-q", tmp])
        if tag is not None:
            _git(["fetch", "-q", "--depth", "1", url, f"refs/tags/v{tag}"], cwd=tmp)
        elif commit and len(commit) == 40:
            try:
                _git(["fetch", "-q", "--depth", "1", url, commit], cwd=tmp)
            except PackageError:
                _git(["fetch", "-q", url, "+refs/heads/*:refs/remotes/origin/*", "+refs/tags/*:refs/tags/*"], cwd=tmp)
        else:
            _git(["fetch", "-q", url, "+refs/heads/*:refs/remotes/origin/*", "+refs/tags/*:refs/tags/*"], cwd=tmp)
        target = "FETCH_HEAD" if tag is not None or (commit and len(commit) == 40) else commit
        try:
            full = _git(["rev-parse", "--verify", "-q", f"{target}^{{commit}}"], cwd=tmp).strip()
        except PackageError:
            raise PackageError(f"{name}: {url} has no commit {commit}") from None
        if commit and not full.startswith(commit):
            if tag is not None:
                raise PackageError(
                    f"{name}: tag v{tag} in {url} now points to {full[:12]}, not {commit[:12]} as recorded in "
                    "neuralese.lock; a published tag was moved"
                )
            _git(["fetch", "-q", url, "+refs/heads/*:refs/remotes/origin/*", "+refs/tags/*:refs/tags/*"], cwd=tmp)
            full = _git(["rev-parse", "--verify", "-q", f"{commit}^{{commit}}"], cwd=tmp).strip()
        _git(["-c", "advice.detachedHead=false", "checkout", "-q", full], cwd=tmp)
        shutil.rmtree(os.path.join(tmp, ".git"))
        return tmp, full
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _scratch() -> str:
    d = os.path.join(home(), "tmp")
    os.makedirs(d, exist_ok=True)
    return d


def store(tmp: str, name: str, version: Version, commit: str) -> str:
    """Move a checked-out package into the cache (read-only from then on); returns its folder."""
    dest = stored(name, version, commit)
    if os.path.isdir(dest):
        shutil.rmtree(tmp, ignore_errors=True)
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    try:
        os.rename(tmp, dest)
    except OSError:  # another process stored it first
        shutil.rmtree(tmp, ignore_errors=True)
        if not os.path.isdir(dest):
            raise
        return dest
    for d, _, names in os.walk(dest):
        for n in names:
            p = os.path.join(d, n)
            os.chmod(p, os.stat(p).st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    return dest
