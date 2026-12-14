"""Helpers for the package tests: write packages, and publish versions to local git repositories that the tests
reach as https://example.test/NAME (see the env fixture in tests/pkg/conftest.py)."""

import os
import subprocess


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def package(folder, name, version="0.1.0", deps="", src=None):
    write(os.path.join(folder, "neuralese.toml"), f'[package]\nname = "{name}"\nversion = "{version}"\n{deps}')
    write(os.path.join(folder, "src", f"{name}.nls"), src or f'fn hello() -> str {{ return "{name}" }}\n')
    return folder


def make_env(tmp_path, monkeypatch):
    """Isolated cache and git config; returns a helper that publishes a package version to a bare repo."""
    monkeypatch.setenv("NEURALESE_HOME", str(tmp_path / "home"))
    remotes = tmp_path / "remotes"
    remotes.mkdir()
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.{remotes}/.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "https://example.test/")
    for k, v in {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
    }.items():
        monkeypatch.setenv(k, v)

    def git(*args, cwd):
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()

    def publish(name, version, deps="", src=None, tag=True):
        work = tmp_path / "work" / name
        bare = remotes / name
        if not bare.exists():
            git("init", "-q", "--bare", str(bare), cwd=tmp_path)
            work.mkdir(parents=True)
            git("init", "-q", "-b", "main", cwd=work)
            git("remote", "add", "origin", str(bare), cwd=work)
        package(str(work), name, version, deps, src)
        git("add", "-A", cwd=work)
        git("commit", "-q", "-m", f"v{version}", "--allow-empty", cwd=work)
        if tag:
            git("tag", "-f", f"v{version}", cwd=work)
        git("push", "-q", "-f", "origin", "main", "--tags", cwd=work)
        return git("rev-parse", "HEAD", cwd=work)

    publish.git = git
    publish.url = lambda name: f"https://example.test/{name}"
    return publish


def dep(env, name, version):
    return f'{name} = {{ git = "{env.url(name)}", version = "{version}" }}\n'
