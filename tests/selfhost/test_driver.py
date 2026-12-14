"""nlsc build and nlsc run (compiler/driver.nls) against `neuralese build` and `neuralese run`: the same output, exit
codes and errors, and the same cache, so a program built by one compiler is found by the other."""

import os
import subprocess
import sys
import threading
import time

import neuralese.compiler as compiler
from neuralese.compiler import resolve
from selfhost import samec

PROG = """import std.os

fn main() -> int {
    let a = os.args()
    for i in 1..a.len() { print(i, a[i].upper()) }
    return a.len()
}
"""

THREADS = """fn main() {
    let n = 21
    let t = spawn(fn() -> int { return n * 2 })
    print(t.join())
}
"""


def env(tmp):
    return {
        **os.environ,
        "NEURALESE_STD": resolve.STD,
        "NEURALESE_RUNTIME": samec.RUNTIME_DIR,
        "NEURALESE_CACHE": str(tmp / "cache"),
    }


def nlsc(tmp, *args):
    return subprocess.run([samec.nlsc(), *args], capture_output=True, text=True, env=env(tmp), cwd=tmp)


def neuralese(tmp, *args):
    e = {**env(tmp), "PYTHONPATH": os.pathsep.join(sys.path), "NEURALESE_COMPILER": "python"}
    return subprocess.run([sys.executable, "-m", "neuralese", *args], capture_output=True, text=True, env=e, cwd=tmp)


def test_run_matches_neuralese_run(tmp_path):
    (tmp_path / "p.nls").write_text(PROG)
    got = nlsc(tmp_path, "run", "p.nls", "one", "two words")
    want = neuralese(tmp_path, "run", "p.nls", "one", "two words")
    assert (got.returncode, got.stdout, got.stderr) == (want.returncode, want.stdout, want.stderr)
    assert got.returncode == 3 and got.stdout == "1 ONE\n2 TWO WORDS\n"


def test_build_writes_next_to_the_file(tmp_path):
    (tmp_path / "p.nls").write_text(PROG)
    r = nlsc(tmp_path, "build", "p.nls")
    assert r.returncode == 0 and r.stdout == "p\n"
    run = subprocess.run([str(tmp_path / "p"), "x"], capture_output=True, text=True)
    assert (run.returncode, run.stdout) == (2, "1 X\n")
    r = nlsc(tmp_path, "build", "p.nls", "-o", "out/q")
    assert r.returncode == 1 and "out/q" in r.stderr  # no folder made for -o, as with cc
    os.mkdir(tmp_path / "out")
    assert nlsc(tmp_path, "build", "p.nls", "-o", "out/q").stdout == "out/q\n"
    assert os.access(tmp_path / "out" / "q", os.X_OK)


def test_the_cache_is_shared(tmp_path, monkeypatch):
    (tmp_path / "t.nls").write_text(THREADS)
    r = nlsc(tmp_path, "run", "t.nls")
    assert (r.returncode, r.stdout) == (0, "42\n")  # -pthread was passed
    cached = sorted(os.listdir(tmp_path / "cache"))
    monkeypatch.setattr(compiler, "CACHE", str(tmp_path / "cache"))
    exe = compiler.build(THREADS, path=str(tmp_path / "t.nls"))
    assert os.path.basename(exe) in cached


def test_errors_read_as_neuralese_prints_them(tmp_path):
    (tmp_path / "bad.nls").write_text("fn main() {\n    let x: int = true\n}\n")
    for cmd in ("build", "run"):
        got, want = nlsc(tmp_path, cmd, "bad.nls"), neuralese(tmp_path, cmd, "bad.nls")
        assert (got.returncode, got.stdout, got.stderr) == (1, "", want.stderr)
        assert got.stderr == "bad.nls: line 2: expected an int, found a bool\n"


def test_usage():
    r = subprocess.run([samec.nlsc(), "build"], capture_output=True, text=True)
    assert r.returncode == 2 and "nlsc build FILE" in r.stdout


ASK = """import std.io

fn main() {
    print("name?")
    io.stdout().flush().unwrap()
    match io.stdin().read_line().unwrap() {
        Some(s) => print("hi " + s)
        None => print("no name")
    }
}
"""


def test_run_shows_output_as_it_is_written(tmp_path):
    # The program asks before it reads: its question has to reach the caller while it waits for the answer.
    (tmp_path / "ask.nls").write_text(ASK)
    p = subprocess.Popen(
        [samec.nlsc(), "run", "ask.nls"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=env(tmp_path),
        cwd=tmp_path,
    )
    first = []
    t = threading.Thread(target=lambda: first.append(p.stdout.readline()))
    t.start()
    t.join(60)
    p.stdin.write("Ama\n")
    p.stdin.close()
    rest = p.stdout.read()
    assert p.wait(60) == 0
    assert (first, rest) == (["name?\n"], "hi Ama\n")


def test_a_cache_hit_is_marked(tmp_path):
    (tmp_path / "p.nls").write_text(PROG)
    assert nlsc(tmp_path, "run", "p.nls").returncode == 1
    (exe,) = [tmp_path / "cache" / f for f in os.listdir(tmp_path / "cache") if not f.endswith(".c")]
    os.utime(exe, (1_000_000_000, 1_000_000_000))
    assert nlsc(tmp_path, "run", "p.nls").returncode == 1
    assert abs(exe.stat().st_mtime - time.time()) < 60
