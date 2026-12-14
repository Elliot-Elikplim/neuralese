"""std.fs: reading, writing and managing files, with errors returned as Result values."""

import os
import time

from support import ok, run


def test_is_file(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("x")
    (tmp_path / "d").mkdir()
    (tmp_path / "link").symlink_to(f)
    src = (
        "import std.fs\nfn main() {\n"
        f'    print(fs.is_file("{f}"), fs.is_file("{tmp_path / "d"}"), fs.is_file("{tmp_path / "link"}"),'
        f' fs.is_file("{tmp_path / "nope"}"))\n'
        "}\n"
    )
    ok(src, "true false true false\n")


LINES = """import std.fs
import std.os

fn same(a: [str], b: [str]) -> bool {
    if a.len() != b.len() { return false }
    for i in 0..a.len() { if a[i] != b[i] { return false } }
    return true
}

# The behaviour read_lines had before it was written in C: split on "\\n", every "\\r" removed, no last empty line.
fn old_lines(text: str) -> [str] {
    var out: [str] = []
    if text == "" { return out }
    for line in text.split("\\n") { out.push(line.replace("\\r", "")) }
    if text.ends_with("\\n") { out.pop() }
    return out
}

fn main() {
    let dir = os.args()[1]
    let cases = ["", "\\n", "a", "a\\n", "a\\r\\nb\\r\\n", "\\n\\nx\\n\\n", "one\\ntwo", "\\r\\n", "a\\rb\\n", "\\r", "x\\r\\ry\\nz\\r"]
    var i = 0
    for c in cases {
        let p = fs.join(dir, "c" + str(i))
        fs.write(p, c).unwrap()
        print(same(fs.read_lines(p).unwrap(), old_lines(c)), fs.read_lines(p).unwrap().len())
        i += 1
    }
    let missing = fs.join(dir, "missing")
    print(fs.read_lines(missing).unwrap_err() == fs.read(missing).unwrap_err(), fs.read_lines(dir).is_err())
    let piped = fs.read_lines("/dev/stdin").unwrap()
    print(piped.len(), piped[0], piped[piped.len() - 1])
}
"""


def test_read_lines_matches_the_old_split(tmp_path):
    stdin = "".join(f"line {i}\r\n" if i % 3 == 0 else f"line {i}\n" for i in range(100_000))
    expected = (
        "true 0\ntrue 1\ntrue 1\ntrue 1\ntrue 2\ntrue 4\ntrue 2\ntrue 1\ntrue 1\ntrue 1\ntrue 2\n"
        "true true\n100000 line 0 line 99999\n"
    )
    for san in (False, True):
        work = tmp_path / ("san" if san else "opt")
        work.mkdir()
        out, err, code = run(LINES, stdin=stdin, sanitize=san, args=[str(work)])
        assert (code, out) == (0, expected), err


def test_touch_sets_the_time_to_now(tmp_path):
    f = tmp_path / "old.txt"
    f.write_text("x")
    os.utime(f, (1_000_000_000, 1_000_000_000))
    src = """import std.fs
import std.os
fn main() {
    let dir = os.args()[1]
    print(fs.touch(fs.join(dir, "old.txt")), fs.touch(fs.join(dir, "missing.txt")).is_err())
}
"""
    out, err, code = run(src, args=[str(tmp_path)])
    assert (code, out) == (0, "Ok(0) true\n"), err
    assert abs(f.stat().st_mtime - time.time()) < 60 and f.read_text() == "x"
