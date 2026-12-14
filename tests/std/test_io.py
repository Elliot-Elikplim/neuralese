"""std.io: buffered files and the standard streams."""

import os

from support import run


def both(src, tmp_path, expected, stdin="", code=0):
    """Run in a fresh directory (passed as the first argument) optimised and sanitized; returns the two directories."""
    dirs = []
    for san in (False, True):
        work = tmp_path / ("san" if san else "opt")
        work.mkdir()
        out, err, rc = run(src, stdin=stdin, sanitize=san, args=[str(work)])
        assert rc == code, f"sanitize={san} exit {rc}\n{err}"
        assert out == expected, f"sanitize={san}\n{out}"
        assert "ERROR" not in err and "runtime error" not in err, err
        dirs.append(work)
    return dirs


HEAD = """import std.io
import std.fs
import std.os

fn show(r: Result<int, str>) -> str {
    match r {
        Ok(n) => { return "ok " + str(n) }
        Err(e) => { return "err " + e }
    }
}
"""


def test_write_and_read_back(tmp_path):
    src = (
        HEAD
        + """
fn main() {
    let p = fs.join(os.args()[1], "a.txt")
    let f = io.create(p).unwrap()
    print(show(f.write_line("hello")), show(f.write_str("wor")), show(f.write(b"ld\\r\\nlast")))
    print(fs.size(p).unwrap())
    print(show(f.close()), fs.size(p).unwrap())
    let g = io.open(p).unwrap()
    print(g.lines().unwrap())
    print(g.seek(0).unwrap(), g.read(3).unwrap(), g.read_exact(3).unwrap(), g.seek_by(0).unwrap())
    print(g.read_all().unwrap(), g.read(10).unwrap(), g.read_line().unwrap(), g.read_all().unwrap())
    print(show(g.close()))
    let a = io.append(p).unwrap()
    a.write_line("!").unwrap()
    a.close().unwrap()
    print(fs.read(p).unwrap() == "hello\\nworld\\r\\nlast!\\n")
    let h = io.create(p).unwrap()
    h.close().unwrap()
    print(fs.size(p).unwrap())
}
"""
    )
    both(
        src,
        tmp_path,
        "ok 6 ok 3 ok 8\n0\nok 0 17\n"
        '["hello", "world", "last"]\n0 b"hel" b"lo\\n" 6\nb"world\\r\\nlast" b"" None b""\nok 0\ntrue\n0\n',
    )


def test_lines(tmp_path):
    src = (
        HEAD
        + """
fn same(a: [str], b: [str]) -> bool {
    if a.len() != b.len() { return false }
    for i in 0..a.len() { if a[i] != b[i] { return false } }
    return true
}

fn main() {
    let d = os.args()[1]
    let cases = ["", "\\n", "a", "a\\n", "a\\r\\nb\\r\\n", "\\n\\nx\\n\\n", "one\\ntwo", "\\r\\n", "a\\rb\\n"]
    var i = 0
    for c in cases {
        let p = fs.join(d, "c" + str(i))
        fs.write(p, c).unwrap()
        let f = io.open(p).unwrap()
        var got: [str] = []
        var line = f.read_line().unwrap()
        while line.is_some() {
            got.push(line.unwrap())
            line = f.read_line().unwrap()
        }
        let again = io.open(p).unwrap()
        var shown: [str] = []
        for g in got { shown.push(g.replace("\r", "CR")) }
        print(shown, same(got, again.lines().unwrap()), same(got, fs.read_lines(p).unwrap()))
        f.close().unwrap()
        again.close().unwrap()
        i += 1
    }
}
"""
    )
    both(
        src,
        tmp_path,
        "[] true true\n"
        '[""] true true\n'
        '["a"] true true\n'
        '["a"] true true\n'
        '["a", "b"] true true\n'
        '["", "", "x", ""] true true\n'
        '["one", "two"] true true\n'
        '[""] true true\n'
        '["aCRb"] true false\n',
    )


def test_long_and_many_lines(tmp_path):
    src = (
        HEAD
        + """
fn main() {
    let d = os.args()[1]
    let p = fs.join(d, "big.txt")
    let f = io.create(p).unwrap()
    var long = ""
    for i in 0..30000 { long = long + "xyz" }
    f.write_line(long).unwrap()
    for i in 0..200000 { f.write_line(str(i)).unwrap() }
    f.write_str(long + long).unwrap()
    f.close().unwrap()
    let g = io.open(p).unwrap()
    let first = g.read_line().unwrap().unwrap()
    var count = 0
    var sum = 0
    var last = ""
    var line = g.read_line().unwrap()
    while line.is_some() {
        let s = line.unwrap()
        if s.len() < 10 { sum += int(s) } else { last = s }
        count += 1
        line = g.read_line().unwrap()
    }
    print(first.len(), first == long, count, sum, last.len())
    let h = io.open(p).unwrap()
    let counted = h.each_line(fn(s: str) { }).unwrap()
    print(counted)
}
"""
    )
    both(src, tmp_path, "90000 true 200001 19999900000 180000\n200002\n")


def test_binary_data_and_chunks(tmp_path):
    src = (
        HEAD
        + """
fn main() {
    let d = os.args()[1]
    let p = fs.join(d, "bin")
    var all = bytes.with_capacity(256)
    for i in 0..256 { all.push(i) }
    let f = io.create(p).unwrap()
    var big = bytes.zeros(200000)
    for i in 0..len(big) { big[i] = i % 251 }
    f.write(all).unwrap()
    for i in 0..1000 { f.write(b"\\x00\\xff").unwrap() }
    f.write(big).unwrap()
    f.write(all).unwrap()
    f.close().unwrap()
    print(fs.size(p).unwrap())
    let g = io.open(p).unwrap()
    print(g.read_exact(256).unwrap() == all)
    let pairs = g.read_exact(2000).unwrap()
    print(pairs[0], pairs[1], pairs[1998], pairs[1999])
    let chunk = g.read(100000).unwrap()
    var rest = g.read_exact(200000 - len(chunk)).unwrap()
    chunk.extend(rest)
    print(len(chunk), chunk == big)
    print(g.read(0).unwrap(), g.read_all().unwrap() == all, g.read(5).unwrap())
    print(g.seek(0).unwrap(), g.read_all().unwrap().slice(0, 256) == all)
    print(g.seek_end(-256).unwrap(), g.read_exact(256).unwrap() == all, g.seek_end(0).unwrap())
    match g.read_exact(1) { Ok(_) => { } Err(e) => { print(e) } }
    g.seek(10).unwrap()
    match g.read_exact(300000) { Ok(_) => { } Err(e) => { print(e) } }
    match g.read(-1) { Ok(_) => { } Err(e) => { print(e) } }
    g.close().unwrap()
}
"""
    )
    dirs = both(
        src,
        tmp_path,
        '202512\ntrue\n0 255 0 255\n200000 true\nb"" true b""\n0 true\n202256 true 202512\n'
        "the file ended after 0 of 1 bytes\nthe file ended after 202502 of 300000 bytes\n"
        "read: the count is negative\n",
    )
    data = (dirs[0] / "bin").read_bytes()
    assert data[:256] == bytes(range(256)) and data[256:2256] == b"\x00\xff" * 1000
    assert data[2256:202256] == bytes(i % 251 for i in range(200000)) and data[-256:] == bytes(range(256))


def test_read_str_checks_utf8(tmp_path):
    src = (
        HEAD
        + """
fn main() {
    let d = os.args()[1]
    let p = fs.join(d, "t")
    let f = io.create(p).unwrap()
    f.write(b"caf\\xc3\\xa9").unwrap()
    f.close().unwrap()
    print(io.open(p).unwrap().read_str().unwrap())
    let g = io.create(p).unwrap()
    g.write(b"bad \\xc3(").unwrap()
    g.close().unwrap()
    match io.open(p).unwrap().read_str() { Ok(s) => { print(s) } Err(e) => { print(e) } }
}
"""
    )
    both(src, tmp_path, "café\nthe file is not valid UTF-8\n")


def test_errors(tmp_path):
    src = (
        HEAD
        + """
fn main() {
    let d = os.args()[1]
    let p = fs.join(d, "f")
    fs.write(p, "abc").unwrap()
    match io.open(fs.join(d, "missing")) { Ok(_) => { } Err(e) => { print(e.ends_with("missing: No such file or directory")) } }
    match io.open(d) { Ok(_) => { } Err(e) => { print(e.ends_with(": Is a directory")) } }
    print(io.create(fs.join(d, "no/such/dir")).is_err(), io.append(fs.join(d, "no/such/dir")).is_err())
    let r = io.open(p).unwrap()
    print(show(r.write_str("x")), show(r.write(b"x")))
    let w = io.append(p).unwrap()
    print(w.read(1).is_err(), w.read_line().is_err(), w.lines().is_err(), w.read_all().is_err())
    match w.read(1) { Ok(_) => { } Err(e) => { print(e) } }
    print(show(r.close()), show(r.close()), show(w.close()))
    let again = io.open(p).unwrap()
    print(show(r.seek(0)), r.read(1).is_err(), r.read_line().is_err(), show(again.seek(1)))
    print(again.read_all().unwrap())
    let copy = again
    print(show(copy.close()), show(again.flush()), show(io.stdout().seek(0)))
    print(show(io.stdout().close()), show(io.stdout().flush()))
    let bogus = io.File { h: 123456789 }
    print(show(bogus.flush()), show(io.File { h: -1 }.flush()))
}
"""
    )
    both(
        src,
        tmp_path,
        "true\ntrue\ntrue true\nerr file is not open for writing err file is not open for writing\n"
        "true true true true\nfile is not open for reading\nok 0 err file is closed ok 0\n"
        'err file is closed true true ok 1\nb"bc"\nok 0 err file is closed '
        "err seek: standard output and error cannot seek\nok 0 ok 0\n"
        "err file is closed err file is closed\n",
    )


def test_handles_are_not_reused_across_close(tmp_path):
    src = (
        HEAD
        + """
fn main() {
    let d = os.args()[1]
    var files: [io.File] = []
    for i in 0..300 { files.push(io.create(fs.join(d, "f" + str(i))).unwrap()) }
    for i in 0..300 { files[i].write_line(str(i * i)).unwrap() }
    for f in files { f.close().unwrap() }
    let old = files[0]
    var ok = 0
    for round in 0..20000 {
        let g = io.open(fs.join(d, "f7")).unwrap()
        if g.read_line().unwrap().unwrap() == "49" { ok += 1 }
        g.close().unwrap()
    }
    let fresh = io.open(fs.join(d, "f9")).unwrap()
    print(ok, show(old.flush()), old.read_line().is_err(), fresh.read_line().unwrap())
}
"""
    )
    both(src, tmp_path, '20000 err file is closed true Some("81")\n')


def test_flushed_at_exit(tmp_path):
    for how, code in (
        ("", 0),
        ("exit(3)", 3),
        ("let xs: [int] = []\n    print(xs[5])", 101),
    ):
        src = (
            HEAD
            + """
fn main() {
    let d = os.args()[1]
    let f = io.create(fs.join(d, "a")).unwrap()
    let g = io.append(fs.join(d, "b")).unwrap()
    for i in 0..5 { f.write_line(str(i)).unwrap() }
    g.write(b"tail").unwrap()
    let h = io.create(fs.join(d, "c")).unwrap()
    h.write_str("closed").unwrap()
    h.close().unwrap()
    let o = io.stdout()
    o.write_str("unflushed stdout")
    """
            + how
            + "\n}\n"
        )
        work = tmp_path / f"exit{code}"
        work.mkdir()
        (work / "b").write_text("head ")
        for san in (False, True):
            (work / "b").write_text("head ")
            out, err, rc = run(src, sanitize=san, args=[str(work)])
            assert rc == code, err
            assert out == "unflushed stdout", out
            assert (work / "a").read_text() == "0\n1\n2\n3\n4\n"
            assert (work / "b").read_text() == "head tail"
            assert (work / "c").read_text() == "closed"
            assert "ERROR" not in err, err


def test_stdin(tmp_path):
    src = (
        HEAD
        + """
fn main() {
    let i = io.stdin()
    print(i.read_line().unwrap())
    print(i.read(3).unwrap())
    print(i.lines().unwrap())
    print(i.read_line().unwrap(), i.read_all().unwrap())
    print(show(i.write_str("x")))
}
"""
    )
    both(
        src,
        tmp_path,
        'Some("first")\nb"sec"\n["ond", "third", "no newline"]\nNone b""\nerr file is not open for writing\n',
        stdin="first\nsecond\r\nthird\nno newline",
    )
    big = "".join(f"{i}\n" for i in range(100000))
    src2 = (
        HEAD
        + """
fn main() {
    let n = io.stdin().each_line(fn(s: str) { }).unwrap()
    print(n)
}
"""
    )
    out, err, rc = run(src2, stdin=big, args=[str(tmp_path)])
    assert (rc, out) == (0, "100000\n"), err


def test_copy(tmp_path):
    src = (
        HEAD
        + """
fn main() {
    let d = os.args()[1]
    let a = io.open(fs.join(d, "src")).unwrap()
    let b = io.create(fs.join(d, "dst")).unwrap()
    print(io.copy(a, b).unwrap())
    b.close().unwrap()
    a.close().unwrap()
}
"""
    )
    data = os.urandom(3_000_017)
    for san in (False, True):
        work = tmp_path / str(san)
        work.mkdir()
        (work / "src").write_bytes(data)
        out, err, rc = run(src, sanitize=san, args=[str(work)])
        assert (rc, out) == (0, "3000017\n"), err
        assert (work / "dst").read_bytes() == data


def test_seek_in_a_writer(tmp_path):
    src = (
        HEAD
        + """
fn main() {
    let d = os.args()[1]
    let p = fs.join(d, "w")
    let f = io.create(p).unwrap()
    f.write_str("hello world").unwrap()
    print(f.seek(6).unwrap())
    f.write_str("WORLD").unwrap()
    print(f.seek_end(0).unwrap(), f.seek_by(-5).unwrap())
    f.close().unwrap()
    print(fs.read(p).unwrap())
}
"""
    )
    both(src, tmp_path, "6\n11 6\nhello WORLD\n")
