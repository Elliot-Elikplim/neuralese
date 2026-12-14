"""std.data: CSV into typed columns, .nld files (mapped and pread), shards, group, cast and select."""

import random

from support import run

HEAD = """import std.data
import std.os
import std.fs

fn dir() -> str { return os.args()[1] }
fn p(name: str) -> str { return fs.join(dir(), name) }
fn show<T>(r: Result<T, str>) -> str {
    match r {
        Ok(_) => { return "ok" }
        Err(e) => { return "err " + e }
    }
}
"""


def both(src, tmp_path, expected, files=None):
    """Run optimised and sanitized, each in a fresh directory holding `files` (name -> bytes)."""
    for san in (False, True):
        work = tmp_path / ("san" if san else "opt")
        work.mkdir()
        for name, data in (files or {}).items():
            (work / name).write_bytes(data)
        out, err, rc = run(HEAD + src, sanitize=san, args=[str(work)])
        assert rc == 0, f"sanitize={san} exit {rc}\n{err}"
        assert out.replace(str(work), "DIR") == expected, f"sanitize={san}\n{out}"
        assert "ERROR" not in err and "runtime error" not in err, err


def test_types_found_from_values(tmp_path):
    csv = b'name,age,score,city,mixed\nann,31,1.5,"New York, NY",1\nbob,-25,2,Paris,x\n"c ""q""",40,-3.25e2,"two\nlines",2.5\n'
    src = """
fn main() {
    let t = data.read_csv(p("a.csv")).unwrap()
    print(t.rows(), t.columns())
    for c in t.columns() { print(c, t.dtype(c).unwrap(), t.shape(c).unwrap()) }
    print(t.strs("name").unwrap())
    print(t.ints("age").unwrap(), t.floats("score").unwrap())
    print(t.strs("city").unwrap(), t.strs("mixed").unwrap())
    print(t.int_at("age", 2).unwrap(), t.float_at("score", 0).unwrap(), t.str_at("city", 1).unwrap())
}
"""
    both(
        src,
        tmp_path,
        '3 ["name", "age", "score", "city", "mixed"]\n'
        "name str []\nage i64 []\nscore f64 []\ncity str []\nmixed str []\n"
        '["ann", "bob", "c \\"q\\""]\n'
        "[31, -25, 40] [1.5, 2.0, -325.0]\n"
        '["New York, NY", "Paris", "two\\nlines"] ["1", "x", "2.5"]\n'
        "40 1.5 Paris\n",
        {"a.csv": csv},
    )


def test_line_ends_blank_lines_bom_and_separator(tmp_path):
    src = """
fn main() {
    let t = data.read_csv(p("a.csv")).unwrap()
    print(t.rows(), t.columns(), t.ints("x").unwrap(), t.strs("y").unwrap())
    let s = data.read_csv_with(p("b.csv"), data.Csv { sep: ";", types: [] }).unwrap()
    print(s.columns(), s.floats("v").unwrap())
    print(show(data.read_csv_with(p("b.csv"), data.Csv { sep: ";;", types: [] })))
}
"""
    both(
        src,
        tmp_path,
        '3 ["x", "y"] [1, 2, 3] ["a", "", "c"]\n["k", "v"] [1.5, 0.002]\nerr the separator must be one character\n',
        {"a.csv": b"\xef\xbb\xbfx,y\r\n1,a\r\n\r\n2,\r\n\n3,c", "b.csv": b"k;v\na;1.5\nb;2e-3\n"},
    )


def test_schema_types(tmp_path):
    src = """
fn main() {
    let t = data.read_csv_with(p("a.csv"), data.Csv { sep: "", types: ["i32", "f32", "", "str"] }).unwrap()
    for c in t.columns() { print(c, t.dtype(c).unwrap()) }
    print(t.ints("a").unwrap(), t.floats("b").unwrap(), t.ints("c").unwrap(), t.strs("d").unwrap())
    print(show(data.read_csv_with(p("a.csv"), data.Csv { sep: "", types: ["i32"] })))
    print(show(data.read_csv_with(p("a.csv"), data.Csv { sep: "", types: ["f64", "f64", "i8", ""] })))
    print(show(data.read_csv_with(p("big.csv"), data.Csv { sep: "", types: ["i32"] })))
    print(show(data.read_csv_with(p("a.csv"), data.Csv { sep: "", types: ["", "i64", "", ""] })))
}
"""
    both(
        src,
        tmp_path,
        "a i32\nb f32\nc i64\nd str\n"
        '[1, 2] [0.5, 3.0] [7, 8] ["9", "10"]\n'
        "err DIR/a.csv: 1 types given for 4 columns\n"
        'err DIR/a.csv: unknown type "i8" for column "c" (use i64, i32, f64, f32 or str)\n'
        'err DIR/big.csv: column "a": 3000000000 does not fit in i32\n'
        'err DIR/a.csv: line 2, column "b": "0.5" is not an integer\n',
        {"a.csv": b"a,b,c,d\n1,0.5,7,9\n2,3,8,10\n", "big.csv": b"a\n1\n3000000000\n"},
    )


def test_errors_name_the_line(tmp_path):
    src = """
fn main() {
    print(show(data.read_csv(p("fields.csv"))))
    print(show(data.read_csv(p("missing.csv"))))
    print(show(data.read_csv(p("quote.csv"))))
    print(show(data.read_csv(p("after.csv"))))
    print(show(data.read_csv(p("empty.csv"))))
    print(show(data.read_csv(p("nothere.csv"))))
    let t = data.read_csv(p("ok.csv")).unwrap()
    print(show(t.ints("b")), show(t.floats("a")), show(t.strs("a")), show(t.ints("zz")))
    print(show(t.ints_range("a", 1, 9)))
    t.close()
    print(show(t.ints("a")))
}
"""
    both(
        src,
        tmp_path,
        "err DIR/fields.csv: line 3 has 3 fields, the header has 2\n"
        'err DIR/missing.csv: line 4, column "n": a number is missing\n'
        "err DIR/quote.csv: line 2 a quoted field is not closed\n"
        "err DIR/after.csv: line 2 text after a closing quote\n"
        "err DIR/empty.csv: the file is empty, so it has no header\n"
        "err DIR/nothere.csv: No such file or directory\n"
        'err column "b" is str; ints() needs i64 or i32 err column "a" is i64; floats() needs f64 or f32 '
        'err column "a" is i64; strs() needs str err no column named "zz"\n'
        "err rows 1 to 9 are out of range for a table of 2 rows\n"
        "err table is closed\n",
        {
            "fields.csv": b"a,b\n1,2\n3,4,5\n",
            "missing.csv": b"n,s\n1,a\n2,b\n,c\n",
            "quote.csv": b'a\n"never closed\n',
            "after.csv": b'a,b\n"x"y,1\n',
            "empty.csv": b"",
            "ok.csv": b"a,b\n1,x\n2,y\n",
        },
    )


def test_numbers_parse_exactly(tmp_path):
    vals = [
        "0.1",
        "1e308",
        "2.2250738585072014e-308",
        "123456789012345678901234567890",
        "-0.0",
        "1.7976931348623157e308",
        "4.9e-324",
        "0.30000000000000004",
        "9007199254740993",
        "inf",
        "-Infinity",
        "nan",
        "  12.5 ",
        "1E+2",
    ]
    csv = ("v\n" + "\n".join(vals) + "\n").encode()
    src = """
fn main() {
    let t = data.read_csv(p("a.csv")).unwrap()
    print(t.dtype("v").unwrap())
    let f = t.floats("v").unwrap()
    let s = ["0.1", "1e308", "2.2250738585072014e-308", "123456789012345678901234567890", "-0.0",
             "1.7976931348623157e308", "4.9e-324", "0.30000000000000004", "9007199254740993", "inf", "-Infinity",
             "nan", "12.5", "1E+2"]
    var same = 0
    for i in 0..len(s) {
        if str(f[i]) == str(float(s[i])) { same += 1 } else { print("differs", s[i], f[i], float(s[i])) }
    }
    print(same, len(s))
    let n = data.read_csv(p("ints.csv")).unwrap()
    print(n.dtype("x").unwrap(), n.ints("x").unwrap())
}
"""
    both(
        src,
        tmp_path,
        "f64\n14 14\ni64 [9223372036854775807, -9223372036854775808, 7, 0]\n",
        {"a.csv": csv, "ints.csv": b"x\n9223372036854775807\n-9223372036854775808\n+7\n0\n"},
    )


def test_large_file_parsed_in_pieces(tmp_path):
    """Over 1 MB the file is split at line ends and parsed by threads; quoted newlines near the cuts must not move
    a cut, and a column with one text value far into the file becomes str everywhere."""
    rnd = random.Random(3)
    lines = ["i,f,q,late"]
    total_i = 0
    fl = []
    for i in range(60000):
        f = round(rnd.uniform(-1000, 1000), 4)
        fl.append(f)
        total_i += i
        q = '"a\nb,""c"""' if i % 7 == 0 else "plain"
        late = "oops" if i == 55555 else str(i % 13)
        lines.append(f"{i},{f},{q},{late}")
    csv = ("\n".join(lines) + "\n").encode()
    assert len(csv) > 1 << 20
    src = """
fn main() {
    let t = data.read_csv(p("big.csv")).unwrap()
    print(t.rows(), t.dtype("i").unwrap(), t.dtype("f").unwrap(), t.dtype("q").unwrap(), t.dtype("late").unwrap())
    var s = 0
    for x in t.ints("i").unwrap() { s += x }
    print(s)
    let f = t.floats("f").unwrap()
    print(f[0], f[59999])
    let q = t.strs("q").unwrap()
    print(q[0], q[1], q[7], t.str_at("late", 55555).unwrap(), t.str_at("late", 14).unwrap())
}
"""
    both(
        src,
        tmp_path,
        f'60000 i64 f64 str str\n{total_i}\n{fl[0]} {fl[59999]}\na\nb,"c" plain a\nb,"c" oops 1\n',
        {"big.csv": csv},
    )


def test_nld_round_trip_mapped_and_pread(tmp_path):
    src = """
fn main() {
    let t = data.read_csv(p("a.csv")).unwrap()
    print(t.write(p("a.nld")).unwrap())
    let m = data.open(p("a.nld")).unwrap()
    let r = data.open_read(p("a.nld")).unwrap()
    for d in [m, r] {
        print(d.rows(), d.parts(), d.columns(), d.dtype("f").unwrap())
        print(d.ints("i").unwrap(), d.floats("f").unwrap(), d.strs("s").unwrap(), d.strs_range("s", 1, 3).unwrap())
    }
    let e = data.read_csv(p("empty.csv")).unwrap()
    print(e.rows(), e.write(p("e.nld")).unwrap())
    let e2 = data.open(p("e.nld")).unwrap()
    print(e2.rows(), e2.columns(), e2.dtype("x").unwrap(), e2.strs("y").unwrap())
    print(data.convert_csv(p("a.csv"), p("c.nld")).unwrap(), data.open(p("c.nld")).unwrap().strs("s").unwrap())
}
"""
    both(
        src,
        tmp_path,
        "4\n"
        + '4 1 ["i", "f", "s"] f64\n[1, 2, 3, 4] [0.5, -1.25, 1e+100, 0.0] ["", "x", "héllo", ""] ["x", "héllo"]\n' * 2
        + '0 0\n0 ["x", "y"] str []\n4 ["", "x", "héllo", ""]\n',
        {"a.csv": 'i,f,s\n1,0.5,\n2,-1.25,x\n3,1e100,héllo\n4,0,""\n'.encode(), "empty.csv": b"x,y\n"},
    )


def test_shards_group_cast_select(tmp_path):
    src = """
fn main() {
    let t = data.read_csv(p("a.csv")).unwrap()
    let g = t.group(["p0", "p1", "p2"], "px", "f32").unwrap()
    print(g.columns(), g.dtype("px").unwrap(), g.shape("px").unwrap(), g.floats("px").unwrap())
    print(t.columns())
    print(g.write_shards(p("sh"), 2).unwrap())
    print(fs.read(fs.join(p("sh"), "dataset.json")).unwrap())
    for d in [data.open(p("sh")).unwrap(), data.open_read(p("sh")).unwrap()] {
        print(d.rows(), d.parts(), d.ints("y").unwrap(), d.floats_range("px", 1, 4).unwrap(), d.strs("name").unwrap())
    }
    let s = data.open(p("sh")).unwrap().select(["name", "y"]).unwrap()
    print(s.columns(), s.parts(), s.strs("name").unwrap())
    let c = t.cast("y", "f64").unwrap()
    print(c.dtype("y").unwrap(), c.floats("y").unwrap())
    print(show(t.cast("p0", "i64")), show(t.cast("name", "f32")), show(t.cast("y", "u8")))
    print(show(t.group(["p0", "p0"], "x", "f32")), show(t.group(["p0", "p1"], "y", "f32")))
    print(show(t.group(["p0", "name"], "x", "f32")), show(t.cast("y", "i32")))
    let i = t.group(["y", "y2"], "yy", "i32").unwrap()
    print(i.ints("yy").unwrap(), i.shape("yy").unwrap())
    print(show(g.write_shards(p("sh2"), 0)))
}
"""
    csv = b"name,p0,p1,p2,y,y2\na,0.5,1,2,1,10\nb,3,4,5.25,0,20\nc,6,7,8,1,30\nd,9,10,11,0,40\ne,12,13,14,1,50\n"
    both(
        src,
        tmp_path,
        '["name", "px", "y", "y2"] f32 [3] [0.5, 1.0, 2.0, 3.0, 4.0, 5.25, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0]\n'
        '["name", "p0", "p1", "p2", "y", "y2"]\n'
        "3\n"
        '{"format": "nld", "version": 1, "rows": 5, "shards": [\n'
        '  {"file": "part-00000.nld", "rows": 2},\n'
        '  {"file": "part-00001.nld", "rows": 2},\n'
        '  {"file": "part-00002.nld", "rows": 1}\n'
        "]}\n\n"
        + '5 3 [1, 0, 1, 0, 1] [3.0, 4.0, 5.25, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0] ["a", "b", "c", "d", "e"]\n'
        * 2
        + '["name", "y"] 1 ["a", "b", "c", "d", "e"]\n'
        "f64 [1.0, 0.0, 1.0, 0.0, 1.0]\n"
        'err column "p0" is f64; a float column does not convert to i64 '
        'err column "name" is str; only number columns convert, to number types '
        "err unknown type (use i64, i32, f64 or f32)\n"
        "err a column is named twice err another column already has that name\n"
        'err column "name" is str; only number columns convert, to number types ok\n'
        "[1, 10, 0, 20, 1, 30, 0, 40, 1, 50] [2]\n"
        "err rows per shard must be at least 1\n",
        {"a.csv": csv},
    )


def test_damaged_files_are_refused(tmp_path):
    """A good file is written, then copies of it are damaged in different ways; opening any of them is an error."""
    work = tmp_path / "w"
    work.mkdir()
    (work / "a.csv").write_bytes(b"i,s\n1,a\n2,b\n")
    out, err, rc = run(
        HEAD + 'fn main() { print(data.read_csv(p("a.csv")).unwrap().write(p("good.nld")).unwrap()) }', args=[str(work)]
    )
    assert rc == 0 and out == "2\n", err
    good = (work / "good.nld").read_bytes()

    def damaged(name, at=None, value=None, length=None):
        b = bytearray(good[: length if length is not None else len(good)])
        if at is not None:
            b[at] = value(b[at])
        (work / name).write_bytes(bytes(b))

    damaged("short.nld", length=30)
    damaged("cut.nld", length=len(good) - 4096)
    damaged("magic.nld", 0, lambda x: 88)
    damaged("sum.nld", 45, lambda x: x ^ 1)
    damaged("ver.nld", 8, lambda x: 9)
    (work / "d").mkdir()
    (work / "e").mkdir()
    (work / "e" / "dataset.json").write_text('{"shards": [{"file": "../good.nld"}]}')
    src = """
fn main() {
    for f in ["short.nld", "cut.nld", "magic.nld", "sum.nld", "ver.nld", "a.csv"] {
        print(show(data.open(p(f))), show(data.open_read(p(f))))
    }
    print(show(data.open(p("d"))))
    print(show(data.open(p("e"))))
    print(data.open(p("good.nld")).unwrap().strs("s").unwrap())
}
"""
    expected = (
        "err DIR/short.nld: not a .nld file (too short) err DIR/short.nld: not a .nld file (too short)\n"
        'err DIR/cut.nld: damaged .nld file: column "s" does not fit in the file '
        'err DIR/cut.nld: damaged .nld file: column "s" does not fit in the file\n'
        "err DIR/magic.nld: not a .nld file err DIR/magic.nld: not a .nld file\n"
        "err DIR/sum.nld: damaged .nld header (checksum) err DIR/sum.nld: damaged .nld header (checksum)\n"
        "err DIR/ver.nld: .nld version 9; this program reads version 1 "
        "err DIR/ver.nld: .nld version 9; this program reads version 1\n"
        "err DIR/a.csv: not a .nld file err DIR/a.csv: not a .nld file\n"
        "err DIR/d/dataset.json: No such file or directory\n"
        "err dataset.json: a shard name must be a plain file name in the same directory\n"
        '["a", "b"]\n'
    )
    for san in (False, True):
        out, err, rc = run(HEAD + src, sanitize=san, args=[str(work)])
        assert rc == 0, err
        assert out.replace(str(work), "DIR") == expected, out
