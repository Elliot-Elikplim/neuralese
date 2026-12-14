"""std.data loaders: batches of number columns as tensors, gathered by worker threads, in order or shuffled."""

from support import run

HEAD = """import std.data
import std.os
import std.fs

fn dir() -> str { return os.args()[1] }
fn p(name: str) -> str { return fs.join(dir(), name) }

# rows id, x (f32 [2]: id + 0.5, id * 2), label (id % 3); n rows
fn make(n: int) -> data.Table {
    var csv = "id,a,b,label\\n"
    for i in 0..n { csv = csv + str(i) + "," + str(i) + ".5," + str(i * 2) + "," + str(i % 3) + "\\n" }
    let _ = fs.write(p("rows.csv"), csv).unwrap()
    return data.read_csv(p("rows.csv")).unwrap().group(["a", "b"], "x", "f32").unwrap()
}

fn opts(shuffle: bool, seed: int, workers: int) -> data.Options {
    var o = data.options()
    o.shuffle = shuffle
    o.seed = seed
    o.workers = workers
    return o
}

fn same(a: [int], b: [int]) -> bool {
    if a.len() != b.len() { return false }
    for i in 0..a.len() { if a[i] != b[i] { return false } }
    return true
}

fn part(a: [int], s: int, e: int) -> [int] {
    var out: [int] = []
    for i in s..e { out.push(a[i]) }
    return out
}

# every id of an epoch in batch order, checking each batch's other columns against its ids
fn epoch_ids(ld: data.Loader, epoch: int) -> [int] {
    ld.start(epoch)
    var ids: [int] = []
    for i in 0..ld.batches() {
        let b = ld.batch(i).unwrap()
        let id = b.i64("id").unwrap()
        let x = b.f32("x").unwrap()
        let lab = b.i64("label").unwrap()
        for r in 0..b.rows() {
            let v = id.at(r)
            if x.at(r, 0) != float(v) + 0.5 || x.at(r, 1) != float(v * 2) || lab.at(r) != v % 3 { print("bad row", v) }
            ids.push(v)
        }
    }
    return ids
}
"""

MASK = (1 << 64) - 1


def mix(z):
    z = (z + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


class Rng:
    def __init__(self, key):
        self.key, self.k = key, 0

    def next(self):
        self.k += 1
        return mix((self.key + 0x9E3779B97F4A7C15 * self.k) & MASK)

    def below(self, n):
        m = self.next() * n
        lo = m & MASK
        if lo < n:
            floor = ((1 << 64) - n) % n
            while lo < floor:
                m = self.next() * n
                lo = m & MASK
        return m >> 64


def shuffle(a, r):
    for i in range(len(a) - 1, 0, -1):
        j = r.below(i + 1)
        a[i], a[j] = a[j], a[i]


def key(seed, epoch, stream):
    return mix(mix(mix(seed & MASK) ^ epoch) ^ stream)


def order(n, seed, epoch, parts=None, group=0):
    """The documented order of an epoch, written again in Python."""
    if not group:
        o = list(range(n))
        shuffle(o, Rng(key(seed, epoch, 0)))
        return o
    starts = [sum(parts[:i]) for i in range(len(parts) + 1)]
    ps = list(range(len(parts)))
    shuffle(ps, Rng(key(seed, epoch, 1)))
    out = []
    for gi, g0 in enumerate(range(0, len(parts), group)):
        grp = [r for j in ps[g0 : g0 + group] for r in range(starts[j], starts[j + 1])]
        shuffle(grp, Rng(key(seed, epoch, 2 + gi)))
        out += grp
    return out


def both(src, tmp_path, sanitizers=("", "address")):
    """Run optimised and under the sanitizers; return the optimised output (outputs must agree)."""
    outs = []
    for san in sanitizers:
        work = tmp_path / (san or "opt")
        work.mkdir()
        out, err, rc = run(HEAD + src, sanitize={"": False, "address": True, "thread": "thread"}[san], args=[str(work)])
        assert rc == 0, f"sanitize={san} exit {rc}\n{err}"
        assert "ERROR" not in err and "runtime error" not in err and "WARNING" not in err, err
        outs.append(out)
    assert all(o == outs[0] for o in outs), outs
    return outs[0]


def ints(line):
    return [int(x) for x in line.strip("[]").split(", ") if x]


def test_batches_in_order(tmp_path):
    src = """
fn main() {
    let t = make(10)
    let ld = data.loader(t, 4, opts(false, 0, 2)).unwrap()
    print(ld.batches())
    for epoch in 0..2 {
        ld.start(epoch)
        for i in 0..ld.batches() {
            let b = ld.batch(i).unwrap()
            let x = b.f32("x").unwrap()
            print(b.index(), b.rows(), x.shape(), x.dtype(), b.i64("id").unwrap().to_list(), x.to_list())
        }
    }
    var o = opts(false, 0, 0)
    o.drop_last = true
    o.columns = ["label"]
    let d = data.loader(t, 4, o).unwrap()
    d.start(0)
    print(d.batches(), d.batch(1).unwrap().i64("label").unwrap().to_list())
    let all = t.f32("x").unwrap()
    print(all.shape(), all.sum(), t.i64("id").unwrap().sum())
    ld.close()
    d.close()
}
"""
    out = both(src, tmp_path)
    rows = [
        "0 4 [4, 2] f32 [0, 1, 2, 3] [0.5, 0.0, 1.5, 2.0, 2.5, 4.0, 3.5, 6.0]",
        "1 4 [4, 2] f32 [4, 5, 6, 7] [4.5, 8.0, 5.5, 10.0, 6.5, 12.0, 7.5, 14.0]",
        "2 2 [2, 2] f32 [8, 9] [8.5, 16.0, 9.5, 18.0]",
    ]
    assert out == "3\n" + "\n".join(rows * 2) + "\n2 [1, 2, 0, 1]\n[10, 2] 140.0 45\n"


def test_shuffled_order_is_fixed_by_seed_and_epoch(tmp_path):
    # the same order with no workers, one and four, mapped or read with pread, and it is the documented one
    src = """
fn main() {
    let t = make(1000)
    let _ = t.write(p("rows.nld")).unwrap()
    let m = data.open(p("rows.nld")).unwrap()
    let r = data.open_read(p("rows.nld")).unwrap()
    for seed in [5, 6] {
        for epoch in 0..2 {
            let want = epoch_ids(data.loader(m, 64, opts(true, seed, 0)).unwrap(), epoch)
            print(want)
            for w in [1, 4] {
                if !same(epoch_ids(data.loader(m, 64, opts(true, seed, w)).unwrap(), epoch), want) { print("differs mapped", w) }
                if !same(epoch_ids(data.loader(r, 64, opts(true, seed, w)).unwrap(), epoch), want) { print("differs pread", w) }
            }
        }
    }
}
"""
    lines = both(src, tmp_path).splitlines()
    assert len(lines) == 4, lines
    assert [ints(x) for x in lines] == [order(1000, s, e) for s in (5, 6) for e in (0, 1)]


def test_shard_shuffle(tmp_path):
    src = """
fn main() {
    let t = make(1000)
    let _ = t.write_shards(p("shards"), 100).unwrap()
    let d = data.open(p("shards")).unwrap()
    var o = opts(true, 9, 3)
    o.shard_shuffle = 3
    let ld = data.loader(d, 50, o).unwrap()
    print(epoch_ids(ld, 0))
    print(epoch_ids(ld, 4))
    o.shuffle = false
    print(data.loader(d, 50, o).is_err())
}
"""
    lines = both(src, tmp_path).splitlines()
    assert ints(lines[0]) == order(1000, 9, 0, [100] * 10, 3)
    assert ints(lines[1]) == order(1000, 9, 4, [100] * 10, 3)
    assert lines[2] == "true"


def test_batches_out_of_order_and_restarts(tmp_path):
    # asking for a batch that is not next, restarting an epoch midway, closing the table before the loader
    src = """
fn main() {
    let t = make(300)
    let _ = t.write(p("rows.nld")).unwrap()
    let d = data.open(p("rows.nld")).unwrap()
    var o = opts(true, 1, 3)
    o.prefetch = 2
    let ld = data.loader(d, 7, o).unwrap()
    let full = epoch_ids(ld, 2)
    ld.start(2)
    let a = ld.batch(5).unwrap().i64("id").unwrap().to_list()
    let b = ld.batch(0).unwrap().i64("id").unwrap().to_list()
    let c = ld.batch(1).unwrap().i64("id").unwrap().to_list()
    print(same(a, part(full, 35, 42)), same(b, part(full, 0, 7)), same(c, part(full, 7, 14)))
    ld.start(2)
    let _ = ld.batch(0).unwrap()
    ld.start(3)
    let e3 = epoch_ids(ld, 3)
    print(!same(e3, full), e3.len())
    d.close()
    print(same(epoch_ids(ld, 2), full))
    ld.close()
}
"""
    assert both(src, tmp_path) == "true true true\ntrue 300\ntrue\n"


def test_loader_errors(tmp_path):
    src = """
fn err<T>(r: Result<T, str>) -> str {
    match r {
        Ok(_) => { return "ok" }
        Err(e) => { return e }
    }
}

fn main() {
    let t = make(10)
    let s = data.read_csv(p("rows.csv")).unwrap().select(["id"]).unwrap()
    let named = data.read_csv(p("rows.csv")).unwrap()
    print(err(data.loader(t, 0, data.options())))
    var o = data.options()
    o.columns = ["nope"]
    print(err(data.loader(t, 2, o)))
    o.columns = ["id", "id"]
    print(err(data.loader(t, 2, o)))
    o.columns = []
    o.prefetch = 0
    print(err(data.loader(t, 2, o)))
    let ld = data.loader(t, 4, opts(false, 0, 1)).unwrap()
    print(err(ld.batch(0)))
    ld.start(0)
    print(err(ld.batch(3)))
    let b0 = ld.batch(0).unwrap()
    print(err(b0.f64("x")))
    print(err(b0.i32("id")))
    print(err(b0.f32("nope")))
    let _ = ld.batch(1).unwrap()
    print(err(b0.i64("id")))
    print(err(t.i32("label")))
    print(err(s.f32("id")))
    print(s.i64("id").unwrap().shape())
    ld.close()
    print(err(ld.batch(0)))
    print(named.columns())
}
"""
    out = both(src, tmp_path)
    assert out.splitlines() == [
        "the batch size must be at least 1",
        'no column named "nope"',
        "a column is named twice",
        "prefetch must be at least 1",
        "start(epoch) comes before the first batch",
        "batch 3 is out of range (3 batches)",
        'column "x" is f32; take it with .f32("x")',
        'column "id" is i64; take it with .i64("id")',
        'no column named "nope"',
        "batch 0 is no longer held: take a batch's columns before the next batch() or start()",
        'column "label" is i64; take it with .i64("label")',
        'column "id" is i64; take it with .i64("id")',
        "[10]",
        "loader is closed",
        '["id", "a", "b", "label"]',
    ]


def test_str_columns_are_left_out(tmp_path):
    src = """
fn main() {
    let _ = fs.write(p("s.csv"), "name,v\\nann,1\\nbob,2\\n").unwrap()
    let t = data.read_csv(p("s.csv")).unwrap()
    let ld = data.loader(t, 2, data.options()).unwrap()
    ld.start(0)
    let b = ld.batch(0).unwrap()
    print(b.i64("v").unwrap().to_list())
    print(b.i64("name").unwrap_err())
    var o = data.options()
    o.columns = ["name"]
    print(data.loader(t, 2, o).unwrap_err())
    print(t.f32("name").unwrap_err())
}
"""
    assert both(src, tmp_path) == (
        "[1, 2]\n"
        'column "name" is not one of the loader\'s columns\n'
        'column "name" is str; a loader takes number columns\n'
        'column "name" is str, which does not make a tensor\n'
    )


def test_threads_under_thread_sanitizer(tmp_path):
    src = """
fn main() {
    let t = make(500)
    let _ = t.write(p("rows.nld")).unwrap()
    let d = data.open(p("rows.nld")).unwrap()
    var o = opts(true, 3, 4)
    o.prefetch = 3
    let ld = data.loader(d, 16, o).unwrap()
    var total = 0
    for e in 0..3 {
        for v in epoch_ids(ld, e) { total = total + v }
    }
    ld.start(0)
    let _ = ld.batch(0).unwrap()
    ld.close()
    print(total)
}
"""
    assert both(src, tmp_path, sanitizers=("thread",)) == f"{3 * sum(range(500))}\n"
