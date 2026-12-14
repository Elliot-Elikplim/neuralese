"""std.data's loader against PyTorch's DataLoader, and memory mapping against pread, on the same files.

python bench/data/loader_run.py [work dir]

Two datasets, written once into the work directory (default /tmp/nldbench):
  A  1,000,000 rows of x: f32 [128] and y: i64 (the row number), one 520 MB file, which fits in memory.
  B  24 shards of 65,536 rows of x: f32 [3, 32, 32] and y, 19.3 GB, more than this machine's memory.
Warm runs time the second of two epochs, with the file in the page cache. Cold runs drop the files' pages from the
page cache first (posix_fadvise DONTNEED, checked with mincore), time the first epoch, worker start included, and
report the median of three.
On B, runs read the first part of an epoch (a set number of batches) and report rows per second.
Every run sums y over what it read; for a whole epoch that must be the sum of all row numbers.
"""

import ctypes
import json
import mmap
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
sys.path.insert(0, HERE)
import nld  # noqa: E402

from neuralese.compiler import build  # noqa: E402

LIBC = ctypes.CDLL(None, use_errno=True)
LIBC.mmap.restype = ctypes.c_void_p
LIBC.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
LIBC.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]


def files(path):
    if os.path.isdir(path):
        return sorted(os.path.join(path, f) for f in os.listdir(path) if f.endswith(".nld"))
    return [path]


def cached(path):
    """The fraction of the files' pages in the page cache."""
    total = resident = 0
    for f in files(path):
        n = os.path.getsize(f)
        fd = os.open(f, os.O_RDONLY)
        p = LIBC.mmap(None, n, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        pages = (n + 4095) // 4096
        vec = ctypes.create_string_buffer(pages)
        LIBC.mincore(p, n, vec)
        resident += sum(1 for b in vec.raw if b & 1)
        total += pages
        LIBC.munmap(p, n)
        os.close(fd)
    return resident / max(total, 1)


def evict(path):
    for f in files(path):
        fd = os.open(f, os.O_RDONLY)
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)


def make_a(path, rows=1_000_000):
    if os.path.exists(path):
        return
    rng = np.random.default_rng(0)
    cols = [("x", np.dtype("float32"), (128,)), ("y", np.dtype("int64"), ())]
    nld.write(
        path,
        rows,
        cols,
        lambda n, s, e: rng.standard_normal((e - s, 128), dtype=np.float32) if n == "x" else np.arange(s, e),
    )


def make_b(path, shards=24, per=65536):
    if os.path.exists(os.path.join(path, "dataset.json")):
        return
    os.makedirs(path, exist_ok=True)
    cols = [("x", np.dtype("float32"), (3, 32, 32)), ("y", np.dtype("int64"), ())]
    pattern = np.arange(3 * 32 * 32, dtype=np.float32).reshape(3, 32, 32)
    meta = []
    for k in range(shards):
        base = k * per

        def fill(n, s, e, base=base):
            if n == "y":
                return np.arange(base + s, base + e)
            return np.broadcast_to(pattern, (e - s, 3, 32, 32)) + np.float32(base + s)

        name = f"part-{k:05d}.nld"
        nld.write(os.path.join(path, name), per, cols, fill, chunk=4096)
        meta.append({"file": name, "rows": per})
    with open(os.path.join(path, "dataset.json"), "w") as f:
        json.dump({"format": "nld", "version": 1, "rows": shards * per, "shards": meta}, f)


def run(cmd, env=None):
    out = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, **(env or {})})
    if out.returncode:
        raise SystemExit(f"{cmd}\n{out.stderr}")
    return [ln.split() for ln in out.stdout.splitlines() if ln.startswith("epoch")]


def cold(path, cmd, env=None, times=3):
    """The median first epoch of `times` runs, with the files' pages dropped before each."""
    got = []
    for _ in range(times):
        evict(path)
        assert cached(path) < 0.01
        got.append(run(cmd, env)[0])
    return [sorted(got, key=lambda ln: float(ln[2]))[times // 2]]


def report(label, lines, which, row_bytes, total_rows=None):
    _, _, ms, rows, ysum = lines[which]
    ms, rows, ysum = float(ms), int(rows), int(ysum)
    if total_rows is not None and rows == total_rows:
        assert ysum == total_rows * (total_rows - 1) // 2, (label, ysum)
    print(f"| {label} | {ms:,.0f} | {rows / ms * 1000:,.0f} | {rows * row_bytes / ms / 1000:,.0f} |", flush=True)


HEAD = "| loader | ms | rows/s | MB/s |\n|---|---|---|---|"


def main():
    work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/nldbench"
    os.makedirs(work, exist_ok=True)
    a, b = os.path.join(work, "a.nld"), os.path.join(work, "b")
    make_a(a)
    src = os.path.join(HERE, "loader.nls")
    exe = build(open(src, encoding="utf-8").read(), path=src)
    torch = [sys.executable, os.path.join(HERE, "loader_torch.py")]
    ra, na = 128 * 4 + 8, 1_000_000
    mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    print(f"{os.cpu_count()} processors, {mem:.1f} GB memory")
    print(f"\nA, warm (second epoch), batch 256\n\n{HEAD}")
    for shuffle in (0, 1):
        order = "shuffled" if shuffle else "in order"
        for w in (0, 4):
            for mode in ("mmap", "pread"):
                cmd = [exe, a, mode, "256", str(shuffle), str(w), "2", "0", "0"]
                report(f"std.data {mode}, {order}, {w} workers", run(cmd), 1, ra, na)
            for kind in ("memory", "memmap"):
                cmd = torch + [a, kind, "256", str(shuffle), str(w), "2", "0"]
                report(f"PyTorch {kind}, {order}, {w} workers", run(cmd), 1, ra, na)
    print(f"\nA, cold (first epoch, pages dropped first, median of 3), batch 256\n\n{HEAD}")
    for shuffle in (0, 1):
        order = "shuffled" if shuffle else "in order"
        for w in (0, 4):
            for mode in ("mmap", "pread"):
                cmd = [exe, a, mode, "256", str(shuffle), str(w), "1", "0", "0"]
                report(f"std.data {mode}, {order}, {w} workers", cold(a, cmd), 0, ra, na)
            cmd = torch + [a, "memmap", "256", str(shuffle), str(w), "1", "0"]
            report(f"PyTorch memmap, {order}, {w} workers", cold(a, cmd), 0, ra, na)
    make_b(b)
    rb = 3 * 32 * 32 * 4 + 8
    print(f"\nB, 19.3 GB, cold (median of 3), batch 64, 4 workers, the first batches of an epoch\n\n{HEAD}")
    for shuffle, group, nb in ((0, 0, 2000), (1, 0, 300), (1, 2, 2048)):
        order = "in order" if not shuffle else "shuffled" if not group else f"shard_shuffle {group} (one group)"
        for mode in ("mmap", "pread"):
            cmd = [exe, b, mode, "64", str(shuffle), "4", "1", str(nb), str(group)]
            report(f"std.data {mode}, {order}, {nb} batches", cold(b, cmd), 0, rb)
            if group:
                off = {"NEURALESE_DATA_READAHEAD": "0"}
                report(f"std.data {mode}, {order}, reader off, {nb} batches", cold(b, cmd, off), 0, rb)
        if not group:
            cmd = torch + [b, "memmap", "64", str(shuffle), "4", "1", str(nb)]
            report(f"PyTorch memmap, {order}, {nb} batches", cold(b, cmd), 0, rb)


if __name__ == "__main__":
    main()
