"""std.io against the std.fs path it replaces and against C stdio, on the same lines of text.

python bench/io/run.py

Each program writes n lines of about 33 bytes, reads them back and copies the file in 64 KiB pieces, in a temporary
directory, and reports the best of five runs in milliseconds. The file is in the page cache, so this measures the
cost of the calls, not the disk. All programs must count the same number of characters.

Rows:
  write   Neuralese: fs.append per line (old path, opens the file each time), all text joined then one fs.write,
          io write_line per line. C: fputs per line.
  read    Neuralese: fs.read_lines, io read_line in a loop, io each_line. C: getline.
  keep    every line kept in a list until the end. Neuralese: fs.read_lines, io lines. C: getline, a malloc'd copy
          of each line in a growing array, all freed at the end.
  copy    Neuralese: io.copy. C: fread and fwrite with a 64 KiB buffer.
"""

import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from neuralese.compiler import build  # noqa: E402

SIZES = (100_000, 1_000_000)
ROWS = (
    ("write: fs.append per line", "write_fs_append"),
    ("write: join, one fs.write", "write_fs_join"),
    ("write: io write_line", "write_io"),
    ("write: C fputs", "write_c"),
    ("read: fs.read_lines", "read_fs_lines"),
    ("read: io read_line", "read_io_line"),
    ("read: io each_line", "read_io_each"),
    ("read: C getline", "read_c"),
    ("keep: fs.read_lines", "read_fs_lines"),
    ("keep: io lines", "read_io_lines"),
    ("keep: C getline + copies", "keep_c"),
    ("copy: io.copy", "copy_io"),
    ("copy: C fread/fwrite", "copy_c"),
)


def measure(cmd, work, n):
    out = subprocess.run([*cmd, work, str(n)], capture_output=True, text=True, check=True).stdout
    return {k: float(v) for k, v in (line.split() for line in out.splitlines())}


def main():
    path = os.path.join(HERE, "bench.nls")
    nls = build(open(path, encoding="utf-8").read(), path=path)
    with tempfile.TemporaryDirectory() as work:
        c = os.path.join(work, "bench_c")
        subprocess.run(["cc", "-O2", "-o", c, os.path.join(HERE, "bench.c")], check=True)
        results = {}
        for n in SIZES:
            a, b = measure([nls], work, n), measure([c], work, n)
            assert a["chars"] == b["chars"], f"the programs read different text: {a} {b}"
            results[n] = {**a, **b}
    print(f"{'':28s}" + "".join(f"{n:>14,d} lines" for n in SIZES))
    for label, key in ROWS:
        cells = "".join(f"{results[n][key]:17.1f} ms" if key in results[n] else f"{'-':>20s}" for n in SIZES)
        print(f"{label:28s}{cells}")


if __name__ == "__main__":
    main()
