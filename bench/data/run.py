"""std.data against Python's csv module and pandas, on the same CSV file on the same machine.

python bench/data/run.py [rows]

The file has an id, four floats, an integer label and a short name per row (gen.py). Every reader parses all seven
columns into typed values; each program sums column a so the results can be compared. Best of five runs (three for
Python's csv module), in milliseconds, with the file in the page cache. std.data parses pieces of the file on
several threads (up to 8); the 1-thread row sets NEURALESE_DATA_THREADS=1 to compare with the single-threaded readers. Also measured: opening the .nld file that
std.data wrote from the same table and reading column a from it.
"""

import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from neuralese.compiler import build  # noqa: E402


def lines(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return dict(line.split(None, 1) for line in out.splitlines())


def main():
    rows = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    path = os.path.join(HERE, "csv.nls")
    exe = build(open(path, encoding="utf-8").read(), path=path)
    with tempfile.TemporaryDirectory() as work:
        csv, nld = os.path.join(work, "bench.csv"), os.path.join(work, "bench.nld")
        subprocess.run([sys.executable, os.path.join(HERE, "gen.py"), csv, str(rows)], check=True)
        a = lines([exe, csv, nld])
        one = lines(["env", "NEURALESE_DATA_THREADS=1", exe, csv, nld])
        a["read_csv_1"] = one["read_csv"]
        b = lines([sys.executable, os.path.join(HERE, "csv_py.py"), csv])
    sa, sb = float(a["sum_a"]), float(b["sum_a"])
    assert abs(sa - sb) <= 1e-9 * max(1.0, abs(sb)), f"column a differs: {sa} {sb}"
    print(f"{rows:,d} rows, {os.cpu_count()} processors")
    for label, key, src in (
        (f"std.data read_csv ({os.cpu_count()} threads)", "read_csv", a),
        ("std.data read_csv (1 thread)", "read_csv_1", a),
        ("Python csv module", "python_csv", b),
        ("pandas read_csv (C engine)", "pandas_c", b),
        ("pandas read_csv (pyarrow engine)", "pandas_pyarrow", b),
        ("std.data open .nld + column a", "nld_open_column_a", a),
    ):
        if key in src:
            print(f"{label:36s}{float(src[key]):10.1f} ms")


if __name__ == "__main__":
    main()
