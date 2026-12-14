"""The same CSV read with Python's csv module (converting each field the way read_csv types it), pandas
read_csv with its C engine and, when pyarrow is installed, its pyarrow engine. Best of five, milliseconds."""

import csv
import sys
import time


def py_csv(path):
    cols = None
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        ids, a, b, c, d, label, name = [], [], [], [], [], [], []
        for row in r:
            ids.append(int(row[0]))
            a.append(float(row[1]))
            b.append(float(row[2]))
            c.append(float(row[3]))
            d.append(float(row[4]))
            label.append(int(row[5]))
            name.append(row[6])
        cols = a
    return sum(cols)


def best(f, n=5):
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        v = f()
        t.append((time.perf_counter() - t0) * 1000)
    return min(t), v


def main():
    path = sys.argv[1]
    which = sys.argv[2:] or ["csv", "pandas", "pyarrow"]
    if "csv" in which:
        ms, v = best(lambda: py_csv(path), 3)
        print("python_csv", ms)
        print("sum_a", v)
    import pandas as pd

    if "pandas" in which:
        ms, v = best(lambda: pd.read_csv(path)["a"].sum())
        print("pandas_c", ms)
    if "pyarrow" in which:
        try:
            import pyarrow  # noqa: F401

            ms, v = best(lambda: pd.read_csv(path, engine="pyarrow")["a"].sum())
            print("pandas_pyarrow", ms)
        except ImportError:
            pass


if __name__ == "__main__":
    main()
