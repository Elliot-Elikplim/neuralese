"""Building one string from n short pieces, in Neuralese, CPython and C.

python bench/strings/run.py [n ...]

Each program appends n pieces of about 12 bytes ("item 123\\n") to one string and reports the best of three runs in
milliseconds. Rows:
  +=           s += "item " + str(i) + "\\n"
  s = s + ...  u = u + "item " + str(i) + "\\n" (Python only up to 100k: quadratic there)
  join         the pieces pushed to a list, then joined once
  C            one buffer grown by doubling with realloc, snprintf per piece
All programs must build text of the same length.
"""

import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from neuralese.compiler import build  # noqa: E402

SIZES = (100_000, 1_000_000)


def measure(cmd, n):
    out = subprocess.run([*cmd, str(n)], capture_output=True, text=True, check=True).stdout
    return {k: float(v) for k, v in (line.split() for line in out.splitlines())}


def main():
    sizes = tuple(int(a) for a in sys.argv[1:]) or SIZES
    path = os.path.join(HERE, "bench.nls")
    nls = build(open(path, encoding="utf-8").read(), path=path)
    with tempfile.TemporaryDirectory() as work:
        c = os.path.join(work, "bench_c")
        subprocess.run(["cc", "-O2", "-o", c, os.path.join(HERE, "bench.c")], check=True)
        rows = {}
        for n in sizes:
            a, p, k = measure([nls], n), measure([sys.executable, os.path.join(HERE, "bench.py")], n), measure([c], n)
            assert a["size"] == p["size"] == k["size"], f"the programs built different text: {a} {p} {k}"
            rows[n] = a, p, k
    print(f"{'':16s}" + "".join(f"{f'{n:,d} pieces':>34s}" for n in sizes))
    print(f"{'':16s}" + f"{'Neuralese':>12s}{'Python':>11s}{'C':>11s}" * len(sizes))
    for label, key in (("+=", "append"), ("s = s + ...", "plus"), ("join", "join")):
        cells = ""
        for n in sizes:
            a, p, k = rows[n]
            c_cell = f"{k['append_c']:9.1f}ms" if key == "append" else f"{'':>11s}"
            p_cell = f"{p[key]:9.1f}ms" if key in p else f"{'-':>11s}"
            cells += f"{a[key]:10.1f}ms{p_cell}{c_cell}"
        print(f"{label:16s}{cells}")


if __name__ == "__main__":
    main()
