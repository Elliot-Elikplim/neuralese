"""The same work as bench.nls in CPython: s += piece, s = s + piece (up to 100k pieces), and "".join of a list."""

import sys
import time


def main():
    n = int(sys.argv[1])
    best = [1e18, 1e18, 1e18]
    size = 0
    for _ in range(3):
        t0 = time.perf_counter()
        s = ""
        for i in range(n):
            s += "item " + str(i) + "\n"
        best[0] = min(best[0], (time.perf_counter() - t0) * 1e3)
        size = len(s)

        if n <= 100_000:  # quadratic in CPython: u + "item " makes a new string each time
            t0 = time.perf_counter()
            u = ""
            for i in range(n):
                u = u + "item " + str(i) + "\n"
            best[1] = min(best[1], (time.perf_counter() - t0) * 1e3)
            assert u == s

        t0 = time.perf_counter()
        parts = []
        for i in range(n):
            parts.append("item " + str(i) + "\n")
        j = "".join(parts)
        best[2] = min(best[2], (time.perf_counter() - t0) * 1e3)
        assert j == s
    print("append", best[0])
    if n <= 100_000:
        print("plus", best[1])
    print("join", best[2])
    print("size", size)


if __name__ == "__main__":
    main()
