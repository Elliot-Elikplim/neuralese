"""Write the benchmark CSV: n rows of an id, four floats, an integer label and a short name.

python bench/data/gen.py out.csv n
"""

import random
import sys


def main():
    path, n = sys.argv[1], int(sys.argv[2])
    rnd = random.Random(7)
    names = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("id,a,b,c,d,label,name\n")
        for i in range(n):
            f.write(
                f"{i},{rnd.uniform(-100, 100):.6f},{rnd.gauss(0, 1):.8f},{rnd.random():.5f},"
                f"{rnd.uniform(0, 1e6):.3f},{rnd.randrange(10)},{rnd.choice(names)}{i % 97}\n"
            )


if __name__ == "__main__":
    main()
