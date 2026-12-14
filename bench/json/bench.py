"""std.json benchmark, Python side: the json module (its encoder and decoder are written in C)."""

import json
import sys
import time

n = int(sys.argv[1])
doc = [
    {"id": i, "name": f"item {i}", "price": i * 1.5 + 0.25, "active": i % 2 == 0, "tags": ["red", "large", None]}
    for i in range(n)
]
best_w = best_r = float("inf")
for _ in range(5):
    t0 = time.perf_counter()
    text = json.dumps(doc, separators=(",", ":"), ensure_ascii=False)
    t1 = time.perf_counter()
    back = json.loads(text)
    t2 = time.perf_counter()
    assert len(back) == n
    best_w, best_r = min(best_w, t1 - t0), min(best_r, t2 - t1)
print(best_w * 1e3, best_r * 1e3, len(text.encode()))
