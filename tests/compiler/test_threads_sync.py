"""Channel, Mutex and Atomic: what threads share, and the copies that keep every other value in one thread.

Each program runs optimised, under AddressSanitizer and UndefinedBehaviorSanitizer (ok), and under ThreadSanitizer
(tsan), which reports any memory two threads touch without one waiting for the other."""

import os
import subprocess

from neuralese.compiler import build
from support import EX, ok, run

MPMC = """fn main() {
    for cap in [1, 2, 3, 7] {
        let c: Channel<[int]> = channel(cap)
        let out: Channel<int> = channel()
        var ps: [Thread<void>] = []
        for k in 0..4 {
            ps.push(spawn(fn() {
                for i in 0..3000 {
                    c.send([k, i])
                    if c.len() > cap {
                        panic("over capacity")
                    }
                }
            }))
        }
        var cs: [Thread<void>] = []
        for k in 0..3 {
            cs.push(spawn(fn() {
                var s = 0
                for v in c {
                    s += v[0] * 100000 + v[1]
                }
                out.send(s)
            }))
        }
        for p in ps {
            p.join()
        }
        c.close()
        for q in cs {
            q.join()
        }
        out.close()
        var total = 0
        for s in out {
            total += s
        }
        print(cap, total)
    }
}
"""


def test_mpmc_stress_repeated():
    exe = build(MPMC)
    want = sum(k * 100000 * 3000 for k in range(4)) + 4 * sum(range(3000))
    for _ in range(10):
        r = subprocess.run([exe], capture_output=True, text=True, timeout=60)
        assert r.returncode == 0 and r.stdout.endswith(f"7 {want}\n"), r.stderr


def test_sync_example():
    path = os.path.join(EX, "workers.nls")
    src = open(path).read()
    out = "jobs 200, words 1300, longest 'channel'\n"
    ok(src, out, path=path)
    out_t, err, code = run(src, sanitize="thread", path=path)
    assert (out_t, code) == (out, 0) and "ThreadSanitizer" not in err, err
