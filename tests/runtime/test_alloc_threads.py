"""The small-object allocator under threads, tested in C before the language has threads of its own.

alloc_threads.c runs producers that allocate strings and consumers that free them, so nearly every free returns a
block to another thread's heap. It is built optimised and with ThreadSanitizer (with the pool forced on, since
sanitized builds normally use malloc), and each run checks that every block arrived intact, that heaps are reused
when threads end, and that memory goes back to the threads that allocate instead of piling up where it is freed.
"""

import os
import subprocess
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.join(HERE, "..", "..", "src", "neuralese", "runtime")


def build(flags):
    exe = os.path.join(tempfile.mkdtemp(), "alloc_threads")
    r = subprocess.run(
        [
            "cc",
            *flags,
            "-std=c11",
            "-w",
            "-pthread",
            "-I",
            RUNTIME,
            os.path.join(HERE, "alloc_threads.c"),
            "-o",
            exe,
            "-lm",
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    return exe


def run(exe, prod, cons, rounds):
    r = subprocess.run([exe, str(prod), str(cons), str(rounds)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert "WARNING: ThreadSanitizer" not in r.stderr, r.stderr
    passed, bad, heaps, chunks_first, chunks_after = map(int, r.stdout.split())
    return passed, bad, heaps, chunks_first, chunks_after


@pytest.fixture(scope="module")
def optimised():
    return build(["-O2"])


@pytest.mark.parametrize("prod,cons", [(1, 1), (4, 4), (1, 7), (7, 1)])
def test_blocks_cross_threads_intact(optimised, prod, cons):
    rounds = 40000
    passed, bad, heaps, first, after = run(optimised, prod, cons, rounds)
    assert passed == 10 * prod * rounds  # one warm-up run and nine more
    assert bad == 0
    assert heaps <= prod + cons + 1  # the threads of each run reuse the heaps of the run before
    # 360k strings per producer after the warm-up would need hundreds of chunks if consumers kept what they free.
    # Ended threads leave their heaps on an idle stack, and the next run's threads take them in whatever order they
    # start, so a producer often gets a heap that held a consumer before, and the blocks it left in its old heap stay
    # there until a later run takes that heap again. Each heap can hold about one run's chunks, so the bound is per
    # heap. Blocks waiting in the queue (up to 4096) or in a remote list add a few chunks to a heap, and how many changes
    # from run to run: 1 producer and 7 consumers on CI ended at 2 chunks first and 35 after. Heaps that kept what their
    # threads freed would need about 30 chunks per producer per run, 270 or more after nine runs.
    assert after <= heaps * (first + 4) + 16, (heaps, first, after)


def test_thread_sanitizer_clean():
    exe = build(["-O1", "-g", "-fsanitize=thread", "-DNLS_FORCE_POOL"])
    passed, bad, heaps, _, _ = run(exe, 3, 3, 5000)
    assert passed == 10 * 3 * 5000
    assert bad == 0
