"""Test setup: import the package from src/ without installing it, and find the NLZ reference interpreter.

The kernel tests compare every result against the NLZ reference interpreter (repository Elliot-Elikplim/nlz). It is
looked for at NLZ_PATH, then next to this repository; without it those tests are skipped.
"""

import os
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("NLZ_PATH", os.path.join(HERE, "..", "..", "nlz")))

# The Python compiler recurses once per nesting level. Python 3.10 and 3.11 count calls into C (comparisons, hashing)
# against the same limit of 1,000, which the larger checker cases pass; from 3.12 those are counted apart.
sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))


# CI helpers. Both do nothing unless their environment variable is set.
#
# NEURALESE_TEST_SHARD=K/N runs the K-th of N parts of the suite (1-based), so N jobs together run every test once.
#
# NEURALESE_FLAKY_REPORT=FILE: with pytest-rerunfailures (--reruns 1), a test that failed and then passed on its rerun
# is flaky. Each one is written to FILE (one "nodeid<TAB>first line of the failure" per line) and to the GitHub job
# summary, marked "known" if tests/flaky.txt lists it and "new" otherwise. The run still passes.

_reruns = {}


def pytest_configure(config):
    # every program the suite compiles is also compiled by the self-hosted compiler, and must give the same C
    from selfhost import samec

    samec.install()


_passed = set()
_results: dict = {}


def pytest_collection_modifyitems(config, items):
    shard = os.environ.get("NEURALESE_TEST_SHARD")
    if not shard:
        return
    k, n = (int(x) for x in shard.split("/"))
    if not 1 <= k <= n:
        raise ValueError(f"NEURALESE_TEST_SHARD={shard}: expected K/N with 1 <= K <= N")
    # By a hash of the test's id, so adding a test does not move the others to another shard (each shard keeps its
    # own build cache in CI).
    mine = [it for it in items if zlib.crc32(it.nodeid.encode()) % n == k - 1]
    config.hook.pytest_deselected(items=[it for it in items if zlib.crc32(it.nodeid.encode()) % n != k - 1])
    items[:] = mine


def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n").replace("\r", "\\r")


def pytest_runtest_logreport(report):
    # NLTEST_PYRESULTS=FILE: one line per test, written as each test ends, for nltest, which runs these files in
    # parallel (tests/runner/pytests.nls): node id, outcome (passed, failed, skipped, error), milliseconds, and the
    # failure or skip reason, separated by tabs (tab, newline, carriage return and backslash escaped).
    out = os.environ.get("NLTEST_PYRESULTS")
    if out:
        state = _results.setdefault(report.nodeid, ["passed", 0, ""])
        state[1] += int(report.duration * 1000)
        if report.failed:
            if report.when == "call":
                state[0], state[2] = "failed", report.longreprtext
            elif state[0] != "failed":
                state[0], state[2] = "error", f"error in {report.when}: {report.longreprtext}"
        elif report.skipped and state[0] == "passed":
            reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
            state[0], state[2] = "skipped", reason
        if report.when == "teardown":
            with open(out, "a", encoding="utf-8") as f:
                f.write(f"{_esc(report.nodeid)}\t{state[0]}\t{state[1]}\t{_esc(state[2])}\n")
    if report.outcome == "rerun":
        lines = report.longreprtext.splitlines()
        first = next((ln[1:].strip() for ln in lines if ln.startswith("E ")), lines[-1] if lines else "")
        _reruns.setdefault(report.nodeid, first[:200])
    elif report.when == "call" and report.passed:
        _passed.add(report.nodeid)


def pytest_sessionfinish(session, exitstatus):
    if hasattr(session.config, "workerinput"):
        return  # an xdist worker; the controller sees every report and writes the list
    out = os.environ.get("NEURALESE_FLAKY_REPORT")
    flaky = sorted(n for n in _reruns if n in _passed)
    if not out or not flaky:
        return
    with open(os.path.join(HERE, "flaky.txt"), encoding="utf-8") as f:
        known = {ln.split("#")[0].strip() for ln in f} - {""}
    with open(out, "w", encoding="utf-8") as f:
        for n in flaky:
            f.write(f"{n}\t{_reruns[n]}\n")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary and flaky:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(f"### Flaky tests ({len(flaky)})\n\nThese failed once and passed when run again.\n\n")
            f.write("| test | listed in tests/flaky.txt | first failure |\n|---|---|---|\n")
            for n in flaky:
                reason = _reruns[n].replace("|", "\\|")
                f.write(f"| `{n}` | {'known' if n in known else 'new'} | {reason} |\n")
