"""Tasks: starting many, holding many alive at once, switching between two, many sleeping at once, and channels
between tasks and between tasks and threads. Best of three wall-clock
runs, with the peak memory of the best run; every run must print the same answer. When Go is installed, the same
programs written with goroutines (bench/tasks/go) run next to them: once on one thread (GOMAXPROCS=1, which is how
Neuralese tasks run) and, where the program has no shared counter, once on every processor.

python bench/tasks/run.py
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from neuralese.compiler import build  # noqa: E402

# program, argument, whether the Go version may run on every processor (no unsynchronised counter)
PROGRAMS = (
    ("spawn", 100000, True),
    ("parked", 100000, True),
    ("switch", 1000000, False),
    ("sleepers", 10000, True),
    ("local", 1000000, True),
    ("pingpong", 100000, True),
    ("fanin", 1000000, True),
)


# Peak memory comes from a small launcher written in C. A program started straight from Python would report at
# least Python's own size: Linux carries the peak of the process image that exec replaces into the new program.
LAUNCHER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
int main(int argc, char **argv) {
    (void)argc;
    pid_t p = fork();
    if (p == 0) { execv(argv[1], argv + 1); perror("exec"); _exit(127); }
    int status; struct rusage ru;
    wait4(p, &status, 0, &ru);
    fprintf(stderr, "maxrss %ld\n", ru.ru_maxrss);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128;
}
"""


def launcher(out_dir):
    src, exe = os.path.join(out_dir, "launch.c"), os.path.join(out_dir, "launch")
    with open(src, "w") as f:
        f.write(LAUNCHER)
    subprocess.run(["cc", "-O2", "-o", exe, src], check=True)
    return exe


def once(cmd, env, launch):
    t = time.perf_counter()
    p = subprocess.run([launch, *cmd], capture_output=True, text=True, env=env)
    wall = time.perf_counter() - t
    if p.returncode:
        raise SystemExit(f"{cmd} failed with {p.returncode}: {p.stderr}")
    kb = int(p.stderr.strip().splitlines()[-1].split()[1])
    return wall, kb / 1024, p.stdout.strip()


def best(cmd, launch, env=None, n=3):
    runs = [once(cmd, {**os.environ, **(env or {})}, launch) for _ in range(n)]
    answers = {r[2] for r in runs}
    assert len(answers) == 1, f"{cmd}: answers differ: {answers}"
    return min(runs)


def go(name, out_dir):
    """Build bench/tasks/go/<name>.go, or return None when Go is missing."""
    gobin = shutil.which("go") or "/usr/local/go/bin/go"
    if not os.path.exists(gobin):
        return None
    exe = os.path.join(out_dir, "go_" + name)
    env = {**os.environ, "GOCACHE": os.path.join(out_dir, "gocache"), "GO111MODULE": "off"}
    subprocess.run([gobin, "build", "-o", exe, os.path.join(HERE, "go", name + ".go")], check=True, env=env)
    return exe


def main():
    print(f"{'program':10s}{'argument':>10s}  {'version':24s}{'time':>9s}{'memory':>10s}   answer")
    with tempfile.TemporaryDirectory() as tmp:
        launch = launcher(tmp)
        for name, arg, all_procs in PROGRAMS:
            exe = build(open(os.path.join(HERE, name + ".nls")).read(), path=os.path.join(HERE, name + ".nls"))
            rows = [("Neuralese tasks", [exe, str(arg)], None)]
            g = go(name, tmp)
            if g:
                rows.append(("Go, GOMAXPROCS=1", [g, str(arg)], {"GOMAXPROCS": "1"}))
                if all_procs:
                    rows.append((f"Go, {os.cpu_count()} processors", [g, str(arg)], None))
            answers = set()
            for label, cmd, env in rows:
                t, mem, out = best(cmd, launch, env)
                answers.add(out)
                print(f"{name:10s}{arg:>10d}  {label:24s}{t * 1e3:7.0f}ms{mem:8.1f}MB   {out}")
            assert len(answers) == 1, f"{name}: answers differ: {answers}"


if __name__ == "__main__":
    main()
