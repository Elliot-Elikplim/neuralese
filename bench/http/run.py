"""HTTP servers: Neuralese (std.http, one task per connection, and the earlier epoll loop), Go net/http and Rust
tokio, answering GET /hello. A load generator written in Go (go/load) keeps connections busy and counts answers.

Three runs per server, each the best of three:
  keep-alive   64 connections sending requests one after another
  idle         the same with 10,000 more connections open and idle; the server's memory is read during it
  new conn     32 clients that open a new connection for every request (connection: close)

The machine has few processors, so servers and load are pinned apart: servers that use one processor run on CPU 0
and the load on the rest; servers that use two run on CPUs 0-1 and the load on 2-3.

python bench/http/run.py            (needs Go; tokio when cargo is installed)
"""

import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from neuralese.compiler import build  # noqa: E402

SECS = float(os.environ.get("BENCH_SECS", "4"))
GO = shutil.which("go") or "/usr/local/go/bin/go"
CARGO = shutil.which("cargo") or os.path.expanduser("~/.cargo/bin/cargo")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_up(port):
    deadline = time.time() + 20
    while time.time() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError("server did not start")


def rss_kb(pid):
    total = 0
    for p in [pid] + children(pid):
        try:
            with open(f"/proc/{p}/status") as f:
                total += int(re.search(r"VmRSS:\s+(\d+)", f.read()).group(1))
        except (OSError, AttributeError):
            pass
    return total


def children(pid):
    try:
        with open(f"/proc/{pid}/task/{pid}/children") as f:
            return [int(x) for x in f.read().split()]
    except OSError:
        return []


def load(load_exe, port, cpus, args, server_pid=None):
    env = {**os.environ, "GOMAXPROCS": str(len(cpus.split(",")))}
    cmd = ["taskset", "-c", cpus, load_exe, "-addr", f"127.0.0.1:{port}", "-secs", str(SECS), *args]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    mem = 0
    if server_pid:
        time.sleep(min(2.0, SECS / 2))
        mem = rss_kb(server_pid)
    out, err = p.communicate(timeout=SECS + 120)
    m = re.search(r"requests (\d+) errors (\d+) seconds ([\d.]+)", out)
    if not m:
        raise RuntimeError(err)
    return int(m.group(1)) / float(m.group(3)), int(m.group(2)), mem


def bench(name, cmd, server_cpus, load_cpus, load_exe):
    port = free_port()
    srv = subprocess.Popen(
        ["taskset", "-c", server_cpus, *[c.replace("PORT", str(port)) for c in cmd]],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        wait_up(port)
        row = [name]
        for args, mem in (
            (["-conns", "64"], False),
            (["-conns", "64", "-idle", "10000"], True),
            (["-conns", "32", "-close"], False),
        ):
            best = None
            for _ in range(3):
                rps, errs, kb = load(load_exe, port, load_cpus, args, srv.pid if mem else None)
                if best is None or rps > best[0]:
                    best = (rps, errs, kb)
                time.sleep(0.5)
            row.append(best)
        return row
    finally:
        srv.terminate()
        srv.wait(timeout=10)


def main():
    tmp = tempfile.mkdtemp()
    load_exe = os.path.join(tmp, "load")
    subprocess.run([GO, "build", "-o", load_exe, "."], cwd=os.path.join(HERE, "go", "load"), check=True)
    go_exe = os.path.join(tmp, "goserver")
    subprocess.run([GO, "build", "-o", go_exe, "."], cwd=os.path.join(HERE, "go", "server"), check=True)
    nls = build(open(os.path.join(HERE, "hello.nls")).read(), path=os.path.join(HERE, "hello.nls"))
    rust = None
    if os.path.exists(CARGO):
        target = os.path.join(tmp, "rust")
        subprocess.run(
            [CARGO, "build", "--release", "-q", "--target-dir", target], cwd=os.path.join(HERE, "rust"), check=True
        )
        rust = os.path.join(target, "release", "bench-http")

    one, two = ("0", "1,2,3"), ("0,1", "2,3")
    runs = [
        ("Neuralese tasks, 1 process", [nls, "PORT", "tasks", "1"], *one),
        ("Neuralese event loop, 1 process", [nls, "PORT", "loop", "1"], *one),
        ("Go net/http, GOMAXPROCS=1", ["env", "GOMAXPROCS=1", go_exe, "PORT"], *one),
    ]
    if rust:
        runs.append(("Rust tokio, current thread", [rust, "PORT", "1"], *one))
    runs += [
        ("Neuralese tasks, 2 processes", [nls, "PORT", "tasks", "2"], *two),
        ("Go net/http, GOMAXPROCS=2", ["env", "GOMAXPROCS=2", go_exe, "PORT"], *two),
    ]
    if rust:
        runs.append(("Rust tokio, 2 threads", [rust, "PORT", "2"], *two))

    print(f"{'server':34} {'keep-alive req/s':>17} {'idle 10k req/s':>15} {'idle memory':>12} {'new conn/s':>11}")
    for name, cmd, scpu, lcpu in runs:
        row = bench(name, cmd, scpu, lcpu, load_exe)
        ka, idle, close = row[1], row[2], row[3]
        errs = ka[1] + idle[1] + close[1]
        note = f"  ({errs} errors)" if errs else ""
        print(
            f"{name:34} {ka[0]:17,.0f} {idle[0]:15,.0f} {idle[2] / 1024:10.1f} MB {close[0]:11,.0f}{note}", flush=True
        )
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
