"""std.os: arguments, environment, time, processes."""

import os
import subprocess

from neuralese.compiler import build
from support import run

PROGRAM = """import std.os

fn main() {
    let a = os.args()
    print(a.len(), a[1], a[2])
    print(os.env("NLS_TEST_VALUE"), os.env("NLS_TEST_UNSET_NAME"))
    let t0 = os.time_ms()
    let c0 = os.clock_ns()
    os.sleep_ms(20)
    print(os.time_ms() - t0 >= 15, os.clock_ns() - c0 >= 15000000, os.cpus() > 0, os.pid() > 0)
    let r = os.run("echo hello; echo world; exit 3").unwrap()
    print(r.code, r.out)
    print(os.run("true").unwrap().code)
    print("before")
    print(os.call("echo called; echo to-err >&2; exit 5").unwrap())
}
"""


def test_args_env_time_and_commands():
    for sanitize in (False, True):
        out, err, code = run(PROGRAM, sanitize=sanitize, args=["first", "sécond"], env={"NLS_TEST_VALUE": "42"})
        assert code == 0, err
        assert (
            out == '3 first sécond\nSome("42") None\ntrue true true true\n3 hello\nworld\n\n0\nbefore\ncalled\n5\n'
        ), out
        assert err.endswith("to-err\n"), err


def test_pid_is_the_process():
    out, err, code = run("import std.os\nfn main() { print(os.pid()) }\n")
    assert code == 0 and int(out) != os.getpid()


def test_cwd(tmp_path):
    src = "import std.os\nfn main() { print(os.cwd()) }\n"
    exe = build(src)
    r = subprocess.run([exe], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout == os.path.realpath(tmp_path) + "\n"
