"""std.net: TCP sockets whose waits (accept, read, a full write, connect) run as tasks (decision 0009, stage 3).

Each program runs optimised, under AddressSanitizer and UndefinedBehaviorSanitizer, and under ThreadSanitizer. The
std.http test at the end checks that the server answers connections at once while handlers wait, and that the
client runs requests from several tasks at the same time."""

import os
import socket
import subprocess
import tempfile
import time

import pytest

from neuralese.compiler import build
from support import ENV, run


def check(src, expected, args=()):
    path = os.path.join(tempfile.gettempdir(), "net_test.nls")  # imports of std resolve without a real file
    for san in (False, True, "thread"):
        out, err, code = run(src, sanitize=san, path=path, args=args)
        assert code == 0, f"sanitize={san}: exit {code}\n{err}"
        assert out == expected, f"sanitize={san}"
        assert "Sanitizer" not in err and "runtime error" not in err, err


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


ECHO = r"""import std.net

fn main() {
    let l = net.listen(0).unwrap()
    let port = l.port()
    let server = task(fn() {
        for i in 0..20 {
            let c = l.accept().unwrap()
            task(fn() {
                while true {
                    let s = c.read().unwrap()
                    if s == "" { break }
                    c.write(s).unwrap()
                }
                c.close()
            })
        }
    })
    var clients: [Task<int>] = []
    for i in 0..20 {
        clients.push(task(fn() -> int {
            let c = net.connect("127.0.0.1", port).unwrap()
            var got = 0
            for k in 0..50 {
                let msg = "hello " + str(i) + " " + str(k)
                c.write(msg).unwrap()
                var r = ""
                while r.len() < msg.len() { r += c.read().unwrap() }
                if r == msg { got += 1 }
            }
            c.close()
            return got
        }))
    }
    var total = 0
    for t in clients { total += t.await }
    server.await
    l.close()
    print(total)
}
"""


THREADS = r"""import std.net

fn main() {
    let l = net.listen(0).unwrap()
    let port = l.port()
    let server = spawn(fn() -> int {
        var hs: [Task<int>] = []
        for i in 0..40 {
            let c = l.accept().unwrap()
            hs.push(task(fn() -> int {
                var n = 0
                while true {
                    let s = c.read().unwrap()
                    if s == "" { break }
                    n += s.len()
                    c.write(s).unwrap()
                }
                c.close()
                return n
            }))
        }
        var bytes = 0
        for h in hs { bytes += h.await }
        return bytes
    })
    var ths: [Thread<int>] = []
    for w in 0..4 {
        ths.push(spawn(fn() -> int {
            var ts: [Task<int>] = []
            for i in 0..10 {
                ts.push(task(fn() -> int {
                    let c = net.connect("127.0.0.1", port).unwrap()
                    var got = 0
                    for k in 0..20 {
                        let msg = "w" + str(w) + " t" + str(i) + " m" + str(k)
                        c.write(msg).unwrap()
                        var r = ""
                        while r.len() < msg.len() { r += c.read().unwrap() }
                        if r == msg { got += 1 }
                    }
                    c.close()
                    return got
                }))
            }
            var n = 0
            for t in ts { n += t.await }
            return n
        }))
    }
    var total = 0
    for t in ths { total += t.join() }
    print(total, server.join() > 0)
    l.close()
}
"""


TIMEOUT = r"""import std.net
import std.os

fn main() {
    let l = net.listen(0).unwrap()
    let port = l.port()
    var ticks = [0]
    let ticker = task(fn() {
        for i in 0..10 {
            os.sleep_ms(5)
            ticks[0] += 1
        }
    })
    let quiet = task(fn() -> str {
        let c = net.connect("127.0.0.1", port).unwrap()
        let r = c.read_timeout(80)
        c.close()
        match r {
            Ok(s) => return "data " + s
            Err(e) => return e
        }
    })
    let held = l.accept().unwrap()
    print(quiet.await, ticks[0] >= 5)
    ticker.await
    held.close()
    l.close()
    match net.connect("127.0.0.1", port) {
        Ok(c) => print("connected")
        Err(e) => print(e.contains("refused"))
    }
}
"""


PLAIN = r"""import std.net

fn main() {
    let l = net.listen(0).unwrap()
    let port = l.port()
    let server = spawn(fn() -> int {
        let c = l.accept().unwrap()
        var n = 0
        while true {
            let s = c.read().unwrap()
            if s == "" { break }
            n += s.len()
            c.write(s.upper()).unwrap()
        }
        c.close()
        return n
    })
    let c = net.connect("127.0.0.1", port).unwrap()
    var out = ""
    for k in 0..100 {
        c.write("abc").unwrap()
        var r = ""
        while r.len() < 3 { r += c.read().unwrap() }
        out = r
    }
    c.close()
    print(out, server.join())
    l.close()
}
"""


BIG = r"""import std.net

fn main() {
    let l = net.listen(0).unwrap()
    let port = l.port()
    var chunk = "0123456789abcdef"
    for i in 0..12 { chunk = chunk + chunk }
    let sender = task(fn() -> int {
        let c = net.connect("127.0.0.1", port).unwrap()
        var sent = 0
        for i in 0..64 { sent += c.write(chunk).unwrap() }
        c.close()
        return sent
    })
    let c = l.accept().unwrap()
    var got = 0
    var reads = 0
    while true {
        let s = c.read().unwrap()
        if s == "" { break }
        got += s.len()
        reads += 1
    }
    c.close()
    print(sender.await, got, reads > 1)
    l.close()
}
"""


CONCURRENT = r"""import std.http
import std.os
import std.strings

fn slow(req: http.Request) -> http.Response {
    os.sleep_ms(100)
    return http.text(200, req.path)
}

fn main() {
    let port = strings.parse_int(os.args()[1]).unwrap()
    let server = spawn(fn() {
        match http.serve(port, fn(req) => slow(req)) {
            Ok(_) => print("done")
            Err(e) => print("error:", e)
        }
    })
    let base = "http://127.0.0.1:" + str(port)
    var up = false
    while !up {
        match http.get(base + "/ping") {
            Ok(r) => { up = true }
            Err(e) => os.sleep_ms(10)
        }
    }
    let start = os.clock_ns()
    var ts: [Task<str>] = []
    for i in 0..50 {
        ts.push(task(fn() -> str {
            match http.get(base + "/n" + str(i)) {
                Ok(r) => return r.body
                Err(e) => return e
            }
        }))
    }
    var ok = 0
    for i in 0..50 {
        if ts[i].await == "/n" + str(i) { ok += 1 }
    }
    let ms = (os.clock_ns() - start) / 1000000
    print(ok, ms < 1000)
    exit(0)
}
"""


def test_one_thread_serves_and_connects_with_tasks():
    # 20 server tasks and 20 client tasks on the main thread, 50 round trips each
    check(ECHO, "1000\n")


def test_tasks_on_different_threads():
    # a server thread with one task per connection, four client threads with ten tasks each
    check(THREADS, "800 true\n")


def test_read_timeout_lets_other_tasks_run_and_connect_reports_refusal():
    check(TIMEOUT, "read: timed out true\ntrue\n")


def test_sockets_without_tasks_block_the_thread():
    check(PLAIN, "ABC 300\n")


def test_a_full_send_buffer_waits_as_a_task():
    # 4 MiB through one connection: the writer waits on a full send buffer while the reader drains it
    check(BIG, "4194304 4194304 true\n")


def test_http_server_and_client_run_requests_at_the_same_time():
    # 50 requests from tasks to handlers that each sleep 100 ms: about 100 ms in all, not 5 s
    for san in (False, True, "thread"):
        out, err, code = run(
            CONCURRENT, sanitize=san, path=os.path.join(tempfile.gettempdir(), "net_test.nls"), args=[str(free_port())]
        )
        assert code == 0, err
        assert out == "50 true\n", f"sanitize={san}"
        assert "Sanitizer" not in err and "runtime error" not in err, err


IDLE_SERVER = """import std.http
import std.os
import std.strings

fn main() {
    let port = strings.parse_int(os.args()[1]).unwrap()
    match http.serve(port, fn(req) => http.text(200, "ok")) {
        Ok(_) => print("done")
        Err(e) => print("error:", e)
    }
}
"""


@pytest.mark.parametrize("sanitize", [False, True], ids=["release", "sanitized"])
def test_http_server_holds_idle_connections_and_keeps_answering(sanitize):
    exe = build(IDLE_SERVER, sanitize=sanitize, path=os.path.join(tempfile.gettempdir(), "net_test.nls"))
    port = free_port()
    proc = subprocess.Popen([exe, str(port)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=ENV)
    idle = []
    try:
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.05)
        for _ in range(2000):
            idle.append(socket.create_connection(("127.0.0.1", port), timeout=10))
        idle[0].sendall(b"GET / HTTP/1.1\r\nhost: x\r\n")  # half a request, never finished
        for _ in range(20):
            with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
                s.sendall(b"GET / HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\r\n")
                data = b""
                while chunk := s.recv(65536):
                    data += chunk
                assert data.startswith(b"HTTP/1.1 200 OK") and data.endswith(b"ok")
    finally:
        for s in idle:
            s.close()
        proc.terminate()
        _, err = proc.communicate(timeout=20)
    assert "ERROR" not in err and "runtime error" not in err, err
