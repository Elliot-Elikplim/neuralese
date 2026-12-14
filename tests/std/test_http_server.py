"""std.http in production: serve_with and its settings, chunked bodies, 100 Continue, timeouts, the access log,
request ids, client addresses behind proxies, cors, graceful stop on SIGTERM and the worker supervisor."""

import http.client
import json
import os
import signal
import socket
import subprocess
import threading
import time

import pytest

from neuralese.compiler import build
from support import ENV

APP = """import std.http
import std.os
import std.strings

fn main() {
    let args = os.args()
    var cfg = http.config()
    cfg.port = strings.parse_int(args[1]).unwrap()
    cfg.workers = strings.parse_int(args[2]).unwrap()
    cfg.header_timeout_ms = 800
    cfg.idle_timeout_ms = 1500
    cfg.body_timeout_ms = 800
    cfg.max_body = 100000
    cfg.drain_ms = 5000
    cfg.proxies = 1
    var app = http.router()
    app.get("/", fn(r: http.Request, p: {str: str}) => http.text(200, "ok\\n"))
    app.get("/who", fn(r: http.Request, p: {str: str}) => http.text(200, r.remote + " " + r.id + " " + str(os.pid())))
    app.post("/echo", fn(r: http.Request, p: {str: str}) => http.text(200, r.body))
    app.get("/slow/:ms", fn(r: http.Request, p: {str: str}) => slow(p["ms"]))
    app.get("/crash", fn(r: http.Request, p: {str: str}) => crash())
    app.get("/inject", fn(r: http.Request, p: {str: str}) => inject(r))
    app.get("/empty", fn(r: http.Request, p: {str: str}) => http.respond(204, "text/plain", "ignored"))
    app.get("/safe", fn(r: http.Request, p: {str: str}) => http.hardened(http.text(200, "s"), true))
    app.delete("/items/:id", fn(r: http.Request, p: {str: str}) => http.text(200, "gone " + p["id"]))
    app.cors(["https://site.example"])
    print("listening")
    match http.serve_with(cfg, fn(req) => app.handle(req)) {
        Ok(_) => print("done")
        Err(e) => print("error:", e)
    }
}

fn slow(ms: str) -> http.Response {
    os.sleep_ms(strings.parse_int(ms).unwrap())
    return http.text(200, "slept " + ms)
}

fn crash() -> http.Response {
    let xs: [int] = []
    return http.text(200, str(xs[3]))
}

fn inject(r: http.Request) -> http.Response {
    var resp = http.text(200, "x")
    resp.headers["x-echo"] = r.param("v").unwrap_or("")
    return resp
}
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_up(port, proc=None):
    deadline = time.time() + 30
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError("the server ended: " + proc.stderr.read())
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError("the server did not start")


@pytest.fixture(scope="module")
def exe():
    return build(APP)


class Server:
    def __init__(self, exe, workers=1):
        self.port = free_port()
        self.proc = subprocess.Popen(
            [exe, str(self.port), str(workers)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=ENV
        )
        wait_up(self.port, self.proc)

    def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
        out, err = self.proc.communicate(timeout=30)
        return self.proc.returncode, out, err


@pytest.fixture
def server(exe):
    s = Server(exe)
    yield s
    s.stop()


def ask(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, {k.lower(): v for k, v in r.getheaders()}, data


def raw(port, data, timeout=5, pause=None):
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as s:
        s.sendall(data)
        if pause:
            time.sleep(pause[0])
            s.sendall(pause[1])
        out = b""
        try:
            while chunk := s.recv(65536):
                out += chunk
        except TimeoutError:
            pass
        return out


def test_chunked_bodies(server):
    body = b"5\r\nhello\r\n7;ext=1\r\n, world\r\n0\r\nTrailer-A: 1\r\n\r\n"
    out = raw(
        server.port, b"POST /echo HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n" + body
    )
    assert out.startswith(b"HTTP/1.1 200 OK") and out.endswith(b"\r\n\r\nhello, world"), out
    # arriving in pieces
    out = raw(
        server.port,
        b"POST /echo HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n3\r\nab",
        pause=(0.2, b"c\r\n0\r\n\r\n"),
    )
    assert out.endswith(b"\r\n\r\nabc"), out
    big = b"%x\r\n%s\r\n0\r\n\r\n" % (100001, b"z" * 100001)
    out = raw(server.port, b"POST /echo HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n" + big)
    assert out.startswith(b"HTTP/1.1 413"), out[:40]
    out = raw(server.port, b"POST /echo HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n")
    assert out.startswith(b"HTTP/1.1 400"), out


def test_expect_100_continue(server):
    with socket.create_connection(("127.0.0.1", server.port), timeout=5) as s:
        s.sendall(
            b"POST /echo HTTP/1.1\r\nHost: x\r\nContent-Length: 4\r\nExpect: 100-continue\r\nConnection: close\r\n\r\n"
        )
        assert s.recv(100) == b"HTTP/1.1 100 Continue\r\n\r\n"
        s.sendall(b"data")
        out = b""
        while chunk := s.recv(65536):
            out += chunk
    assert out.startswith(b"HTTP/1.1 200") and out.endswith(b"data")


def test_slow_heads_time_out_and_idle_connections_close(server):
    t0 = time.time()
    out = raw(server.port, b"GET / HTTP/1.1\r\nHost: x\r\n", timeout=10)
    assert out.startswith(b"HTTP/1.1 408 Request Timeout") and time.time() - t0 < 5, out
    # a body that stops arriving
    out = raw(server.port, b"POST /echo HTTP/1.1\r\nHost: x\r\nContent-Length: 10\r\n\r\nabc", timeout=10)
    assert out.startswith(b"HTTP/1.1 408"), out
    # a kept-alive connection that sends nothing more is closed after the idle time, without an answer
    t0 = time.time()
    out = raw(server.port, b"GET / HTTP/1.1\r\nHost: x\r\n\r\n", timeout=10)
    took = time.time() - t0
    assert out.count(b"HTTP/1.1 200") == 1 and b"408" not in out and 1.2 < took < 6, (out, took)


def test_headers_on_every_response(server):
    status, h, body = ask(server.port, "GET", "/")
    assert status == 200 and h["date"].endswith(" GMT") and h["x-request-id"] and h["connection"] == "keep-alive"
    status, h, body = ask(server.port, "GET", "/empty")
    assert status == 204 and body == b"" and "content-length" not in h
    # a header value with a line break is dropped, not sent as two headers
    status, h, _ = ask(server.port, "GET", "/inject?v=a%0d%0aset-cookie:%20x=1")
    assert status == 200 and "x-echo" not in h and "set-cookie" not in h
    status, h, _ = ask(server.port, "GET", "/safe")
    assert h["x-content-type-options"] == "nosniff" and h["strict-transport-security"].startswith("max-age=")


def test_request_ids_client_address_and_access_log(exe):
    s = Server(exe)
    try:
        _, h, body = ask(s.port, "GET", "/who", headers={"X-Forwarded-For": "6.6.6.6, 203.0.113.9"})
        remote, rid, _ = body.decode().split(" ")
        assert remote == "203.0.113.9" and rid == h["x-request-id"]
        _, h, body = ask(s.port, "GET", "/who", headers={"X-Request-Id": "abc-123"})
        assert body.decode().split(" ")[:2] == ["127.0.0.1", "abc-123"] and h["x-request-id"] == "abc-123"
        _, h, _ = ask(s.port, "GET", "/who", headers={"X-Request-Id": "bad id <script>"})
        assert h["x-request-id"] != "bad id <script>"
        ask(s.port, "GET", '/missing"path', headers={"User-Agent": 'quote " agent'})
    finally:
        code, out, err = s.stop()
    assert code == 0, err
    lines = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    assert [x["path"] for x in lines] == ["/who", "/who", "/who", '/missing"path']
    assert lines[0]["remote"] == "203.0.113.9" and lines[1]["id"] == "abc-123"
    assert lines[3]["status"] == 404 and lines[3]["agent"] == 'quote " agent' and lines[3]["method"] == "GET"
    assert all(set(x) >= {"time", "id", "remote", "method", "path", "status", "bytes", "ms"} for x in lines)


def test_cors(server):
    pre = {
        "Origin": "https://site.example",
        "Access-Control-Request-Method": "DELETE",
        "Access-Control-Request-Headers": "content-type",
    }
    status, h, _ = ask(server.port, "OPTIONS", "/items/4", headers=pre)
    assert status == 204 and h["access-control-allow-origin"] == "https://site.example"
    assert h["access-control-allow-methods"] == "DELETE" and h["access-control-allow-headers"] == "content-type"
    status, h, _ = ask(server.port, "OPTIONS", "/items/4", headers={**pre, "Origin": "https://evil.example"})
    assert status == 403 and "access-control-allow-origin" not in h
    status, h, body = ask(server.port, "DELETE", "/items/4", headers={"Origin": "https://site.example"})
    assert (status, body, h["access-control-allow-origin"], h["vary"]) == (
        200,
        b"gone 4",
        "https://site.example",
        "origin",
    )
    status, h, _ = ask(server.port, "GET", "/", headers={"Origin": "https://evil.example"})
    assert status == 200 and "access-control-allow-origin" not in h


def test_sigterm_finishes_requests_in_progress(exe):
    s = Server(exe)
    result = {}

    def slow():
        result["slow"] = ask(s.port, "GET", "/slow/700")

    t = threading.Thread(target=slow)
    t.start()
    time.sleep(0.25)
    idle = socket.create_connection(("127.0.0.1", s.port), timeout=5)  # open, never used
    s.proc.send_signal(signal.SIGTERM)
    time.sleep(0.3)
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", s.port), timeout=1).close()
    t.join(10)
    code, out, err = s.stop()
    idle.close()
    status, h, body = result["slow"]
    assert (status, body, h["connection"]) == (200, b"slept 700", "close")
    assert code == 0, err


def test_workers_are_started_again_after_a_crash(exe):
    s = Server(exe, workers=2)
    try:
        pids = {ask(s.port, "GET", "/who")[2].split(b" ")[2] for _ in range(40)}
        with pytest.raises((http.client.HTTPException, OSError)):
            ask(s.port, "GET", "/crash")
        time.sleep(0.5)
        ok = [ask(s.port, "GET", "/")[0] for _ in range(20)]
        assert ok == [200] * 20
        assert len(pids) >= 1
    finally:
        code, out, err = s.stop()
    assert code == 0, err
    assert "starting it again" in err and "panic" in err, err


def test_a_taken_port_stops_the_supervisor(exe):
    with socket.socket() as blocker:
        blocker.bind(("0.0.0.0", 0))
        blocker.listen(1)
        port = blocker.getsockname()[1]
        proc = subprocess.run([exe, str(port), "2"], capture_output=True, text=True, env=ENV, timeout=30)
    assert proc.returncode == 1 and "server: port" in proc.stderr, proc.stderr
    assert "starting it again" not in proc.stderr


def test_a_taken_port_is_an_error_with_one_process(exe):
    with socket.socket() as blocker:
        blocker.bind(("0.0.0.0", 0))
        blocker.listen(1)
        port = blocker.getsockname()[1]
        proc = subprocess.run([exe, str(port), "1"], capture_output=True, text=True, env=ENV, timeout=30)
    assert proc.returncode == 0 and "error: port" in proc.stdout, proc.stdout


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="Linux only")
def test_sanitized_build_serves_cleanly():
    exe = build(APP, sanitize=True)
    s = Server(exe)
    try:
        for _ in range(3):
            assert ask(s.port, "POST", "/echo", body=b"x" * 5000)[2] == b"x" * 5000
        raw(
            s.port,
            b"POST /echo HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n2\r\nhi\r\n0\r\n\r\n",
        )
    finally:
        code, out, err = s.stop()
    assert code == 0 and "ERROR" not in err and "runtime error" not in err, err
