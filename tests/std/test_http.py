"""std.http: the event-loop server (keep-alive, pipelining, limits, worker processes) and the client."""

import http.client
import os
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from neuralese.compiler import build
from support import ENV, EX, run

SERVER = os.path.join(EX, "web", "server.nls")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module", params=[(False, 1), (True, 1), (False, 3)], ids=["release", "sanitized", "workers"])
def server(request):
    sanitize, workers = request.param
    exe = build(open(SERVER, encoding="utf-8").read(), sanitize=sanitize, path=SERVER)
    port = free_port()
    proc = subprocess.Popen(
        [exe, str(port), str(workers)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=ENV
    )
    deadline = time.time() + 20
    while time.time() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.05)
    yield port
    proc.terminate()
    _, err = proc.communicate(timeout=20)
    assert "ERROR" not in err and "runtime error" not in err, err


def get(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, {k.lower(): v for k, v in r.getheaders()}, data


def raw(port, data, timeout=5):
    """Send raw bytes and read until the server closes or goes quiet."""
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as s:
        s.sendall(data)
        out = b""
        try:
            while chunk := s.recv(65536):
                out += chunk
        except TimeoutError:
            pass
        return out


def test_text_html_and_query_decoding(server):
    assert get(server, "GET", "/")[::2] == (200, b"hello from neuralese\n")
    status, headers, body = get(server, "GET", "/greet?name=Ama%20K+Mensah&x=1")
    assert (status, body) == (200, b"<p>hi Ama K Mensah</p>")
    assert headers["content-type"] == "text/html; charset=utf-8"
    assert get(server, "GET", "/greet")[2] == b"<p>hi stranger</p>"


def test_post_bodies_up_to_200kb(server):
    for size in (0, 1, 4096, 200_000):
        status, headers, body = get(server, "POST", "/echo", body=b"x" * size)
        assert (status, body) == (200, b'{"got": %d}' % size)
        assert headers["content-type"] == "application/json"


def test_not_found_and_redirect(server):
    assert get(server, "GET", "/missing")[0] == 404
    status, headers, _ = get(server, "GET", "/old")
    assert (status, headers["location"]) == (302, "/")


def test_keep_alive_and_pipelining(server):
    req = b"GET / HTTP/1.1\r\nHost: x\r\n\r\n"
    out = raw(server, req * 2 + b"GET /missing HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
    assert out.count(b"HTTP/1.1 200 OK") == 2 and out.count(b"HTTP/1.1 404") == 1


def test_head_request_has_no_body(server):
    out = raw(server, b"HEAD / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
    assert out.startswith(b"HTTP/1.1 200") and out.endswith(b"\r\n\r\n")


@pytest.mark.parametrize(
    "request_bytes, status",
    [
        (b"BOGUS\r\n\r\n", b"400"),
        (b"GET / HTTP/1.1\r\nHost: x\r\nX-Big: " + b"a" * 70_000 + b"\r\n\r\n", b"431"),
        (b"POST /echo HTTP/1.1\r\nHost: x\r\nContent-Length: 999999999\r\n\r\n", b"413"),
        (b"POST /echo HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: gzip\r\n\r\n", b"501"),
        (b"POST /echo HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n0\r\n\r\n", b"400"),
        (b"GET / HTTP/1.1\r\nHost: x\r\nX-A: 1\r\n folded\r\n\r\n", b"400"),
        (b"GET / HTTP/1.1\r\nBad Name: 1\r\n\r\n", b"400"),
        (b"GET / HTTP/2.0\r\nHost: x\r\n\r\n", b"505"),
        (b"get / HTTP/1.1\r\nHost: x\r\n\r\n", b"400"),
        (b"POST /echo HTTP/1.1\r\nHost: x\r\nContent-Length: abc\r\n\r\n", b"400"),
    ],
)
def test_bad_requests_are_refused(server, request_bytes, status):
    assert raw(server, request_bytes).split(b" ")[1] == status


def test_concurrent_clients(server):
    errors = []

    def client():
        try:
            c = http.client.HTTPConnection("127.0.0.1", server, timeout=10)
            for _ in range(25):
                c.request("GET", "/")
                r = c.getresponse()
                if r.read() != b"hello from neuralese\n":
                    errors.append(r.status)
            c.close()
        except OSError as e:
            errors.append(e)

    threads = [threading.Thread(target=client) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


class Upstream(BaseHTTPRequestHandler):
    """Test server for the client: plain, chunked and echo responses."""

    protocol_version = "HTTP/1.1"

    def do_GET(self):
        if self.path == "/chunked":
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            for part in (b"hello, ", b"chunked ", b"world"):
                self.wfile.write(b"%x\r\n%s\r\n" % (len(part), part))
            self.wfile.write(b"0\r\n\r\n")
            return
        body = f"path={self.path} agent={self.headers.get('User-Agent', '')!r}".encode()
        self.send_response(200 if self.path != "/teapot" else 418)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Test", "yes")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        data = self.rfile.read(int(self.headers["Content-Length"]))
        body = f"{self.headers['Content-Type']} {len(data)} {data[:5].decode()}".encode()
        self.send_response(201)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def test_client_get_post_and_chunked():
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{upstream.server_address[1]}"
    src = f"""import std.http

fn main() {{
    let a = http.get("{base}/hello?x=1").unwrap()
    print(a.status, a.body, a.headers["x-test"])
    let b = http.get("{base}/chunked").unwrap()
    print(b.status, b.body)
    let c = http.post("{base}/submit", "application/json", "{{\\"k\\": 1}}").unwrap()
    print(c.status, c.body)
    print(http.get("{base}/teapot").unwrap().status, http.status_text(418), http.status_text(404))
    print(http.get("http://127.0.0.1:1/").is_err(), http.get("ftp://example.com/").is_err())
}}
"""
    try:
        for sanitize in (False, True):
            out, err, code = run(src, sanitize=sanitize)
            assert code == 0, err
            lines = out.splitlines()
            assert lines[0].startswith("200 path=/hello?x=1 agent=") and lines[0].endswith(" yes"), out
            assert lines[1:] == [
                "200 hello, chunked world",
                '201 application/json 8 {"k":',
                "418 Status Not Found",
                "true true",
            ], out
            assert "ERROR" not in err, err
    finally:
        upstream.shutdown()


def test_files_from_a_folder(tmp_path):
    """http.file serves a built site's folder: a folder's index.html, media types, binary files, 404.html, no .."""
    (tmp_path / "site" / "about").mkdir(parents=True)
    (tmp_path / "site" / "index.html").write_text("<p>home</p>")
    (tmp_path / "site" / "about" / "index.html").write_text("<p>about</p>")
    (tmp_path / "site" / "logo.png").write_bytes(bytes([0x89, 0x50, 0x4E, 0x47, 0, 255]))
    (tmp_path / "site" / "404.html").write_text("<p>missing</p>")
    (tmp_path / "secret.txt").write_text("no")
    root = str(tmp_path / "site")
    src = (
        "import std.http\n\nfn main() {\n"
        f'    for p in ["/", "/about", "/about/", "/logo.png", "/nope", "/../secret.txt"] {{\n'
        f'        let r = http.file("{root}", p)\n'
        '        print(p, r.status, r.headers["content-type"], r.body.len())\n'
        "    }\n"
        '    print(http.mime("a/b.WOFF2"), http.mime("x.unknown"))\n'
        "}\n"
    )
    out, err, code = run(src)
    assert code == 0, err
    assert out.splitlines() == [
        "/ 200 text/html; charset=utf-8 11",
        "/about 200 text/html; charset=utf-8 12",
        "/about/ 200 text/html; charset=utf-8 12",
        "/logo.png 200 image/png 6",
        "/nope 404 text/html; charset=utf-8 14",
        "/../secret.txt 400 text/plain; charset=utf-8 9",
        "font/woff2 application/octet-stream",
    ]


ROUTER = """import std.http
import std.os

fn req(method: str, path: str) -> http.Request { return http.request_for(method, path) }

fn main() {
    var app = http.router()
    app.get("/", fn(r: http.Request, p: {str: str}) => http.text(200, "home"))
    app.get("/posts/:id", fn(r: http.Request, p: {str: str}) => http.text(200, "post " + p["id"]))
    app.post("/posts", fn(r: http.Request, p: {str: str}) => http.text(201, "made"))
    app.get("/u/:name/files/*", fn(r: http.Request, p: {str: str}) => http.text(200, p["name"] + " " + p["*"]))
    app.files("/static", "SITE")
    let cases = [["GET", "/"], ["GET", "/posts/7"], ["GET", "/posts/7/"], ["HEAD", "/posts/7"], ["POST", "/posts"],
                 ["DELETE", "/posts"], ["GET", "/u/ann/files/a/b.txt"], ["GET", "/u/ann/files"], ["GET", "/posts/7/x"],
                 ["GET", "/static"], ["GET", "/static/a.css"], ["POST", "/static/a.css"]]
    for t in cases {
        let r = app.handle(req(t[0], t[1]))
        print(t[0], t[1], r.status, r.headers.get("allow", "-"), r.body.trim())
    }
    print(http.port(8080))
    let _ = os.set_env("PORT", "3001")
    print(http.port(8080))
    let _ = os.set_env("PORT", "web")
    print(http.port(8080))
}
"""


def test_router(tmp_path):
    """http.router: patterns with :name and a last *, methods, 405 with allow, HEAD by GET, folders and port()."""
    (tmp_path / "index.html").write_text("<p>site</p>")
    (tmp_path / "a.css").write_text("p{}")
    out, err, code = run(ROUTER.replace("SITE", str(tmp_path)))
    assert code == 0, err
    assert out.splitlines() == [
        "GET / 200 - home",
        "GET /posts/7 200 - post 7",
        "GET /posts/7/ 200 - post 7",
        "HEAD /posts/7 200 - post 7",
        "POST /posts 201 - made",
        "DELETE /posts 405 POST method not allowed",
        "GET /u/ann/files/a/b.txt 200 - ann a/b.txt",
        "GET /u/ann/files 200 - ann",
        "GET /posts/7/x 404 - not found",
        "GET /static 200 - <p>site</p>",
        "GET /static/a.css 200 - p{}",
        "POST /static/a.css 404 - not found",
        "8080",
        "3001",
        "8080",
    ]
