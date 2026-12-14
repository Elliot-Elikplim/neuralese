"""The std.tls server against real TLS 1.3 clients: Go's crypto/tls (with X25519MLKEM768), OpenSSL through Python's
ssl module and `openssl s_client`, and std.tls's own client; then https through http.serve_tls."""

import datetime
import http.client
import http.server
import os
import re
import shutil
import signal
import socket
import ssl
import subprocess
import threading
import time

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from neuralese.compiler import build
from support import ENV, run

PEER = os.path.join(os.path.dirname(__file__), "..", "peers", "tls13client")


def go_binary():
    for go in (shutil.which("go"), "/usr/local/go/bin/go"):
        if go and os.path.exists(go):
            v = subprocess.run([go, "env", "GOVERSION"], capture_output=True, text=True).stdout.strip()
            m = re.match(r"go1\.(\d+)", v)
            if m and int(m.group(1)) >= 24:
                return go
    return None


GO = go_binary()

SERVER = """
import std.net
import std.os
import std.tls

extern fn nls_net_read_bytes(fd: int, timeout_ms: int) -> bytes
extern fn nls_net_write_bytes(fd: int, b: bytes, timeout_ms: int) -> int
extern fn nls_sys_error() -> str
extern fn nls_os_line_buffered()

fn groups(s: str) -> [tls.Group] {
    var out: [tls.Group] = []
    for n in s.split(",") {
        for g in tls.all_groups() {
            if n == g.name() { out.push(g) }
        }
    }
    return out
}

fn suites(s: str) -> [tls.Suite] {
    if s == "default" { return tls.default_suites() }
    var out: [tls.Suite] = []
    for n in s.split(",") {
        for x in [tls.Suite.Aes128GcmSha256, tls.Suite.Aes256GcmSha384, tls.Suite.ChaCha20Poly1305Sha256] {
            if n == x.name() { out.push(x) }
        }
    }
    return out
}

fn flush(fd: int, s: tls.Server) -> Result<int, str> {
    var srv = s
    let o = srv.take_output()
    if len(o) > 0 && nls_net_write_bytes(fd, o, 10000) < 0 { return Err(nls_sys_error()) }
    return Ok(0)
}

fn serve_one(fd: int, cfg: tls.ServerConfig, n: int) -> Result<str, str> {
    let box = [tls.server(cfg)]
    var data = b""
    while !box[0].connected() || len(data) < n {
        let b = nls_net_read_bytes(fd, 10000)
        if len(b) == 0 { return Err("closed: " + nls_sys_error()) }
        let r = box[0].feed(b)
        let o = box[0].take_output()
        if len(o) > 0 { let _ = nls_net_write_bytes(fd, o, 10000) }
        let _ = r?
        data.extend(box[0].take_data())
    }
    if n > 0 { let _ = box[0].send(data)? }
    box[0].close()
    let o = box[0].take_output()
    let _ = nls_net_write_bytes(fd, o, 10000)
    var proto = box[0].alpn
    if proto == "" { proto = "-" }
    var host = box[0].host
    if host == "" { host = "-" }
    return Ok(box[0].key_group().name() + " " + box[0].cipher().name() + " " + proto + " host=" + host +
        " retried=" + str(box[0].retried) + " got=" + str(len(data)))
}

fn main() {
    nls_os_line_buffered()                  # the port reaches the test at once
    let a = os.args()
    match tls.server_config_files(a[1], a[2]) {
        Ok(c) => {
            var cfg = c
            cfg.groups = groups(a[3])
            cfg.suites = suites(a[4])
            if a[5] == "-" {
                let none: [str] = []
                cfg.alpn = none
            } else {
                cfg.alpn = a[5].split(",")
            }
            let l = net.listen(0).unwrap()
            print(l.port())
            let conn = l.accept().unwrap()
            match serve_one(conn.fd, cfg, int(a[6])) {
                Ok(s) => print("OK " + s)
                Err(e) => print("ERR " + e)
            }
            conn.close()
        }
        Err(e) => print("CONFIG " + e)
    }
}
"""

CLIENT = """
import std.fs
import std.os
import std.tls
import std.x509

fn groups(s: str) -> [tls.Group] {
    var out: [tls.Group] = []
    for n in s.split(",") {
        for g in tls.all_groups() {
            if n == g.name() { out.push(g) }
        }
    }
    return out
}

fn session(a: [str]) -> Result<str, str> {
    let roots = x509.parse_pem(fs.read(a[3])?)?
    var cfg = tls.config_with_roots("localhost", roots)
    cfg.groups = groups(a[4])
    cfg.shares = groups(a[5])
    var conn = tls.connect_with(a[1], int(a[2]), cfg)?
    let _ = conn.write_str("ping")?
    let got = conn.read_all()?
    conn.close()
    return Ok(conn.group().name() + " retried=" + str(conn.tls.retried) + " echo=" + str(got == b"ping"))
}

fn main() {
    match session(os.args()) {
        Ok(s) => print("OK " + s)
        Err(e) => print("ERR " + e)
    }
}
"""

NOW = datetime.datetime.now(datetime.timezone.utc)
DAY = datetime.timedelta(days=1)


def cert(subject, key, issuer, issuer_key, ca, sans=()):
    b = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, subject)]))
        .issuer_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, issuer)]))
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(NOW - DAY)
        .not_valid_after(NOW + 30 * DAY)
        .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(issuer_key.public_key()), critical=False)
    )
    if ca:
        b = b.add_extension(x509.KeyUsage(False, False, False, False, False, True, True, False, False), critical=True)
    else:
        b = b.add_extension(x509.SubjectAlternativeName([x509.DNSName(s) for s in sans]), critical=False)
        b = b.add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
    return b.sign(issuer_key, hashes.SHA256())


def pem(c):
    return c.public_bytes(serialization.Encoding.PEM)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("tlsserver")
    root_key = ec.generate_private_key(ec.SECP256R1())
    root = cert("Test Root", root_key, "Test Root", root_key, True)
    mid_key = ec.generate_private_key(ec.SECP256R1())
    mid = cert("Test Intermediate", mid_key, "Test Root", root_key, True)
    leaf_key = ec.generate_private_key(ec.SECP256R1())
    leaf = cert("localhost", leaf_key, "Test Intermediate", mid_key, False, sans=["localhost"])
    (d / "roots.pem").write_bytes(pem(root))
    (d / "chain.pem").write_bytes(pem(leaf) + pem(mid))
    (d / "pkcs8.key").write_bytes(
        leaf_key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )
    )
    (d / "sec1.key").write_bytes(
        leaf_key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL, serialization.NoEncryption()
        )
    )
    other = ec.generate_private_key(ec.SECP256R1())
    (d / "other.key").write_bytes(
        other.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    rsa_key = rsa.generate_private_key(65537, 2048)
    (d / "rsa.pem").write_bytes(pem(cert("localhost", rsa_key, "Test Root", root_key, False, sans=["localhost"])))
    (d / "rsa.key").write_bytes(
        rsa_key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )
    )
    (d / "encrypted.key").write_bytes(
        leaf_key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.BestAvailableEncryption(b"pw")
        )
    )
    exe = build(SERVER)
    return d, exe


class Server:
    def __init__(self, setup, key="pkcs8.key", groups="X25519MLKEM768,x25519", suites="default", alpn="http/1.1", n=0):
        d, exe = setup
        self.proc = subprocess.Popen(
            [exe, str(d / "chain.pem"), str(d / key), groups, suites, alpn, str(n)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=ENV,
        )
        line = self.proc.stdout.readline().strip()
        assert line.isdigit(), line + self.proc.stderr.read()
        self.port = int(line)

    def result(self):
        out, err = self.proc.communicate(timeout=30)
        assert self.proc.returncode == 0, err
        return out.strip()


def go_client(setup, port, curves="", alpn="", send=0, extra=()):
    d, _ = setup
    peer = str(d / "goclient")
    if not os.path.exists(peer):
        subprocess.run([GO, "build", "-o", peer, "."], cwd=PEER, check=True, env={**os.environ, "GOFLAGS": "-mod=mod"})
    args = [peer, "-addr", f"127.0.0.1:{port}", "-roots", str(d / "roots.pem"), "-send", str(send), *extra]
    if curves:
        args += ["-curves", curves]
    if alpn:
        args += ["-alpn", alpn]
    return subprocess.run(args, capture_output=True, text=True, timeout=60).stdout.strip()


needs_go = pytest.mark.skipif(GO is None, reason="needs Go 1.24 or newer")


@needs_go
def test_go_client_gets_the_hybrid_and_the_chain(setup):
    s = Server(setup, n=5000)
    client = go_client(setup, s.port, alpn="h2,http/1.1", send=5000)
    assert client.startswith("OK TLS_") and client.endswith(" http/1.1 true"), client
    assert s.result() == "OK X25519MLKEM768 " + client.split(" ")[1] + " http/1.1 host=localhost retried=false got=5000"


@needs_go
def test_go_client_with_x25519_only(setup):
    s = Server(setup, alpn="-", n=40000)
    client = go_client(setup, s.port, curves="x25519", send=40000)
    assert client.endswith(" - true"), client
    assert s.result().startswith("OK x25519 ")


@needs_go
@pytest.mark.parametrize("suite", ["TLS_AES_256_GCM_SHA384", "TLS_CHACHA20_POLY1305_SHA256", "TLS_AES_128_GCM_SHA256"])
def test_each_cipher_suite(setup, suite):
    s = Server(setup, suites=suite, n=100)
    client = go_client(setup, s.port, send=100)
    assert client.startswith("OK " + suite) and client.endswith(" true"), client
    assert s.result().startswith("OK X25519MLKEM768 " + suite)


@needs_go
def test_go_client_with_p256_only(setup):
    """secp256r1 is accepted when the server lists it, for clients that offer nothing else."""
    s = Server(setup, groups="X25519MLKEM768,x25519,secp256r1", n=3000)
    client = go_client(setup, s.port, curves="P256", send=3000)
    assert client.startswith("OK") and client.endswith(" true"), client
    assert s.result().startswith("OK secp256r1 "), s.result()


@needs_go
def test_a_client_with_no_common_group_or_old_tls_is_refused(setup):
    s = Server(setup)
    client = go_client(setup, s.port, curves="P256")
    assert client.startswith("ERR") and "handshake failure" in client, client
    assert "no key exchange group in common" in s.result()
    s = Server(setup)
    client = go_client(setup, s.port, extra=("-max-version-12",))
    assert client.startswith("ERR") and "protocol version" in client, client
    assert "does not offer TLS 1.3" in s.result()


def test_hello_retry_request_moves_a_client_to_the_hybrid(setup):
    """A client that supports X25519MLKEM768 but sent only an X25519 share is asked for the hybrid."""
    d, _ = setup
    s = Server(setup, n=4)
    out, err, code = run(
        CLIENT, args=["127.0.0.1", str(s.port), str(d / "roots.pem"), "X25519MLKEM768,x25519", "x25519"]
    )
    assert code == 0, err
    assert out.strip() == "OK X25519MLKEM768 retried=true echo=true", out
    assert "OK X25519MLKEM768 " in (r := s.result()) and "retried=true got=4" in r, r


def test_openssl_client_through_python(setup):
    d, _ = setup
    s = Server(setup, key="sec1.key", n=3)
    ctx = ssl.create_default_context(cafile=str(d / "roots.pem"))
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.set_alpn_protocols(["http/1.1"])
    with socket.create_connection(("127.0.0.1", s.port)) as raw, ctx.wrap_socket(raw, server_hostname="localhost") as c:
        assert c.version() == "TLSv1.3" and c.selected_alpn_protocol() == "http/1.1"
        c.sendall(b"abc")
        assert c.recv(10) == b"abc"
    assert s.result().startswith("OK ")


@pytest.mark.skipif(shutil.which("openssl") is None, reason="needs the openssl command")
def test_openssl_s_client(setup):
    d, _ = setup
    s = Server(setup, n=6)
    p = subprocess.run(
        [
            "openssl",
            "s_client",
            "-connect",
            f"127.0.0.1:{s.port}",
            "-servername",
            "localhost",
            "-CAfile",
            str(d / "roots.pem"),
            "-tls1_3",
            "-ign_eof",
            "-quiet",
        ],
        input=b"hello\n",
        capture_output=True,
        timeout=30,
    )
    assert p.stdout == b"hello\n", (p.stdout, p.stderr)
    assert s.result().startswith("OK ")


def test_configuration_errors(setup):
    d, _ = setup
    cases = {
        "other.key": "the private key does not belong to the certificate",
        "encrypted.key": "the private key is encrypted",
        "roots.pem": "no EC PRIVATE KEY or PRIVATE KEY block",
        "missing.key": "tls: ",
    }
    for key, want in cases.items():
        proc = subprocess.run(
            [setup[1], str(d / "chain.pem"), str(d / key), "x25519", "default", "-", "0"],
            capture_output=True,
            text=True,
            env=ENV,
            timeout=30,
        )
        assert proc.stdout.startswith("CONFIG ") and want in proc.stdout, (key, proc.stdout)
    proc = subprocess.run(
        [setup[1], str(d / "rsa.pem"), str(d / "rsa.key"), "x25519", "default", "-", "0"],
        capture_output=True,
        text=True,
        env=ENV,
        timeout=30,
    )
    assert "only ECDSA P-256 keys are supported" in proc.stdout, proc.stdout


HTTPS = """
import std.http
import std.os
import std.strings
import std.tls

fn main() {
    let a = os.args()
    var cfg = http.config()
    cfg.port = strings.parse_int(a[3]).unwrap()
    cfg.header_timeout_ms = 1000
    var app = http.router()
    app.get("/", fn(r: http.Request, p: {str: str}) => http.hardened(http.text(200, "secure\\n"), true))
    app.post("/echo", fn(r: http.Request, p: {str: str}) => http.text(200, r.body))
    let tc = tls.server_config_files(a[1], a[2]).unwrap()
    match http.serve_tls(cfg, tc, fn(req) => app.handle(req)) {
        Ok(_) => print("done")
        Err(e) => print("error:", e)
    }
}
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_https_server(setup):
    d, _ = setup
    exe = build(HTTPS)
    port = free_port()
    proc = subprocess.Popen(
        [exe, str(d / "chain.pem"), str(d / "pkcs8.key"), str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=ENV,
    )
    try:
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.05)
        ctx = ssl.create_default_context(cafile=str(d / "roots.pem"))
        c = http.client.HTTPSConnection("localhost", port, context=ctx, timeout=10)
        for _ in range(3):  # several requests on one connection
            c.request("GET", "/")
            r = c.getresponse()
            assert (r.status, r.read()) == (200, b"secure\n")
            assert r.getheader("strict-transport-security").startswith("max-age=")
        big = os.urandom(300_000)
        c.request("POST", "/echo", body=big)
        r = c.getresponse()
        assert r.read() == big
        c.close()
        # a client that never finishes the handshake is dropped after header_timeout_ms
        t0 = time.time()
        with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall(b"\x16\x03\x01\x00")
            assert s.recv(100) == b""
        assert time.time() - t0 < 5
        # plain http on the https port gets an alert, not a hang
        with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
            assert s.recv(100)[:1] in (b"\x15", b"")
    finally:
        proc.send_signal(signal.SIGTERM)
        out, err = proc.communicate(timeout=30)
    assert proc.returncode == 0, err
    assert '"path":"/echo"' in out


FETCH = """
import std.http
import std.os

fn main() {
    let a = os.args()
    for path in ["/", "/chunked", "/empty"] {
        match http.get(a[1] + path) {
            Ok(r) => print(r.status, r.body.len(), r.body.slice(0, min(r.body.len(), 20)))
            Err(e) => print("ERR", e)
        }
    }
    let h: {str: str} = {"x-test": "1"}
    match http.request("HEAD", a[1] + "/", h, "") {
        Ok(r) => print(r.status, r.body.len())
        Err(e) => print("ERR", e)
    }
    match http.post(a[1] + "/echo", "text/plain", "posted body") {
        Ok(r) => print(r.status, r.body)
        Err(e) => print("ERR", e)
    }
    print(http.get("https://localhost:1/").is_err(), http.get("ftp://x/").is_err())
}
"""


class Origin(http.server.BaseHTTPRequestHandler):
    """An https server on Python's ssl module (OpenSSL) for the std.http client."""

    protocol_version = "HTTP/1.1"

    def do_GET(self):
        if self.path == "/chunked":
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for part in (b"a" * 7000, b"b" * 9000):
                self.wfile.write(b"%x\r\n%s\r\n" % (len(part), part))
            self.wfile.write(b"0\r\n\r\n")
            return
        if self.path == "/empty":
            self.send_response(204)
            self.end_headers()
            return
        body = b"hello over openssl"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length", "18")
        self.end_headers()

    def do_POST(self):
        data = self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def test_https_client_against_openssl(setup):
    d, _ = setup
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Origin)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(str(d / "chain.pem"), str(d / "pkcs8.key"))
    srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        out, err, code = run(
            FETCH, args=[f"https://localhost:{srv.server_address[1]}"], env={"SSL_CERT_FILE": str(d / "roots.pem")}
        )
        # the certificate is checked: with only the system's roots the test root is not trusted
        untrusted, _, _ = run(FETCH, args=[f"https://localhost:{srv.server_address[1]}"])
    finally:
        srv.shutdown()
    assert code == 0, err
    assert out.splitlines() == [
        "200 18 hello over openssl",
        "200 16000 aaaaaaaaaaaaaaaaaaaa",
        "204 0 ",
        "200 0",
        "200 posted body",
        "true true",
    ], out
    assert untrusted.splitlines()[0].startswith("ERR tls:") and "trusted" in untrusted.splitlines()[0], untrusted
