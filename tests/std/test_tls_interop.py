"""std.tls against a real TLS 1.3 server: Go's crypto/tls (Go 1.24 or newer, which has X25519MLKEM768), on a local
port. Skipped when no such Go is installed."""

import datetime
import os
import re
import shutil
import subprocess
import time

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from neuralese.compiler import build
from support import ENV

PEER = os.path.join(os.path.dirname(__file__), "..", "peers", "tls13")


def go_binary():
    for go in (shutil.which("go"), "/usr/local/go/bin/go"):
        if go and os.path.exists(go):
            v = subprocess.run([go, "env", "GOVERSION"], capture_output=True, text=True).stdout.strip()
            m = re.match(r"go1\.(\d+)", v)
            if m and int(m.group(1)) >= 24:
                return go
    return None


GO = go_binary()
pytestmark = pytest.mark.skipif(GO is None, reason="needs Go 1.24 or newer for the TLS peer")

CLIENT = """
import std.crypto
import std.fs
import std.os
import std.tls
import std.x509

fn groups(s: str) -> [tls.Group] {
    var out: [tls.Group] = []
    for g in tls.all_groups() {
        for n in s.split(",") {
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

fn session(a: [str]) -> Result<str, str> {
    let roots = x509.parse_pem(fs.read(a[4])?)?
    var cfg = tls.config_with_roots(a[3], roots)
    cfg.groups = groups(a[5])
    cfg.shares = groups(a[6])
    cfg.suites = suites(a[7])
    if a[8] != "-" { cfg.alpn = a[8].split(",") }
    var conn = tls.connect_with(a[1], int(a[2]), cfg)?
    let n = int(a[9])
    var sent = bytes.zeros(n)
    for i in 0..n { sent[i] = (i * 7 + i / 251) & 255 }
    if n > 0 { let _ = conn.write(sent)? }
    let got = conn.read_all()?
    conn.close()
    var proto = conn.alpn()
    if proto == "" { proto = "-" }
    return Ok(conn.group().name() + " " + conn.suite().name() + " " + proto + " retried=" + str(conn.tls.retried)
        + " certs=" + str(len(conn.peer_certificates())) + " echo=" + str(got == sent))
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


def cert(subject, key, issuer, issuer_key, ca, sans=(), not_after=None, algorithm=None):
    b = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, subject)]))
        .issuer_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, issuer)]))
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(NOW - DAY)
        .not_valid_after(not_after or NOW + 30 * DAY)
        .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
    )
    if not ca:
        b = b.add_extension(x509.SubjectAlternativeName([x509.DNSName(s) for s in sans]), critical=False)
        b = b.add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
    if isinstance(issuer_key, ed25519.Ed25519PrivateKey):
        algorithm = None
    elif algorithm is None:
        algorithm = hashes.SHA256()
    return b.sign(issuer_key, algorithm)


def pem(c):
    return c.public_bytes(serialization.Encoding.PEM)


def key_pem(k):
    return k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("tls")
    peer = str(d / "peer")
    subprocess.run([GO, "build", "-o", peer, "."], cwd=PEER, check=True, env={**os.environ, "GOFLAGS": "-mod=mod"})
    root_key = ec.generate_private_key(ec.SECP384R1())
    root = cert("Test Root", root_key, "Test Root", root_key, True, algorithm=hashes.SHA384())
    other_key = ec.generate_private_key(ec.SECP256R1())
    other = cert("Other Root", other_key, "Other Root", other_key, True)
    (d / "roots.pem").write_bytes(pem(root))
    (d / "other.pem").write_bytes(pem(other))
    keys = {
        "p256": ec.generate_private_key(ec.SECP256R1()),
        "p384": ec.generate_private_key(ec.SECP384R1()),
        "ed25519": ed25519.Ed25519PrivateKey.generate(),
        "rsa2048": rsa.generate_private_key(65537, 2048),
        "rsa3072": rsa.generate_private_key(65537, 3072),
    }
    for name, k in keys.items():
        leaf = cert("localhost", k, "Test Root", root_key, False, sans=["localhost", "*.example.test"])
        (d / f"{name}.pem").write_bytes(pem(leaf))
        (d / f"{name}.key").write_bytes(key_pem(k))
    expired = cert("localhost", keys["p256"], "Test Root", root_key, False, sans=["localhost"], not_after=NOW - DAY)
    (d / "expired.pem").write_bytes(pem(expired))
    (d / "expired.key").write_bytes(key_pem(keys["p256"]))
    exe = build(CLIENT)
    return d, peer, exe


def session(
    setup,
    key="p256",
    curves="",
    groups="X25519MLKEM768,x25519",
    shares="X25519MLKEM768,x25519",
    suites="default",
    alpn="-",
    server_alpn="",
    host="localhost",
    roots="roots.pem",
    n=0,
    extra=(),
):
    d, peer, exe = setup
    args = [peer, "-cert", str(d / f"{key}.pem"), "-key", str(d / f"{key}.key"), "-echo", str(n), *extra]
    if curves:
        args += ["-curves", curves]
    if server_alpn:
        args += ["-alpn", server_alpn]
    srv = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        port = srv.stdout.readline().strip()
        assert port.isdigit(), srv.stderr.read()
        r = subprocess.run(
            [exe, "127.0.0.1", port, host, str(d / roots), groups, shares, suites, alpn, str(n)],
            capture_output=True,
            text=True,
            env=ENV,
            timeout=60,
        )
        assert r.returncode == 0, r.stderr
        server = srv.stdout.readline().strip()
    finally:
        srv.kill()
        srv.wait()
    return r.stdout.strip(), server


def test_hybrid_is_used_by_default(setup):
    """The server accepts only X25519MLKEM768: the handshake finishing proves the hybrid was used."""
    client, server = session(setup, curves="X25519MLKEM768", n=100)
    assert client.startswith("OK X25519MLKEM768 "), client
    assert "retried=false" in client and "echo=true" in client and "certs=1" in client
    assert server.startswith("OK TLS_")


def test_classic_server_without_retry(setup):
    """A server without the hybrid uses the x25519 share that was sent alongside it, with no extra round trip."""
    client, server = session(setup, curves="x25519")
    assert client.startswith("OK x25519 ") and "retried=false" in client, client


def test_hello_retry_request(setup):
    """Only the hybrid share is sent; the server wants x25519 and asks again with a HelloRetryRequest."""
    client, server = session(setup, curves="x25519", shares="X25519MLKEM768", n=5000)
    assert client.startswith("OK x25519 ") and "retried=true" in client and "echo=true" in client, client


def test_retry_toward_the_hybrid(setup):
    """Only an x25519 share is sent; a server that insists on the hybrid asks for it."""
    client, server = session(setup, curves="X25519MLKEM768", shares="x25519")
    assert client.startswith("OK X25519MLKEM768 ") and "retried=true" in client, client


def test_retry_toward_secp256r1(setup):
    """A server that offers only P-256 (as PostgreSQL before 18 does) asks for it with a HelloRetryRequest."""
    client, server = session(setup, curves="P256", groups="X25519MLKEM768,x25519,secp256r1", n=3000)
    assert client.startswith("OK secp256r1 ") and "retried=true" in client and "echo=true" in client, client


def test_post_quantum_only_refuses_a_classic_server(setup):
    client, server = session(setup, curves="x25519", groups="X25519MLKEM768", shares="X25519MLKEM768")
    assert client.startswith("ERR tls: the server sent handshake_failure"), client
    assert server.startswith("ERR")


@pytest.mark.parametrize("suite", ["TLS_AES_128_GCM_SHA256", "TLS_AES_256_GCM_SHA384", "TLS_CHACHA20_POLY1305_SHA256"])
def test_each_cipher_suite_with_a_megabyte(setup, suite):
    """1 MiB each way, so records are split at 16 KiB and the sequence numbers run into the thousands."""
    client, server = session(setup, suites=suite, n=1 << 20)
    assert client == f"OK X25519MLKEM768 {suite} - retried=false certs=1 echo=true", client
    assert server.startswith(f"OK {suite}")


@pytest.mark.parametrize("key", ["p256", "p384", "ed25519", "rsa2048", "rsa3072"])
def test_each_certificate_key(setup, key):
    """CertificateVerify with ECDSA P-256 and P-384, Ed25519 and RSA-PSS, under an ECDSA P-384 root."""
    client, server = session(setup, key=key, n=10)
    assert client.startswith("OK X25519MLKEM768 ") and "echo=true" in client, client


def test_alpn(setup):
    client, server = session(setup, alpn="h2,http/1.1", server_alpn="http/1.1")
    assert " http/1.1 " in client, client
    assert server.split()[2] == "http/1.1"


def test_client_certificate_requested(setup):
    """The server asks for a client certificate; the client answers with an empty Certificate message."""
    client, server = session(setup, extra=["-request-client-cert"], n=10)
    assert client.startswith("OK ") and "echo=true" in client, client
    assert server.endswith(" 0"), server


def test_wildcard_name(setup):
    client, server = session(setup, host="a.example.test")
    assert client.startswith("OK "), client


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"host": "example.com"}, "ERR x509: the certificate is not for example.com"),
        ({"host": "a.b.example.test"}, "ERR x509: the certificate is not for a.b.example.test"),
        ({"roots": "other.pem"}, "ERR x509: the certificate for localhost is not signed by a trusted authority"),
        ({"key": "expired"}, "ERR x509: the certificate for localhost has expired"),
    ],
)
def test_bad_certificates_are_refused(setup, kwargs, message):
    """The client stops with an alert, and the server sees the handshake fail."""
    client, server = session(setup, **kwargs)
    assert client == message.replace("ERR ", "ERR tls: ", 1) or client == message, client
    assert server.startswith("ERR"), server


KEY_UPDATE_CLIENT = """
import std.fs
import std.os
import std.tls
import std.x509

fn session(a: [str]) -> Result<str, str> {
    var cfg = tls.config_with_roots("localhost", x509.parse_pem(fs.read(a[3])?)?)
    var conn = tls.connect_with("127.0.0.1", int(a[1]), cfg)?
    # a Conn is a value, so it is read here rather than in a helper that would get a copy
    var buf = b""
    for word in [b"go", b"bye"] {
        while buf.find(word).is_none() {
            let d = conn.read()?
            if len(d) == 0 { return Err("closed before " + word.to_str().unwrap()) }
            buf.extend(d)
        }
        if word == b"go" { let _ = conn.write(b"pong\\n")? }
    }
    let updates = conn.tls.key_updates
    conn.close()
    return Ok(conn.group().name() + " " + conn.suite().name() + " updates=" + str(updates))
}

fn main() {
    match session(os.args()) {
        Ok(s) => print("OK " + s)
        Err(e) => print("ERR " + e)
    }
}
"""


@pytest.mark.skipif(shutil.which("openssl") is None, reason="needs the openssl command")
def test_openssl_server_key_update(setup):
    """OpenSSL's s_server, a second implementation. OpenSSL 3.0 has no ML-KEM, so x25519 is used. The server sends
    two KeyUpdates, the second asking the client to update too; the server can read the client's next message only
    if the client did."""
    d, peer, exe = setup
    client_exe = build(KEY_UPDATE_CLIENT)
    srv = subprocess.Popen(
        [
            "openssl",
            "s_server",
            "-tls1_3",
            "-accept",
            "0",
            "-naccept",
            "1",
            "-cert",
            str(d / "p256.pem"),
            "-key",
            str(d / "p256.key"),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    try:
        port = ""
        while not port:
            line = srv.stdout.readline()
            assert line, "s_server ended"
            m = re.match(r"ACCEPT .*:(\d+)", line)
            if m:
                port = m.group(1)
        client = subprocess.Popen(
            [client_exe, port, "localhost", str(d / "roots.pem")], stdout=subprocess.PIPE, text=True, env=ENV
        )
        seen = []
        for line in srv.stdout:
            seen.append(line)
            if line.startswith("CIPHER is"):
                break
        # s_server reads one stdin chunk per loop and only looks at its first character, so each command needs its
        # own write with a pause after it.
        for cmd in ("k\n", "K\n", "go\n"):
            srv.stdin.write(cmd)
            srv.stdin.flush()
            time.sleep(0.3)
        for line in srv.stdout:
            seen.append(line)
            if "pong" in line:
                break
        srv.stdin.write("bye\n")
        srv.stdin.flush()
        out, _ = client.communicate(timeout=30)
    finally:
        srv.kill()
        srv.wait()
    assert out.startswith("OK x25519 ") and out.strip().endswith(" updates=2"), out
    assert any("pong" in s for s in seen), seen
