"""std.tls: the key schedule and whole handshakes from the RFC 8448 traces, byte for byte."""

import json
import os

from support import ok

VECTORS = os.path.join(os.path.dirname(__file__), "..", "vectors", "rfc8448.json")
with open(VECTORS) as f:
    RFC = json.load(f)


def step(section, actor, prefix, n=0):
    """The fields of the n-th step of `actor` whose title starts with `prefix`."""
    found = [s["fields"] for s in RFC[section] if s["actor"] == actor and s["step"].startswith(prefix)]
    return found[n]


HEADER = """
import std.crypto
import std.tls

fn h(s: str) -> bytes { return bytes.from_hex(s).unwrap() }
"""


def test_key_schedule_simple():
    """Every secret of section 3 from the x25519 shared secret and the messages."""
    sec = "simple"
    ch = step(sec, "client", "construct a ClientHello")["ClientHello"]
    sh = step(sec, "server", "construct a ServerHello")["ServerHello"]
    ee = step(sec, "server", "construct an EncryptedExtensions")["EncryptedExtensions"]
    cert = step(sec, "server", "construct a Certificate ")["Certificate"]
    cv = step(sec, "server", "construct a CertificateVerify")["CertificateVerify"]
    sfin = step(sec, "server", "construct a Finished")["Finished"]
    shared = step(sec, "server", 'extract secret "handshake"')["IKM"]
    body = f"""
    let s = crypto.Hash.Sha256
    let hs = tls.handshake_secret(s, h("{shared}"))
    print(hs.hex())
    var t = h("{ch}")
    t.extend(h("{sh}"))
    let chs = tls.derive_secret(s, hs, "c hs traffic", t)
    let shs = tls.derive_secret(s, hs, "s hs traffic", t)
    print(chs.hex())
    print(shs.hex())
    print(tls.expand_label(s, shs, "key", b"", 16).hex(), tls.expand_label(s, shs, "iv", b"", 12).hex())
    t.extend(h("{ee}"))
    t.extend(h("{cert}"))
    t.extend(h("{cv}"))
    print(tls.finished(s, shs, t).hex())
    t.extend(h("{sfin}"))
    let m = tls.master_secret(s, hs)
    print(m.hex())
    print(tls.derive_secret(s, m, "c ap traffic", t).hex())
    print(tls.derive_secret(s, m, "s ap traffic", t).hex())
    print(tls.derive_secret(s, m, "exp master", t).hex())
    """
    want = [
        step(sec, "server", 'extract secret "handshake"')["secret"],
        step(sec, "server", 'derive secret "tls13 c hs traffic"')["expanded"],
        step(sec, "server", 'derive secret "tls13 s hs traffic"')["expanded"],
        step(sec, "server", "derive write traffic keys for handshake")["key expanded"]
        + " "
        + step(sec, "server", "derive write traffic keys for handshake")["iv expanded"],
        step(sec, "server", 'calculate finished "tls13 finished"')["finished"],
        step(sec, "server", 'extract secret "master"')["secret"],
        step(sec, "server", 'derive secret "tls13 c ap traffic"')["expanded"],
        step(sec, "server", 'derive secret "tls13 s ap traffic"')["expanded"],
        step(sec, "server", 'derive secret "tls13 exp master"')["expanded"],
    ]
    ok(HEADER + "fn main() {" + body + "}\n", "\n".join(want) + "\n")


def test_key_schedule_after_hello_retry():
    """Section 5: the transcript restarts with message_hash(ClientHello1) after the HelloRetryRequest. The P-256
    shared secret is taken from the trace, since std.crypto has no P-256 key agreement."""
    sec = "hrr"
    ch1 = step(sec, "client", "construct a ClientHello", 0)["ClientHello"]
    hrr = step(sec, "server", "construct a ServerHello", 0)["ServerHello"]
    ch2 = step(sec, "client", "construct a ClientHello", 1)["ClientHello"]
    sh = step(sec, "server", "construct a ServerHello", 1)["ServerHello"]
    shared = step(sec, "server", 'extract secret "handshake"')["IKM"]
    body = f"""
    let s = crypto.Hash.Sha256
    var t = tls.message_hash(s, h("{ch1}"))
    t.extend(h("{hrr}"))
    t.extend(h("{ch2}"))
    t.extend(h("{sh}"))
    let hs = tls.handshake_secret(s, h("{shared}"))
    print(tls.derive_secret(s, hs, "c hs traffic", t).hex())
    print(tls.derive_secret(s, hs, "s hs traffic", t).hex())
    """
    want = [
        step(sec, "server", 'derive secret "tls13 c hs traffic"')["expanded"],
        step(sec, "server", 'derive secret "tls13 s hs traffic"')["expanded"],
    ]
    ok(HEADER + "fn main() {" + body + "}\n", "\n".join(want) + "\n")


def handshake_program(sec, app_data):
    """The client side of a whole trace: the client starts from the ClientHello and key share in the trace, takes
    the server's records, and must send exactly the client's records."""
    priv = step(sec, "client", "create an ephemeral x25519")["private key"]
    ch = step(sec, "client", "construct a ClientHello")["ClientHello"]
    server_records = [
        s["fields"]["complete record"] for s in RFC[sec] if s["actor"] == "server" and "complete record" in s["fields"]
    ]
    sh_rec, rest = server_records[0], server_records[1:]
    alert = rest[-1]
    flight = rest[:-1]
    if app_data:
        flight, after = flight[:1], flight[1:]
    else:
        after = []
    feeds = "\n".join(f'    let _ = c.feed(h("{r}")).unwrap()' for r in flight)
    later = "\n".join(f'    let _ = c.feed(h("{r}")).unwrap()' for r in after)
    send = ""
    if app_data:
        payload = step(sec, "client", "send application_data record")["payload"]
        send = f"""
    let _ = c.send(h("{payload}")).unwrap()
    print(c.take_output().hex())"""
    return f"""{HEADER}
fn main() {{
    var cfg = tls.config_with_roots("server", [])
    cfg.verify = false
    cfg.min_rsa_bits = 1024
    cfg.suites = [tls.Suite.Aes128GcmSha256, tls.Suite.ChaCha20Poly1305Sha256, tls.Suite.Aes256GcmSha384]
    cfg.groups = [tls.Group.X25519]
    let share = tls.x25519_share(h("{priv}")).unwrap()
    var c = tls.client_from_hello(cfg, h("{ch}"), [share]).unwrap()
    let _ = c.feed(h("{sh_rec}")).unwrap()
    print(c.connected(), len(c.take_output()))
{feeds}
    print(c.connected(), c.suite.name(), c.group.name(), len(c.certs), c.certs[0].subject_cn)
    print(c.take_output().hex())
{later}
    print(c.take_data().hex()){send}
    c.close()
    print(c.take_output().hex())
    let _ = c.feed(h("{alert}")).unwrap()
    print(c.peer_closed)
}}
"""


def test_simple_handshake_trace():
    """Section 3: ServerHello, then the server's encrypted flight, then a NewSessionTicket and application data.
    The client's Finished, its application data and its close_notify must match the trace."""
    sec = "simple"
    client_records = [
        s["fields"]["complete record"] for s in RFC[sec] if s["actor"] == "client" and "complete record" in s["fields"]
    ]
    fin, app, alert = client_records[1], client_records[2], client_records[3]
    server_app = step(sec, "server", "send application_data record")["payload"]
    want = [
        "false 0",
        "true TLS_AES_128_GCM_SHA256 x25519 1 rsa",
        fin,
        server_app,
        app,
        alert,
        "true",
    ]
    ok(handshake_program(sec, True), "\n".join(want) + "\n")


def test_compatibility_mode_trace():
    """Section 7: a 32-byte session id, so the client sends change_cipher_spec before its Finished and ignores the
    server's."""
    sec = "compat"
    client_records = [
        s["fields"]["complete record"] for s in RFC[sec] if s["actor"] == "client" and "complete record" in s["fields"]
    ]
    ccs, fin, alert = client_records[1], client_records[2], client_records[3]
    want = [
        "false 0",
        "true TLS_AES_128_GCM_SHA256 x25519 1 rsa",
        ccs + fin,
        "",
        alert,
        "true",
    ]
    ok(handshake_program(sec, False), "\n".join(want) + "\n")
