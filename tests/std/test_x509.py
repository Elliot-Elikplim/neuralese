"""std.der, std.base64 and std.x509: certificates made with the Python `cryptography` package (OpenSSL), and the
system's root bundle compared field by field with what `cryptography` reads from it."""

import base64
import datetime
import ipaddress
import os
import random

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from support import ok, run

NOW = datetime.datetime(2026, 6, 1, tzinfo=datetime.timezone.utc)
DAY = datetime.timedelta(days=1)


def name(cn: str) -> x509.Name:
    return x509.Name(
        [x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Test"), x509.NameAttribute(NameOID.COMMON_NAME, cn)]
    )


def make(
    subject,
    key,
    issuer=None,
    issuer_key=None,
    ca=False,
    path_len=None,
    sans=None,
    ips=None,
    eku=None,
    days=(-30, 30),
    extra=None,
    hash_alg=None,
    pss=False,
    ku=True,
    bc=True,
):
    hash_alg = hash_alg or hashes.SHA256()
    hash_alg = hash_alg or hashes.SHA256()
    issuer = issuer or subject
    issuer_key = issuer_key or key
    b = (
        x509.CertificateBuilder()
        .subject_name(name(subject))
        .issuer_name(name(issuer))
        .public_key(key.public_key())
        .serial_number(random.getrandbits(64))
        .not_valid_before(NOW + days[0] * DAY)
        .not_valid_after(NOW + days[1] * DAY)
    )
    if bc:
        b = b.add_extension(x509.BasicConstraints(ca=ca, path_length=path_len if ca else None), critical=True)
    if ku:
        b = b.add_extension(
            x509.KeyUsage(
                digital_signature=not ca,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=ca,
                crl_sign=ca,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
    alt = [x509.DNSName(s) for s in sans or []] + [x509.IPAddress(ipaddress.ip_address(i)) for i in ips or []]
    if alt:
        b = b.add_extension(x509.SubjectAlternativeName(alt), critical=False)
    if eku:
        b = b.add_extension(x509.ExtendedKeyUsage(eku), critical=False)
    for ext, crit in extra or []:
        b = b.add_extension(ext, critical=crit)
    if isinstance(issuer_key, ed25519.Ed25519PrivateKey):
        return b.sign(issuer_key, None)
    if pss:
        return b.sign(
            issuer_key,
            hash_alg,
            rsa_padding=padding.PSS(mgf=padding.MGF1(hash_alg), salt_length=padding.PSS.DIGEST_LENGTH),
        )
    return b.sign(issuer_key, hash_alg)


# fmt: skip


def pem(*certs) -> str:
    return "".join(c.public_bytes(serialization.Encoding.PEM).decode() for c in certs)


def nls_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def check(chain: str, roots: str, host: str, at: datetime.datetime = NOW) -> str:
    return f"check({nls_str(chain)}, {nls_str(roots)}, {nls_str(host)}, {int(at.timestamp())})"


CHECK_FN = """import std.x509
fn check(chain: str, roots: str, host: str, at: int) {
    match x509.verify(x509.parse_pem(chain).unwrap(), x509.parse_pem(roots).unwrap(), host, at) {
        Ok(n) => print("ok", n)
        Err(e) => print(e)
    }
}
"""


def run_checks(calls: list[str]) -> list[str]:
    src = CHECK_FN + "fn main() {\n" + "\n".join("    " + c for c in calls) + "\n}\n"
    out, err, code = run(src)
    assert code == 0, err
    return out.splitlines()


@pytest.fixture(scope="module")
def pki():
    root_key = ec.generate_private_key(ec.SECP384R1())
    root = make("Root", root_key, ca=True, days=(-300, 3000), hash_alg=hashes.SHA384())
    int_key = rsa.generate_private_key(65537, 2048)
    inter = make(
        "Intermediate", int_key, "Root", root_key, ca=True, path_len=0, days=(-100, 1000), hash_alg=hashes.SHA384()
    )
    leaf_key = ec.generate_private_key(ec.SECP256R1())
    leaf = make(
        "example.test",
        leaf_key,
        "Intermediate",
        int_key,
        sans=["example.test", "*.wild.test"],
        ips=["127.0.0.1", "::1"],
        eku=[ExtendedKeyUsageOID.SERVER_AUTH],
    )
    return dict(root_key=root_key, root=root, int_key=int_key, inter=inter, leaf_key=leaf_key, leaf=leaf)


def test_chains(pki):
    root, inter, leaf = pki["root"], pki["inter"], pki["leaf"]
    root_key, int_key, leaf_key = pki["root_key"], pki["int_key"], pki["leaf_key"]
    other_root_key = ec.generate_private_key(ec.SECP256R1())
    other_root = make("Root", other_root_key, ca=True)  # same name, different key
    not_ca = make("Intermediate", int_key, "Root", root_key, ca=False, ku=False)
    client_only = make(
        "example.test", leaf_key, "Intermediate", int_key, sans=["example.test"], eku=[ExtendedKeyUsageOID.CLIENT_AUTH]
    )
    odd = make(
        "example.test",
        leaf_key,
        "Intermediate",
        int_key,
        sans=["example.test"],
        extra=[(x509.UnrecognizedExtension(x509.ObjectIdentifier("1.3.6.1.4.1.99999.1"), b"\x05\x00"), True)],
    )
    second_int_key = ec.generate_private_key(ec.SECP256R1())
    second_int = make("Second", second_int_key, "Intermediate", int_key, ca=True)
    deep_leaf = make("deep.test", leaf_key, "Second", second_int_key, sans=["deep.test"])
    pss_leaf = make("pss.test", leaf_key, "Intermediate", int_key, sans=["pss.test"], pss=True)
    ed_root_key = ed25519.Ed25519PrivateKey.generate()
    ed_root = make("Ed Root", ed_root_key, ca=True)
    ed_leaf_key = ed25519.Ed25519PrivateKey.generate()
    ed_leaf = make("ed.test", ed_leaf_key, "Ed Root", ed_root_key, sans=["ed.test"])
    unrelated = make("Unrelated", ec.generate_private_key(ec.SECP256R1()), ca=True)
    sha512 = make("sha512.test", leaf_key, "Intermediate", int_key, sans=["sha512.test"], hash_alg=hashes.SHA512())

    cases = [
        (check(pem(leaf, inter), pem(root), "example.test"), "ok 3"),
        (check(pem(leaf, inter), pem(root), "EXAMPLE.test."), "ok 3"),
        (check(pem(leaf, inter), pem(root), "a.wild.test"), "ok 3"),
        (check(pem(leaf, inter), pem(root), "b.a.wild.test"), "x509: the certificate is not for b.a.wild.test"),
        (check(pem(leaf, inter), pem(root), "wild.test"), "x509: the certificate is not for wild.test"),
        (check(pem(leaf, inter), pem(root), "127.0.0.1"), "ok 3"),
        (check(pem(leaf, inter), pem(root), "::1"), "ok 3"),
        (check(pem(leaf, inter), pem(root), "0:0:0:0:0:0:0:1"), "ok 3"),
        (check(pem(leaf, inter), pem(root), "127.0.0.2"), "x509: the certificate is not for 127.0.0.2"),
        (check(pem(leaf, inter), pem(root), "other.test"), "x509: the certificate is not for other.test"),
        (check(pem(leaf, inter), pem(root), "example.test", NOW + 40 * DAY), "x509: the certificate for example.test has expired"),
        (check(pem(leaf, inter), pem(root), "example.test", NOW - 40 * DAY), "x509: the certificate for example.test is not valid yet"),
        (check(pem(leaf), pem(root), "example.test"), "x509: the certificate for example.test is not signed by a trusted authority"),
        (check(pem(leaf, inter), pem(other_root), "example.test"), "x509: the chain for example.test does not lead to a trusted root"),
        (check(pem(leaf, not_ca), pem(root), "example.test"), "x509: the certificate for example.test is not signed by a trusted authority"),
        (check(pem(client_only, inter), pem(root), "example.test"), "x509: the certificate is not for TLS servers (extended key usage)"),
        (check(pem(odd, inter), pem(root), "example.test"), "x509: the certificate has an unsupported critical extension 1.3.6.1.4.1.99999.1"),
        (check(pem(leaf, unrelated, inter, root), pem(other_root, root), "example.test"), "ok 3"),
        (check(pem(leaf, inter), pem(inter), "example.test"), "ok 2"),
        (check(pem(leaf), pem(leaf), "example.test"), "ok 1"),
        (check(pem(deep_leaf, second_int, inter), pem(root), "deep.test"), "x509: the chain for deep.test does not lead to a trusted root"),
        (check(pem(deep_leaf, second_int), pem(inter), "deep.test"), "x509: the chain for deep.test does not lead to a trusted root"),
        (check(pem(deep_leaf, second_int), pem(second_int), "deep.test"), "ok 2"),
        (check(pem(pss_leaf, inter), pem(root), "pss.test"), "ok 3"),
        (check(pem(ed_leaf), pem(ed_root), "ed.test"), "ok 2"),
        (check(pem(sha512, inter), pem(root), "sha512.test"), "ok 3"),
        (check(pem(leaf, inter), pem(root), ""), "x509: the certificate is not for "),
    ]  # fmt: skip
    got = run_checks([c for c, _ in cases])
    assert got == [w for _, w in cases]


def test_fields(pki):
    leaf = pki["leaf"]
    src = f"""import std.x509
fn main() {{
    let c = x509.parse_pem({nls_str(pem(leaf))}).unwrap()[0]
    print(c.version, c.serial.hex(), c.subject_cn, c.not_before, c.not_after, c.signature_algorithm)
    print(c.dns_names, c.ip_addresses, c.is_ca, c.max_path_len, c.key_usage, c.ext_key_usage)
    match c.key {{
        Ec(curve, point) => print(curve.size(), point.hex())
        _ => print("wrong key")
    }}
    print(c.issuer.hex(), c.subject.hex())
}}
"""
    serial = leaf.serial_number.to_bytes((leaf.serial_number.bit_length() + 8) // 8, "big").hex()
    point = (
        leaf.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint).hex()
    )
    expected = (
        f"3 {serial} example.test {int(leaf.not_valid_before_utc.timestamp())} {int(leaf.not_valid_after_utc.timestamp())} "
        "1.2.840.113549.1.1.11\n"
        '["example.test", "*.wild.test"] [b"\\x7f\\x00\\x00\\x01", b"\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x01"] '
        'false -1 1 ["1.3.6.1.5.5.7.3.1"]\n'
        f"32 {point}\n{leaf.issuer.public_bytes().hex()} {leaf.subject.public_bytes().hex()}\n"
    )
    ok(src, expected)


BUNDLE = "/etc/ssl/certs/ca-certificates.crt"


@pytest.mark.filterwarnings("ignore:Parsed a serial number")
@pytest.mark.skipif(not os.path.exists(BUNDLE), reason="no system root bundle")
def test_system_roots_match_openssl():
    text = open(BUNDLE).read()
    certs = x509.load_pem_x509_certificates(text.encode())
    src = """import std.x509
fn main() {
    let roots = x509.system_roots().unwrap()
    for c in roots {
        var kind = "other"
        match c.key {
            Rsa(n, e) => kind = "rsa" + str(len(n) * 8)
            Ec(curve, p) => kind = "ec" + str(curve.size() * 8)
            Ed25519(k) => kind = "ed25519"
            Other(o) => kind = "other"
        }
        print(c.serial.hex(), c.not_before, c.not_after, c.is_ca, kind, c.subject.hex())
    }
}
"""
    expected = []
    for c in certs:
        k = c.public_key()
        if isinstance(k, rsa.RSAPublicKey):
            kind = f"rsa{(k.key_size + 7) // 8 * 8}"
        elif isinstance(k, ec.EllipticCurvePublicKey) and k.curve.name in ("secp256r1", "secp384r1"):
            kind = f"ec{k.curve.key_size}"
        else:
            kind = "other"
        n = c.serial_number
        serial = n.to_bytes((n.bit_length() + 8) // 8, "big").hex()
        try:
            is_ca = str(c.extensions.get_extension_for_class(x509.BasicConstraints).value.ca).lower()
        except x509.ExtensionNotFound:
            is_ca = "false"
        expected.append(
            f"{serial} {int(c.not_valid_before_utc.timestamp())} {int(c.not_valid_after_utc.timestamp())} {is_ca} {kind} "
            f"{c.subject.public_bytes().hex()}"
        )
    out, err, code = run(src, env={"SSL_CERT_FILE": BUNDLE})
    assert code == 0, err
    assert out.splitlines() == expected


def test_der_and_base64_errors():
    data = os.urandom(200)
    src = f"""import std.base64
import std.der
fn h(s: str) -> bytes {{ return bytes.from_hex(s).unwrap() }}
fn main() {{
    print(base64.encode(h("{data.hex()}")) == "{base64.b64encode(data).decode()}")
    print(base64.encode_url(h("{data.hex()}")) == "{base64.urlsafe_b64encode(data).decode().rstrip("=")}")
    print(base64.decode("Zm9v\\nYmE="), base64.decode("Zh=="), base64.decode("Z==="), base64.decode("Zm9v!"))
    print(der.read(h("0281")), der.read(h("02020001")).unwrap().small_int(), der.read(h("3081050000")), der.read(h("0500ff")), der.read(h("1f0100")))
    print(der.read(h("0101ff")).unwrap().boolean(), der.read(h("010101")).unwrap().boolean(), der.read(h("0201ff")).unwrap().small_int())
    print(der.read(h("06092a864886f70d01010b")).unwrap().oid(), der.read(h("0603808101")).unwrap().oid())
    print(der.read(h("170d3236303630313030303030305a")).unwrap().time(), der.read(h("170d3236303233303030303030305a")).unwrap().time())
    print(der.read(h("180f32303530303130313030303030305a")).unwrap().time(), der.read(h("03020780")).unwrap().bit_flags())
}}
"""
    ok(
        src,
        "true\ntrue\n"
        'Ok(b"fooba") Err("base64: leftover bits are not zero") Err("base64: the input ends in the middle of a byte") '
        'Err("base64: unexpected character at byte 4")\n'
        'Err("DER: truncated length at byte 0") Err("DER: INTEGER not in its shortest form at byte 0") '
        'Err("DER: length not in its shortest form at byte 0") Err("DER: unexpected data at byte 2") '
        'Err("DER: multi-byte tags are not supported (byte 0)")\n'
        'Ok(true) Err("DER: BOOLEAN must be 00 or ff at byte 0") Ok(-1)\n'
        'Ok("1.2.840.113549.1.1.11") Err("DER: OBJECT IDENTIFIER not in its shortest form at byte 0")\n'
        f'Ok({int(NOW.timestamp())}) Err("DER: time out of range at byte 0")\n'
        "Ok(2524608000) Ok(1)\n",
    )
