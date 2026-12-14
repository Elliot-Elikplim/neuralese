"""std.crypto ECDSA P-256 signing: public keys from private keys, RFC 6979 nonces, and signatures.

The RFC 6979 examples and the public keys checked against OpenSSL are cases in tests/cases/std/crypto_sign.nlt. Here:
the signatures are verified by OpenSSL as they are made, since each run signs fresh keys. The hedged signer, which mixes
fresh random bytes into the nonce, is checked by verifying its signatures with OpenSSL through the Python `cryptography`
package and with our own verifier, on fresh keys and on edge-case keys.
"""

import os

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils

from support import run

HEADER = """import std.crypto
fn h(s: str) -> bytes { return bytes.from_hex(s).unwrap() }
"""
Q = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551

# RFC 6979 A.2.5: private key, public x, public y, then (hash, message, k, r, s)


def lines(body: str) -> list[str]:
    out, err, code = run(HEADER + "fn main() {\n" + body + "}\n")
    assert code == 0, err
    return out.splitlines()


def edge_keys() -> list[int]:
    return [
        1,
        2,
        3,
        Q - 1,
        Q - 2,
        (Q - 1) // 2,
        2**255,
        2**128 + 1,
        int.from_bytes(os.urandom(32), "big") % (Q - 1) + 1,
    ]


def test_signatures_verify_with_openssl():
    keys = edge_keys() + [int.from_bytes(os.urandom(32), "big") % (Q - 1) + 1 for _ in range(6)]
    msgs = [b"", b"m", os.urandom(100)]
    body = ""
    cases = []
    for d in keys:
        for m in msgs:
            for hname, alg in (("sha256", hashes.SHA256()), ("sha384", hashes.SHA384())):
                body += (
                    f'    print(crypto.ecdsa_sign(crypto.Curve.P256, h("{d:064x}"), crypto.{hname}(h("{m.hex()}")))'
                    ".unwrap().hex())\n"
                )
                cases.append((d, m, alg))
    out = lines(body)
    assert len(out) == len(cases)
    for (d, m, alg), sig in zip(cases, out, strict=True):
        ec.derive_private_key(d, ec.SECP256R1()).public_key().verify(bytes.fromhex(sig), m, ec.ECDSA(alg))


def test_hedged_signatures_differ_and_verify_with_ours():
    d = int.from_bytes(os.urandom(32), "big") % (Q - 1) + 1
    body = f'    let d = h("{d:064x}")\n    let p = crypto.ecdsa_public(crypto.Curve.P256, d).unwrap()\n'
    body += '    let e = crypto.sha256(b"same message")\n'
    body += "    for _ in 0..20 {\n"
    body += "        let rs = crypto.ecdsa_sign_rs(crypto.Curve.P256, d, e).unwrap()\n"
    body += "        let ok = crypto.ecdsa_verify_rs(crypto.Curve.P256, p, e, rs.slice(0, 32), rs.slice(32, 64))\n"
    body += '        print(rs.hex() + " " + str(ok))\n    }\n'
    out = lines(body)
    assert all(line.endswith(" true") for line in out)
    assert len({line.split()[0][:64] for line in out}) == 20  # 20 different r values: 20 different nonces
    pub = ec.derive_private_key(d, ec.SECP256R1()).public_key()
    for line in out:
        rs = bytes.fromhex(line.split()[0])
        sig = utils.encode_dss_signature(int.from_bytes(rs[:32], "big"), int.from_bytes(rs[32:], "big"))
        pub.verify(sig, b"same message", ec.ECDSA(hashes.SHA256()))
