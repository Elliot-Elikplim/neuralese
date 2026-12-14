"""std.crypto: AES-128-GCM, AES-256-GCM and ChaCha20-Poly1305.

Checked against published vectors (RFC 8439 section 2.8.2; GCM test cases 1, 2, 3, 4, 13, 14, 15, 16 from McGrew
and Viega's GCM specification, also in NIST's CAVP set) and against the Python `cryptography` package (OpenSSL) on
random keys and nonces for every plaintext length 0 to 130 and several associated-data lengths, in both directions.
AES runs twice: on the AES-NI instructions when the processor has them, and on the portable code
(NEURALESE_CRYPTO_PORTABLE=1).
"""

import os
import random

import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305

from support import ok, run

MODES = [{}, {"NEURALESE_CRYPTO_PORTABLE": "1"}]

VECTORS = """import std.crypto
fn h(s: str) -> bytes { return bytes.from_hex(s).unwrap() }
fn gcm(alg: crypto.Aead, k: str, iv: str, p: str, a: str) { print(alg.seal(h(k), h(iv), h(a), h(p)).unwrap().hex()) }
fn main() {
    let key = h("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f")
    let pt = bytes("Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.")
    print(crypto.Aead.ChaCha20Poly1305.seal(key, h("070000004041424344454647"), h("50515253c0c1c2c3c4c5c6c7"), pt).unwrap().hex())
    let p = "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b391aafd255"
    let p60 = p.slice(0, 120)
    let iv = "cafebabefacedbaddecaf888"
    let a = "feedfacedeadbeeffeedfacedeadbeefabaddad2"
    let k = "feffe9928665731c6d6a8f9467308308"
    gcm(crypto.Aead.Aes128Gcm, "00000000000000000000000000000000", "000000000000000000000000", "", "")
    gcm(crypto.Aead.Aes128Gcm, "00000000000000000000000000000000", "000000000000000000000000", "00000000000000000000000000000000", "")
    gcm(crypto.Aead.Aes128Gcm, k, iv, p, "")
    gcm(crypto.Aead.Aes128Gcm, k, iv, p60, a)
    let z = "0000000000000000000000000000000000000000000000000000000000000000"
    gcm(crypto.Aead.Aes256Gcm, z, "000000000000000000000000", "", "")
    gcm(crypto.Aead.Aes256Gcm, z, "000000000000000000000000", "00000000000000000000000000000000", "")
    gcm(crypto.Aead.Aes256Gcm, k + k, iv, p, "")
    gcm(crypto.Aead.Aes256Gcm, k + k, iv, p60, a)
}
"""
EXPECTED = [
    "d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d63dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b6"
    "7ecd3b3692ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc3ff4def08e4b7a9de576d26586cec64b6116"
    "1ae10b594f09e26a7e902ecbd0600691",
    "58e2fccefa7e3061367f1d57a4e7455a",
    "0388dace60b6a392f328c2b971b2fe78ab6e47d42cec13bdf53a67b21257bddf",
    "42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e091"
    "473f59854d5c2af327cd64a62cf35abd2ba6fab4",
    "42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e091"
    "5bc94fbc3221a5db94fae95ae7121a47",
    "530f8afbc74536b9a963b4f1c4cb738b",
    "cea7403d4d606b6e074ec5d3baf39d18d0d1c8a799996bf0265b98b5d48ab919",
    "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662"
    "898015adb094dac5d93471bdec1a502270e3cc6c",
    "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662"
    "76fc6ece0f4e1768cddf8853bb2d551b",
]


@pytest.mark.parametrize("env", MODES, ids=["native", "portable"])
def test_published_vectors(env):
    out, err, code = run(VECTORS, env=env)
    assert code == 0, err
    assert out.splitlines() == EXPECTED


def cases():
    rng = random.Random(8439)
    for n in list(range(131)) + [255, 256, 1000, 4096 + 7]:
        alen = rng.choice([0, 1, 13, 16, 17, 64])
        yield rng.randbytes(32), rng.randbytes(12), rng.randbytes(alen), rng.randbytes(n)


@pytest.mark.parametrize("env", MODES, ids=["native", "portable"])
def test_matches_openssl(env):
    lines, expected = [], []
    for key, nonce, aad, pt in cases():
        lines.append(f'    one("{key.hex()}", "{nonce.hex()}", "{aad.hex()}", "{pt.hex()}")')
        for name, k in (("AESGCM", key[:16]), ("AESGCM", key), ("CHACHA", key)):
            c = (AESGCM(k) if name == "AESGCM" else ChaCha20Poly1305(k)).encrypt(nonce, pt, aad)
            expected.append(c.hex())
        expected.append("true true true")
    src = (
        """import std.crypto
fn h(s: str) -> bytes { return bytes.from_hex(s).unwrap() }
fn one(k: str, n: str, a: str, p: str) {
    let key = h(k)
    let algs = [crypto.Aead.Aes128Gcm, crypto.Aead.Aes256Gcm, crypto.Aead.ChaCha20Poly1305]
    var back: [bool] = []
    for alg in algs {
        let kk = key.slice(0, alg.key_size())
        let c = alg.seal(kk, h(n), h(a), h(p)).unwrap()
        print(c.hex())
        back.push(alg.open(kk, h(n), h(a), c).unwrap() == h(p))
    }
    print(back[0], back[1], back[2])
}
fn main() {
"""
        + "\n".join(lines)
        + "\n}\n"
    )
    out, err, code = run(src, env=env)
    assert code == 0, err
    assert out.splitlines() == expected


@pytest.mark.parametrize("env", MODES, ids=["native", "portable"])
def test_opens_openssl_output_and_refuses_changes(env):
    key, nonce, aad, pt = os.urandom(32), os.urandom(12), b"header", b"attack at dawn" * 5
    sealed = {
        "Aes128Gcm": AESGCM(key[:16]).encrypt(nonce, pt, aad),
        "Aes256Gcm": AESGCM(key).encrypt(nonce, pt, aad),
        "ChaCha20Poly1305": ChaCha20Poly1305(key).encrypt(nonce, pt, aad),
    }
    body = ""
    for name, c in sealed.items():
        body += f"""
    check(crypto.Aead.{name}, h("{key.hex()}"), h("{nonce.hex()}"), h("{c.hex()}"))"""
    src = f"""import std.crypto
fn h(s: str) -> bytes {{ return bytes.from_hex(s).unwrap() }}
fn check(alg: crypto.Aead, key: bytes, nonce: bytes, c: bytes) {{
    let k = key.slice(0, alg.key_size())
    print(alg.open(k, nonce, b"header", c).unwrap().to_str().unwrap())
    let t = c.copy()
    t[len(t) - 1] ^= 0x80
    let ct = c.copy()
    ct[3] ^= 1
    let n2 = nonce.copy()
    n2[11] ^= 1
    print(alg.open(k, nonce, b"header", t).is_ok(), alg.open(k, nonce, b"Header", c).is_ok(), alg.open(k, nonce, b"header", ct).is_ok(), alg.open(k, n2, b"header", c).is_ok())
    print(alg.open(k, nonce, b"header", c.slice(0, 15)), alg.seal(k.slice(0, 5), nonce, b"", b""), alg.seal(k, nonce.slice(0, 8), b"", b""))
}}
fn main() {{{body}
}}
"""
    expected = ""
    for name in sealed:
        size = 16 if name == "Aes128Gcm" else 32
        expected += "attack at dawn" * 5 + "\nfalse false false false\n"
        expected += (
            'Err("cannot open: the input is shorter than the 16-byte tag") '
            f'Err("the key is {size} bytes, not 5") Err("the nonce is 12 bytes, not 8")\n'
        )
    for e in MODES:
        out, err, code = run(src, env={**env, **e})
        assert code == 0, err
        assert out == expected
    ok(src, expected)
