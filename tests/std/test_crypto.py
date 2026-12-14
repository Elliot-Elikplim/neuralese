"""std.crypto: ML-KEM-768 against the NIST ACVP vectors. The SHA-3, SHAKE and X25519 tests are cases in
tests/cases/std/crypto.nlt, holding the results of hashlib and OpenSSL (decision 0026)."""

import json
import os

from support import run

MLKEM_VECTORS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vectors", "mlkem768_acvp.json")

MLKEM_SRC = """import std.crypto
import std.fs
import std.os

fn h(s: str) -> bytes { return bytes.from_hex(s).unwrap() }

fn main() {
    var n = 0
    for line in fs.read_lines(os.args()[1]).unwrap() {
        let f = line.split(" ")
        if f[0] == "keygen" {
            let k = crypto.mlkem768_keygen_from(h(f[1]), h(f[2])).unwrap()
            print(f[0], k.encaps.hex() == f[3], k.decaps.hex() == f[4])
        } else if f[0] == "encaps" {
            let s = crypto.mlkem768_encaps_from(h(f[1]), h(f[2])).unwrap()
            print(f[0], s.ciphertext.hex() == f[3], s.shared.hex() == f[4])
        } else if f[0] == "decaps" {
            print(f[0], crypto.mlkem768_decaps(h(f[1]), h(f[2])).unwrap().hex() == f[3])
        } else if f[0] == "ekcheck" {
            print(f[0], crypto.mlkem768_encaps_key_ok(h(f[1])) == (f[2] == "true"), crypto.mlkem768_encaps(h(f[1])).is_ok() == (f[2] == "true"))
        } else {
            print(f[0], crypto.mlkem768_decaps_key_ok(h(f[1])) == (f[2] == "true"))
        }
        n += 1
    }
    print(n)
}
"""


def test_mlkem768_nist_acvp_vectors(tmp_path):
    groups = json.load(open(MLKEM_VECTORS))["testGroups"]
    lines, expected = [], []
    for g in groups:
        fn = g.get("function", "keyGen")
        for t in g["tests"]:
            t = {k: v.lower() if isinstance(v, str) else v for k, v in t.items()}
            if fn == "keyGen":
                lines.append(f"keygen {t['d']} {t['z']} {t['ek']} {t['dk']}")
                expected.append("keygen true true")
            elif fn == "encapsulation":
                lines.append(f"encaps {t['ek']} {t['m']} {t['c']} {t['k']}")
                expected.append("encaps true true")
            elif fn == "decapsulation":  # includes modified ciphertexts: implicit rejection gives the listed k
                lines.append(f"decaps {t['dk']} {t['c']} {t['k']}")
                expected.append("decaps true")
            elif fn == "encapsulationKeyCheck":
                lines.append(f"ekcheck {t['ek']} {str(t['testPassed']).lower()}")
                expected.append("ekcheck true true")
            else:
                lines.append(f"dkcheck {t['dk']} {str(t['testPassed']).lower()}")
                expected.append("dkcheck true")
    assert len(lines) == 80
    path = tmp_path / "vectors.txt"
    path.write_text("\n".join(lines) + "\n")
    for san in (False, True):
        out, err, code = run(MLKEM_SRC, sanitize=san, args=[str(path)])
        assert code == 0, err
        assert out == "\n".join(expected) + "\n80\n", out
        assert "ERROR" not in err and "runtime error" not in err, err
