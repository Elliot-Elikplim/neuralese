"""std.npy: NumPy's .npy files read and written as tensors, checked against NumPy itself."""

import os

import pytest

from support import main, ok, run

np = pytest.importorskip("numpy")

PRINT = """
fn show(t: Tensor<f32>) -> str {
    var parts: [str] = []
    for x in t.to_list() { parts.push(str(x)) }
    var dims: [str] = []
    for d in t.shape() { dims.push(str(d)) }
    return "[" + strings.join(dims, ",") + "] " + strings.join(parts, " ")
}
"""


def expected(a):
    f = np.asarray(a, dtype=np.float32)
    return f"[{','.join(str(d) for d in f.shape)}] " + " ".join(repr(float(x)) for x in f.reshape(-1))


ARRAYS = {
    "f4": np.arange(6, dtype=np.float32).reshape(2, 3) / 4 - 0.5,
    "f8": np.array([[1.5, -2.25], [1e-3, 3.0]], dtype=np.float64),
    "f2": np.array([0.5, -1.0, 65504.0], dtype=np.float16),
    "i8": np.array([[1, -7, 300]], dtype=np.int64),
    "i4": np.array([5, -6], dtype=np.int32),
    "i1": np.array([-128, 127], dtype=np.int8),
    "u1": np.array([0, 255], dtype=np.uint8),
    "b1": np.array([True, False, True]),
    "fortran": np.asfortranarray(np.arange(12, dtype=np.float64).reshape(3, 4)),
    "scalar": np.array(7, dtype=np.int64),
    "empty": np.zeros((0, 3), dtype=np.float32),
    "big": np.arange(4000, dtype=np.float32).reshape(10, 20, 20),
}


def test_reads_what_numpy_writes(tmp_path):
    names = sorted(ARRAYS)
    for n in names:
        np.save(tmp_path / f"{n}.npy", ARRAYS[n])
    lines = "\n".join(f'    print(show(npy.read_f32("{tmp_path / n}.npy").unwrap()))' for n in names)
    want = "".join(expected(ARRAYS[n]) + "\n" for n in names)
    ok(main(lines, "import std.npy\nimport std.strings\n" + PRINT), want)


def test_writes_what_numpy_writes(tmp_path):
    cases = {
        "a": ("Tensor.from([[1.0, 2.5, -3.0], [4.0, 5.0, 6.0]])", np.array([[1, 2.5, -3], [4, 5, 6]], np.float32)),
        "b": ("Tensor.from([1.0, 2.0])", np.array([1, 2], np.float32)),
        "c": ("Tensor.from([[3.0]]).reshape([])", np.array(3, np.float32)),
        "d": (
            "Tensor.arange(24).f32().reshape([2, 3, 4]).permute([2, 0, 1])",
            np.arange(24, dtype=np.float32).reshape(2, 3, 4).transpose(2, 0, 1),
        ),
        "e": ("Tensor.zeros([0, 5])", np.zeros((0, 5), np.float32)),
    }
    body = "\n".join(
        f'    let _ = npy.write_f32("{tmp_path / k}.npy", {src}).unwrap()' for k, (src, _) in cases.items()
    )
    out, err, code = run(main(body, "import std.npy\n"))
    assert code == 0, err
    for k, (_, a) in cases.items():
        np.save(tmp_path / f"{k}_np.npy", a)
        assert (tmp_path / f"{k}.npy").read_bytes() == (tmp_path / f"{k}_np.npy").read_bytes(), k
        back = np.load(tmp_path / f"{k}.npy")
        assert back.dtype == np.float32 and back.shape == a.shape and (back == a).all()


def test_versions_2_and_3(tmp_path):
    a = np.arange(5, dtype=np.float32)
    from numpy.lib import format as fmt

    for version in ((2, 0), (3, 0)):
        with open(tmp_path / f"v{version[0]}.npy", "wb") as f:
            fmt.write_array(f, a, version=version)
    lines = "\n".join(f'    print(show(npy.read_f32("{tmp_path}/v{v}.npy").unwrap()))' for v in (2, 3))
    ok(main(lines, "import std.npy\nimport std.strings\n" + PRINT), (expected(a) + "\n") * 2)


def test_errors(tmp_path):
    np.save(tmp_path / "big_endian.npy", np.arange(3, dtype=">f4"))
    np.save(tmp_path / "c8.npy", np.zeros(2, dtype=np.complex64))
    np.save(tmp_path / "good.npy", np.arange(6, dtype=np.float32))
    good = (tmp_path / "good.npy").read_bytes()
    (tmp_path / "short.npy").write_bytes(good[:-4])
    (tmp_path / "magic.npy").write_bytes(b"NUMPY!" + good[6:])
    (tmp_path / "v9.npy").write_bytes(good[:6] + b"\x09" + good[7:])
    np.save(tmp_path / "b1.npy", np.array([True, False]))
    b = bytearray((tmp_path / "b1.npy").read_bytes())
    b[-1] = 2
    (tmp_path / "b1bad.npy").write_bytes(bytes(b))
    names = ["big_endian", "c8", "short", "magic", "v9", "b1bad", "missing"]
    lines = "\n".join(
        f'    match npy.read_f32("{tmp_path / n}.npy") {{ Ok(t) => print("ok") Err(e) => print(e) }}' for n in names
    )
    out, err, code = run(main(lines, "import std.npy\n"))
    assert code == 0, err
    got = out.splitlines()
    assert len(got) == len(names)
    p = str(tmp_path) + os.sep
    assert got[0] == (
        p
        + "big_endian.npy: npy: element type >f4 is not one this reads (little-endian f4, f8, f2, i8, i4, i1, u1 or b1)"
    )
    assert got[1].startswith(p + "c8.npy: npy: element type <c8 is not one this reads")
    assert got[2] == p + "short.npy: npy: the file holds 20 bytes of elements, the header says 24"
    assert got[3] == p + "magic.npy: npy: not a .npy file"
    assert got[4] == p + "v9.npy: npy: version 9 is not one this reads (1, 2 or 3)"
    assert got[5] == p + "b1bad.npy: npy: a bool element is neither 0 nor 1"
    assert got[6].startswith(p + "missing.npy: ")
