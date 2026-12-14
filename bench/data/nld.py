"""Write .nld files from NumPy arrays and find a column's bytes in one, for the loader benchmarks.

The layout is the one runtime/nls_data.h writes (docs/decisions/0010-data-loading.md): a 40-byte header, a column
table, and each column's data starting on a 4096-byte boundary.
"""

import struct

import numpy as np

CODES = {np.dtype("float32"): 0, np.dtype("float64"): 1, np.dtype("int32"): 2, np.dtype("int64"): 3}
DTYPES = {v: k for k, v in CODES.items()}
ALIGN = 4096


def align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def fnv(data, h):
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def header(rows, cols):
    """cols: [(name, dtype, shape per row)] -> (header bytes, data offset of each column)."""
    hlen = 40 + sum(2 + len(n.encode()) + 4 + 8 * len(s) + 24 for n, _, s in cols)
    at = align(hlen)
    table, offs = b"", []
    for name, dt, shape in cols:
        nb = name.encode()
        row_bytes = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
        dlen = rows * row_bytes
        table += struct.pack("<H", len(nb)) + nb + bytes([CODES[dt], len(shape), 0, 0])
        table += b"".join(struct.pack("<Q", d) for d in shape) + struct.pack("<QQQ", at, dlen, 0)
        offs.append(at)
        at = align(at + dlen)
    head = b"NLDATA\x00\x01" + struct.pack("<IIQQ", 1, len(cols), rows, hlen)
    full = head + b"\x00" * 8 + table
    h = fnv(full[:32], 0xCBF29CE484222325)
    h = fnv(b"\x00" * 8, h)
    h = fnv(full[40:], h)
    return head + struct.pack("<Q", h) + table, offs, at


def write(path, rows, cols, fill, chunk=65536):
    """Write a file of `rows` rows; fill(name, start, end) returns that column's rows start..end as an array."""
    head, offs, end = header(rows, cols)
    with open(path, "wb") as f:
        f.write(head)
        for (name, dt, shape), off in zip(cols, offs):
            f.seek(off)
            for s in range(0, rows, chunk):
                e = min(rows, s + chunk)
                a = np.ascontiguousarray(fill(name, s, e), dtype=dt)
                assert a.shape == (e - s, *shape), (name, a.shape)
                f.write(a.tobytes())
        f.truncate(end)


def columns(path):
    """name -> (dtype, shape per row, data offset, rows) for the fixed-size columns of an .nld file."""
    with open(path, "rb") as f:
        b = f.read(65536)
    _, _, ncols, rows, _ = struct.unpack_from("<8sIIQQ", b, 0)
    pos, out = 40, {}
    for _ in range(ncols):
        (nl,) = struct.unpack_from("<H", b, pos)
        name = b[pos + 2 : pos + 2 + nl].decode()
        pos += 2 + nl
        code, ndim = b[pos], b[pos + 1]
        pos += 4
        shape = struct.unpack_from(f"<{ndim}Q", b, pos)
        pos += 8 * ndim
        off, _, _ = struct.unpack_from("<QQQ", b, pos)
        pos += 24
        if code in DTYPES:
            out[name] = (DTYPES[code], tuple(shape), off, rows)
    return out


def memmap(path, name):
    dt, shape, off, rows = columns(path)[name]
    return np.memmap(path, dtype=dt, mode="r", offset=off, shape=(rows, *shape))
