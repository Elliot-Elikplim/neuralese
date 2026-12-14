"""The test suite's runner for kernel programs: build the C from compiler/kc.nls (through codegen_c.py) with the
system C compiler and call it from Python (ctypes), so tests can compare with NumPy and PyTorch. Builds are cached by
the hash of the source, so a program compiles once. Programs run kernels with std.kernels; this stays out of the
package so that the command does not need NumPy."""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile

import numpy as np

from neuralese.kernels.codegen_c import Compiled, compile_c

CACHE = os.environ.get("NEURALESE_CACHE", os.path.join(tempfile.gettempdir(), "neuralese-cache"))
CFLAGS = ["-O3", "-march=native", "-fopenmp", "-fPIC", "-shared"]
ERRORS = {
    -1: "negative loop count",
    -2: "gather index out of range",
    -3: "out of memory",
    -4: "a collective failed",
    -5: "all_to_all splits an axis that does not divide by the number of ranks",
}
_DIST = None


class NativeError(Exception):
    pass


class NativeProgram:
    def __init__(self, compiled: Compiled, cc: str = "cc", flags: list | None = None):
        self.compiled = compiled
        os.makedirs(CACHE, exist_ok=True)
        flags = flags or CFLAGS
        key = hashlib.sha256((compiled.source + " ".join(flags)).encode()).hexdigest()[:16]
        so = os.path.join(CACHE, f"nls_{key}.so")
        if not os.path.exists(so):
            # Unique temporary names: several processes can build the same kernel at once.
            tmp = f".{os.getpid()}.tmp"
            c = os.path.join(CACHE, f"nls_{key}.c")
            with open(c + tmp, "w") as f:
                f.write(compiled.source)
            os.replace(c + tmp, c)
            r = subprocess.run([cc, *flags, c, "-o", so + tmp, "-lm"], capture_output=True, text=True)
            if r.returncode:
                raise NativeError(f"C compiler failed:\n{r.stderr}")
            os.replace(so + tmp, so)
        self.lib = ctypes.CDLL(so)
        self.fn = self.lib.nls_main
        self.fn.restype = ctypes.c_int
        if hasattr(self.lib, "nls_set_collectives"):
            d = dist(cc)
            self.lib.nls_set_collectives.argtypes = [ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p]
            a2a = ctypes.cast(d.nls_kc_dist_a2a, ctypes.c_void_p)
            ar = ctypes.cast(d.nls_kc_dist_ar, ctypes.c_void_p)
            if self.lib.nls_set_collectives(d.world, a2a, ar):
                raise NativeError("cannot set the program's collectives")

    def __call__(self, **inputs) -> dict:
        ptr = ctypes.POINTER(ctypes.c_float)
        keep, args = [], []
        for name, shape in self.compiled.inputs:
            if name not in inputs:
                raise NativeError(f"missing input {name!r}")
            a = np.ascontiguousarray(
                np.broadcast_to(np.asarray(inputs[name], dtype=np.float32), shape), dtype=np.float32
            )
            keep.append(a)
            args.append(a.ctypes.data_as(ptr))
        outs = {}
        for name, shape in self.compiled.outputs:
            o = np.empty(shape, dtype=np.float32)
            outs[name] = o
            args.append(o.ctypes.data_as(ptr))
        rc = self.fn(*args)
        if rc:
            raise NativeError(ERRORS.get(rc, f"error {rc}"))
        return outs


def dist(cc: str = "cc"):
    """std.dist's collectives for kernel programs (runtime/nls_kc_dist.c), built once and joined to the group that
    NLS_RANK, NLS_WORLD and NLS_DIST_ID name (a group of one without them). The library has `world` and `rank`."""
    global _DIST
    if _DIST is not None:
        return _DIST
    from neuralese.compiler.codegen import RUNTIME_DIR

    names = ["nls_core.h", "nls_sys.h", "nls_tensor.h", "nls_dist_plugin.h", "nls_dist.h", "nls_kc_dist.c"]
    h = hashlib.sha256(cc.encode())
    for n in names:
        with open(os.path.join(RUNTIME_DIR, n), "rb") as f:
            h.update(n.encode() + b"\0" + f.read())
    os.makedirs(CACHE, exist_ok=True)
    so = os.path.join(CACHE, f"nls_kc_dist_{h.hexdigest()[:16]}.so")
    if not os.path.exists(so):
        tmp = f"{so}.{os.getpid()}.tmp"
        flags = ["-O2", "-fPIC", "-shared", "-fvisibility=hidden"]
        r = subprocess.run(
            [cc, *flags, os.path.join(RUNTIME_DIR, "nls_kc_dist.c"), "-o", tmp, "-lm"], capture_output=True, text=True
        )
        if r.returncode:
            raise NativeError(f"C compiler failed on the collectives library:\n{r.stderr}")
        os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    lib.nls_kc_dist_join.restype = ctypes.c_long
    lib.nls_kc_dist_error.restype = ctypes.c_char_p
    lib.nls_kc_dist_rank.restype = ctypes.c_long
    world = lib.nls_kc_dist_join()
    if world < 1:
        raise NativeError("cannot join the group: " + lib.nls_kc_dist_error().decode())
    lib.world, lib.rank = world, lib.nls_kc_dist_rank()
    _DIST = lib
    return lib


def build(prog: dict, input_shapes: dict | None = None, fuse: bool = True, **kw) -> NativeProgram:
    return NativeProgram(compile_c(prog, input_shapes, fuse), **kw)
