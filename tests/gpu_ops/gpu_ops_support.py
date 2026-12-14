"""Helpers for the GPU tensor operation tests in this folder.

tests/gpu belongs to the tests run on a real GPU, so these tests keep their own helpers: the same as
tests/gpu/test_gpu.py's `fake`, `run`, `ptx` and `type_error`, but with the stand-in driver built from fake_cuda_ops.c,
which includes tests/gpu/fake_cuda.c unchanged and adds what these tests need.
"""

import os
import subprocess

import pytest

from neuralese import compiler
from neuralese.compiler import build, selfhost
from selfhost import samec

HERE = os.path.dirname(os.path.abspath(__file__))

# cuBLAS and NCCL are looked for only in NLS_CUDA_LIBS, so a real copy on the machine never stands in for the fakes.
FAKE_ONLY = {"NLS_CUDA_SEARCH": "off"}


@pytest.fixture(scope="session")
def fake(tmp_path_factory):
    d = tmp_path_factory.mktemp("fake_cuda_ops")
    src = os.path.join(HERE, "fake_cuda_ops.c")
    subprocess.run(["cc", "-shared", "-fPIC", "-O1", "-o", str(d / "libcuda.so.1"), src], check=True)
    return str(d)


def run(src, fake_dir, path=None, **env):
    samec.nlsc()
    exe = build(src, path=path, compiler="auto")  # GPU programs are built by the self-hosted compiler
    e = {**os.environ, "LD_LIBRARY_PATH": fake_dir, **FAKE_ONLY, **env}
    r = subprocess.run([exe], capture_output=True, text=True, env=e, timeout=60)
    return r.stdout, r.stderr, r.returncode


def ptx(src, tmp_path):
    f = tmp_path / "k.nls"
    f.write_text(src)
    r = subprocess.run(
        [samec.nlsc(), "ptx", str(f), str(f)],
        capture_output=True,
        text=True,
        env={**os.environ, "NEURALESE_STD": selfhost.STD},
    )
    assert r.returncode == 0, r.stderr
    return r.stdout


def type_error(src, match):
    samec.nlsc()  # built under samec's guard first, so building it does not compare it with itself
    with pytest.raises((compiler.TypeErr, compiler.SyntaxErr), match=match):
        compiler.compile_c(src)
