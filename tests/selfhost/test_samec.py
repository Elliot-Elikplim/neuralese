"""The both-compilers check (samec.py): it is on for the suite, reports a difference, and leaves out what the
self-hosted compiler does not take yet."""

import os

import pytest

import neuralese.compiler as compiler
from selfhost import samec

PROG = 'fn main() {\n    print("hi", 1 + 2)\n}\n'


def test_on_for_the_suite():
    if os.environ.get("NEURALESE_SAMEC") == "0":
        pytest.skip("NEURALESE_SAMEC=0")
    assert getattr(compiler, "_samec", False)


def test_same_c_passes():
    samec.compare(PROG, None, compiler.to_c(PROG))


def test_a_difference_fails():
    with pytest.raises(samec.Mismatch, match="disagree"):
        samec.compare(PROG, None, compiler.to_c(PROG).replace("hi", "ho"))


def test_errors_are_compared_too():
    src = "fn main() {\n    let x: int = true\n}\n"
    with pytest.raises(compiler.TypeErr) as e:
        compiler.to_c(src)
    samec.compare(src, None, f"error\t{e.value.line}\t0\t{e.value}")
    with pytest.raises(samec.Mismatch):
        samec.compare(src, None, f"error\t{e.value.line}\t0\tsomething else")


def test_left_out():
    assert not samec.left_out("component Page() {\n}\n", None)  # both compilers give the browser error
    assert samec.left_out("import std.gpu\nfn main() {\n}\n", None)
    assert not samec.left_out(PROG, object())  # packages are compared too
    assert not samec.left_out(PROG, None)
    assert not samec.left_out('fn main() {\n    print("component x")\n}\n', None)
