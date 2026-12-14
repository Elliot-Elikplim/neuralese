"""Parsing and lowering: the NLZ produced, and the errors a model (or person) gets for a bad program."""

import pytest

from neuralese.kernels import NeuraleseError, NeuraleseSyntaxError, compile_source


def main_body(src):
    return compile_source(src)["body"]


def test_assignment_renames_the_last_temporary():
    assert main_body("main(e, s) -> y { y = e / s }") == [["y", "div", "e", "s"]]


def test_precedence_matmul_before_mul_before_add():
    body = main_body("main(a, b, c, d) -> y { y = a + b * c @ d }")
    assert body == [["_1", "matmul", "c", "d"], ["_2", "mul", "b", "_1"], ["y", "add", "a", "_2"]]


def test_less_than_is_gt_swapped_and_negative_numbers_fold():
    assert main_body("main(a) -> y { y = a < -2 }") == [["y", "gt", -2.0, "a"]]


def test_attributes_and_multiline_calls():
    body = main_body("""main(x) -> y {
        y = sum(x,
                axis=-1, keep=true)
    }""")
    assert body == [["y", "sum", "x", {"axis": -1, "keep": True}]]


def test_words_loops_and_several_returns():
    p = compile_source("""
    word split(x) -> (a, b) { a = x * 2; b = x + 1 }
    main(x, n) -> (a, b, acc) {
        acc = 0
        loop n carry (acc) { acc = acc + i }
        a, b = split(x)
    }""")
    assert p["words"]["split"]["returns"] == ["a", "b"]
    assert p["body"][1] == ["_", "loop", "n", {"carry": ["acc"], "body": [["acc", "add", "acc", "i"]]}]
    assert p["body"][2] == [["a", "b"], "call", "split", "x"]


def test_shapes_are_kept_for_the_native_backend():
    p = compile_source("main(x: [2, 3], s: []) -> x { }")
    assert p["input_shapes"] == {"x": [2, 3], "s": []}


@pytest.mark.parametrize(
    "src, msg",
    [
        ("main(x) -> y { y = z }", "'z' is read before it is written"),
        ("main(x) -> y { y = foo(x) }", "unknown function 'foo'"),
        ("main(x) -> y { y = exp(x, x) }", "exp takes 1 arguments"),
        ("word w(a, b) -> c { c = a }\nmain(x) -> y { y = w(x) }", "takes 2 arguments"),
        ("main(x) -> y { loop 3 carry (q) { y = x } }", "carried name 'q'"),
        ("main(x) -> y { _t = x; y = x }", "reserved"),
        ("main(x) -> y { y = 2 @ x }", "@ needs tensors"),
        ("main(x) -> y { }", "never written"),
    ],
)
def test_lowering_errors(src, msg):
    with pytest.raises(NeuraleseError, match=msg):
        compile_source(src)


@pytest.mark.parametrize(
    "src, line",
    [
        ("main(x) -> y {\n  y = x +\n}", 2),
        ("main(x) -> y {\n  y = x $ 2\n}", 2),
        ("main(x) -> y {\n  y = x\n", 3),
    ],
)
def test_syntax_errors_name_the_line(src, line):
    with pytest.raises(NeuraleseSyntaxError) as e:
        compile_source(src)
    assert e.value.line == line
