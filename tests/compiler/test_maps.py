"""Maps."""

import os

from support import EX, run

# -- maps --------------------------------------------------------------------------------------------------------------


def test_shapes_example():
    src = open(os.path.join(EX, "shapes.nls")).read()
    out, err, code = run(src, sanitize=True)
    assert code == 0 and "Ama: 75 [50, 25]" in out and "not found" in out and "ERROR" not in err, err


def test_literal_hash_matches_the_runtime():
    from neuralese.compiler.codegen import str_hash

    assert str_hash(b"alpha") == 5934170795718850739
    assert all(str_hash(s.encode()) & 1 for s in ("", "a", "key 7"))
