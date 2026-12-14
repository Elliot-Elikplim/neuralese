"""Generics, Option, Result and the ? operator."""

import os

from support import EX, run


# -- generics, Option, Result, ? ---------------------------------------------------------------------------------------
def test_generics_example():
    out, err, code = run(open(os.path.join(EX, "generics.nls")).read(), sanitize=True)
    assert code == 0 and "ERROR" not in err, err
    assert out == (
        'Pair { first: 1, second: "one" } Pair { first: "one", second: 1 } one\n9 z 1.5\n'
        '2 Some("b") Some("a") None true\n40\n'
        "Tree.Node(1, [Tree.Node(2, []), Tree.Node(3, [Tree.Leaf])]) 3\n"
        'Ok(42) Err("empty") Err("negative: -3") 7 -1\nSome(2) None 1\nmissing\n'
        'true [1, 2] true empty\nSome(Pair { first: 2, second: ["s"] })\n'
    )
