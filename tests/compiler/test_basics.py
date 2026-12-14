"""Values, printing, control flow, structs and lists."""

import os

from support import EX, run

# -- values and printing ---------------------------------------------------------------------------------------------


# -- control flow -----------------------------------------------------------------------------------------------------


# -- structs, lists, sharing ------------------------------------------------------------------------------------------


def test_examples_dir():
    src = open(os.path.join(EX, "first.nls")).read()
    out, err, code = run(src, sanitize=True)
    assert code == 0 and "fib(20) = 6765" in out and "ERROR" not in err, err
