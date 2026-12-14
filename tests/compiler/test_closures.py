"""Closures and functions as values."""

import os

from support import EX, ok

# -- closures and functions as values ----------------------------------------------------------------------------------


def test_closures_example_with_std_lists():
    ok(
        open(os.path.join(EX, "closures.nls")).read(),
        """["Kofi", "Ama", "Esi"]
2 true
95 Some(Person { name: "Kofi", age: 24 })
ticket #1 ticket #2
Ama pressed OK
["A", "B"]
""",
        path=os.path.join(EX, "closures.nls"),
    )
