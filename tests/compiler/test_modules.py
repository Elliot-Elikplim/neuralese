"""Modules, visibility and the standard library."""

import os

from support import EX, ok

# -- modules and the standard library ----------------------------------------------------------------------------------
MODS = os.path.join(EX, "modules")


def test_modules_example():
    path = os.path.join(MODS, "app.nls")
    ok(
        open(path).read(),
        """Point { x: 3.0, y: 4.0 } 5.0
Shape.Circle(Point { x: 0.0, y: 0.0 }, 1.0) 3.0
Shape.Rect(Point { x: 0.0, y: 0.0 }, Point { x: 3.0, y: 4.0 }) 12.0
a-b-c 007 olléh
Some(-42) None ["the", "quick", "fox"]
[1, 1, 3, 4, 5, 9] ["apple", "fig", "pear"] [3, 2, 1]
true Some(2) 4.0 Some(8) Some(1.0)
Some(3) None hé ["h", "é", "l", "l", "o"] [104, 195, 169] 233 λ
9
2
""",
        path=path,
    )
