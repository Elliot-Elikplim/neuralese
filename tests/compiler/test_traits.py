"""Traits: declaring and implementing them, default methods, bounds on type parameters, operators through Eq and
Ord, static trait methods, supertraits, generic impls and traits across modules."""

import os

from support import EX, ok


def test_traits_example():
    path = os.path.join(EX, "traits.nls")
    ok(
        open(path).read(),
        """v1.10 v1.10! Box(v0.9)
[Version { major: 0, minor: 9 }, Version { major: 1, minor: 2 }, Version { major: 1, minor: 10 }]
true true false
10 neuralese
""",
        path=path,
    )
