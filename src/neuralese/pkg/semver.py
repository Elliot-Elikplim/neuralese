"""Semantic versions and the requirements written in a manifest.

"1.2" or "1.2.0" means 1.2.0 or later with the same major version (for 0.x, the same minor); "=1.2.3" means that
version only."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .errors import PackageError

_V = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")


@dataclass(frozen=True, order=True)
class Version:
    major: int
    minor: int
    patch: int

    @staticmethod
    def parse(text: str, what: str = "version") -> Version:
        m = _V.fullmatch(text.strip())
        if not m:
            raise PackageError(f"{what} {text!r} is not a version like 1.4.2")
        return Version(*(int(g) for g in m.groups()))

    def line(self) -> tuple:
        """Versions on one line are compatible: same major, or for 0.x the same minor."""
        return (0, self.minor) if self.major == 0 else (self.major,)

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"


@dataclass(frozen=True)
class Requirement:
    minimum: Version
    exact: bool = False

    @staticmethod
    def parse(text: str) -> Requirement:
        t = text.strip()
        exact = t.startswith("=")
        if exact:
            t = t[1:].strip()
        parts = t.split(".")
        if not 1 <= len(parts) <= 3 or not all(re.fullmatch(r"0|[1-9][0-9]*", p) for p in parts):
            raise PackageError(f"version requirement {text!r} is not like 1.2, 1.2.3 or =1.2.3")
        if exact and len(parts) != 3:
            raise PackageError(f"an exact requirement names all three numbers, as in =1.2.3, not {text!r}")
        nums = [int(p) for p in parts] + [0] * (3 - len(parts))
        return Requirement(Version(*nums), exact)

    def allows(self, v: Version) -> bool:
        if self.exact:
            return v == self.minimum
        return v >= self.minimum and v.line() == self.minimum.line()

    def __str__(self) -> str:
        return ("=" if self.exact else "") + str(self.minimum)
