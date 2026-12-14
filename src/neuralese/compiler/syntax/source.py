"""Source positions and syntax errors.

Lines of imported files are numbered from FILE_STRIDE * (file index), so one int carries both the file and the line
through the checker and into the generated C, where panics print the file name. FILES[0] is the main file, which is
shown as plain "line N".
"""

from __future__ import annotations

FILE_STRIDE = 10_000_000
FILES: list = ["<main>"]


def where(line: int) -> str:
    k, n = divmod(line, FILE_STRIDE)
    return f"line {n}" if k == 0 or k >= len(FILES) else f"{FILES[k]} line {n}"


class SyntaxErr(Exception):
    def __init__(self, msg: str, line: int, col: int = 0):
        super().__init__(f"{where(line)}: {msg}")
        self.line, self.col, self.msg = line % FILE_STRIDE, col, msg
