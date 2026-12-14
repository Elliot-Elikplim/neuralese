"""Tensor kernels: the Neuralese kernel language (docs/reference/kernels.md).

The self-hosted compiler does the work: compiler/klang.nls reads kernel source and lowers it to NLZ version 0 (the
instruction set, repository Elliot-Elikplim/nlz), and compiler/kc.nls compiles NLZ to C. This package calls it
(`nlsc nlz`, `nlsc kc`); programs run the C with std.kernels, and `neuralese run kernel.nls` does too."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile


class NeuraleseSyntaxError(Exception):
    def __init__(self, msg: str, line: int, col: int):
        super().__init__(f"line {line}, column {col}: {msg}")
        self.line, self.col = line, col


class NeuraleseError(Exception):
    pass


def nlsc(args: list, text: str, suffix: str) -> tuple[str, list | None]:
    """Run `nlsc CMD FILE ARGS...` on text written to a temporary FILE. Returns (output, None), or ("", the error's
    kind, line, column and message) when nlsc reports an error."""
    from ..compiler import BuildError
    from ..compiler.codegen import RUNTIME_DIR
    from ..compiler.resolve import STD
    from ..compiler.selfhost import nlsc as exe

    fd, name = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        env = {**os.environ, "NEURALESE_STD": STD, "NEURALESE_RUNTIME": RUNTIME_DIR}
        r = subprocess.run([exe(), args[0], name, *args[1:]], capture_output=True, text=True, env=env)
    finally:
        os.unlink(name)
    out = r.stdout[:-1] if r.stdout.endswith("\n") else r.stdout  # print adds a line break
    if out.startswith("error\t"):
        _, kind, line, col, msg = out.split("\t", 4)
        return "", [kind, int(line), int(col), msg]
    if r.returncode:
        raise BuildError(f"the self-hosted compiler stopped (exit code {r.returncode}): {r.stderr.strip()[:2000]}")
    return out, None


def compile_source(src: str) -> dict:
    """Kernel source -> its NLZ version 0 program (a dict, ready for json.dump, nlz.run or codegen_c.compile_c)."""
    out, err = nlsc(["nlz"], src, ".nls")
    if err:
        kind, line, col, msg = err
        if kind == "syntax":
            raise NeuraleseSyntaxError(msg, line, col)
        raise NeuraleseError(msg)
    return json.loads(out)


__all__ = ["NeuraleseError", "NeuraleseSyntaxError", "compile_source"]
