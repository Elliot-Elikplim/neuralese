"""A pytest plugin that records every program the test suite compiles, for comparing the two compilers.

    NEURALESE_CORPUS=build/corpus PYTHONPATH=tests python -m pytest -p selfhost.recorder

Each program is written once as <hash>.nls with <hash>.json beside it: the path it was compiled at, whether it used
project packages, and the error message when it did not compile. Usually run through compare.py.
"""

from __future__ import annotations

import hashlib
import json
import os

import neuralese.compiler as compiler


def pytest_configure(config):
    out = os.environ.get("NEURALESE_CORPUS")
    if not out or getattr(compiler, "_recording", False):
        return
    os.makedirs(out, exist_ok=True)
    real = compiler.to_c

    def to_c(src, path=None, packages=None):
        key = hashlib.sha256(f"{path}\0{src}".encode()).hexdigest()[:16]
        meta = {"path": path, "packages": packages is not None, "error": None}
        try:
            return real(src, path, packages)
        except (compiler.SyntaxErr, compiler.TypeErr) as e:
            meta["error"] = str(e)
            raise
        finally:
            base = os.path.join(out, key)
            if not os.path.exists(base + ".json"):
                with open(base + ".nls", "w", encoding="utf-8") as f:
                    f.write(src)
                with open(base + ".json", "w", encoding="utf-8") as f:
                    json.dump(meta, f)

    compiler.to_c = to_c
    compiler._recording = True
