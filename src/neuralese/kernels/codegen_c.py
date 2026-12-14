"""The native backend: an NLZ version 0 program -> one C file with no dependencies beyond libm, exporting
`int nls_main(const float *in0, ..., float *out0, ...)` (and nls_main_v and nls_meta, for std.kernels).
compiler/kc.nls in the self-hosted compiler writes it (words inlined, one buffer per write, static shapes,
elementwise chains fused into one loop); this calls `nlsc kc`.

Return codes of nls_main: 0 ok, -1 negative loop count, -2 gather index out of range, -3 out of memory, -4 a
collective failed, -5 an all_to_all axis that does not divide by the number of ranks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from . import nlsc


class CompileError(Exception):
    pass


@dataclass
class Compiled:
    source: str
    inputs: list  # (name, shape)
    outputs: list  # (name, shape)
    stats: dict = field(default_factory=dict)  # ops, fused, buffers


def compile_c(prog: dict, input_shapes: dict | None = None, fuse: bool = True) -> Compiled:
    shapes = dict(prog.get("input_shapes", {}))
    shapes.update(input_shapes or {})
    p = {**prog, "input_shapes": {k: [int(d) for d in v] for k, v in shapes.items()}}
    out, err = nlsc(["kc", "meta"] + ([] if fuse else ["nofuse"]), json.dumps(p), ".json")
    if err:
        raise CompileError(err[3])
    meta, source = out.split("\n", 1)
    m = json.loads(meta)
    return Compiled(
        source,
        [(n, tuple(s)) for n, s in m["inputs"]],
        [(n, tuple(s)) for n, s in m["outputs"]],
        m["stats"],
    )
