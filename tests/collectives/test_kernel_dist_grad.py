"""grad() through the kernel-language collectives on the native backend, one process per rank (docs/reference/kernels.md,
Collectives; compiler/kgrad.nls). Each rank's gradient is checked against NumPy: all_to_all gives back the all_to_all
of the gradient along the same axis, all_reduce_sum the sum of every rank's gradient, and sum_values the gradient as
it is. tests/kernels/test_grad.py checks the same rules against finite differences in float64.
"""

import numpy as np
import pytest
from test_kernel_dist import a2a, inputs, leftovers, run

SRC = """
main(x: [6, 12], R1: [6, 12], R2: [6, 12], R3: [6, 12]) -> (loss, gx) {
    y1 = all_to_all(x, axis=AXIS)
    y2 = all_reduce_sum(x * 2)
    y3 = sum_values(exp(x))
    loss = sum(reshape(y1 * R1 + y2 * R2 + y3 * R3, shape=[-1]), axis=0)
    gx = grad(loss, x)
}
"""
SPEC = [[k, [6, 12]] for k in ("x", "R1", "R2", "R3")]


@pytest.mark.parametrize("n, axis", [(2, 0), (2, -1), (3, 1)])
def test_gradients_through_collectives_against_numpy(tmp_path, n, axis):
    before = set(leftovers())
    lines = run(tmp_path, n, SRC.replace("AXIS", str(axis)), SPEC)
    assert sorted(lines) == sorted(f"ok {r} {n}" for r in range(n))
    ins = [inputs(r, SPEC) for r in range(n)]
    back = a2a([i["R1"] for i in ins], axis)
    s2 = sum(i["R2"] for i in ins)
    for r in range(n):
        want = back[r] + 2 * s2 + np.exp(ins[r]["x"]) * ins[r]["R3"]
        got = np.load(tmp_path / f"{r}.npz")["gx"]
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4, err_msg=f"rank {r}")
    assert set(leftovers()) == before
