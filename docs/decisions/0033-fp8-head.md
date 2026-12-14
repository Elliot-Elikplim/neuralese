# 0033. An FP8 vocabulary head in Neuralese

Date: 2026-12-14. Status: accepted.

## Context

A model's output head can run in FP8 with tensorwise scaling: each operand is quantized with one scale for the whole tensor,
`scale = max(amax(abs(x)), 1e-12) / 448` and `q = clamp(x / scale, -448, 448)` in `float8_e4m3fn`, and the product is
`torch._scaled_mm(qx, qw.t(), scale_a, scale_b, out_dtype=bf16)` with the weight kept as `[N, K]`. Decision 0016
replaced FP8 through cuBLASLt with our own products, and decision 0031's FP8 product has no scales and one type for
a, b and c, so the head still had no path.

## Decision

- **`quantize_e4m3(x)`** returns an `Fp8` of `q` and `scale`, with `fp8.py`'s formula: one pass of blocks that each
  find the largest magnitude of 65536 elements, one block that takes the largest of those and works out the scale on
  the GPU (so nothing waits for the host), and an elementwise pass that divides, clamps and rounds to nearest even.
  NaN wins the maximum, as in `torch.amax`.
- **`fp8_matmul_t(a, b)`** multiplies `a.q` `[m, k]` by the transpose of `b.q` `[n, k]` on tensor cores, from
  decision 0031's template: b's rows already run along k, so its tile is loaded straight into the transposed layout
  the FP8 fragments read. The epilogue multiplies the `f32` sum by `a.scale * b.scale` and rounds once to bf16.
- The scales stay tensors on the device, as `fp8.py` passes them to `_scaled_mm`, rather than host numbers.

## Consequences

- The head's forward product can run as in `fp8.py`. On whole numbers where every step is exact the result is the
  exact product rounded once to bf16, which the tests check on the CPU path for ragged shapes; on random values it is
  within the bound of k `f32` roundings plus the final one of the exact product of the quantized values, and the
  quantized values match `fp8.py`'s formula in NumPy with ml_dtypes.
- Needs compute capability 8.9 or later on a GPU (the owner's RTX 5060 has it); older GPUs are told so.
- Not run on a GPU yet. The backward products and the delayed (amax history) scaling some FP8 recipes use are not
  built; `fp8.py` uses current scaling, which this matches.

_Edited on 14 December 2026: reworded to describe the operations in general terms, with no change to the decision._
