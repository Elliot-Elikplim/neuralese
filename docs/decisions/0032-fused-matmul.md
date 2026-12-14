# 0032. Fused matrix products for transformer layers

Date: 2026-12-14. Status: accepted.

## Context

Transformer blocks under bf16 autocast do the same few steps around every product: the
attention and feed-forward inputs are `h = rms_norm(xs).bf16()` and then `h @ w`; the feed-forward block is
`(silu(h @ wg) * (h @ wu)) @ wd`; and each block's output is a bf16 product added to the `f32` residual stream. Done
step by step on the GPU, each step writes its result to memory and the next reads it back: the normalized stream,
both halves of the gate and the product before the residual add. At training sizes those intermediate tensors are as
large as the products, so the steps around a product can cost as much memory traffic as the product itself. Decision
0031 gave bf16 products on tensor cores from one kernel template, and the owner asked for products with the work
before and after them fused in, measured against the unfused path and PyTorch's layers.

## Decision

- **Five kernels in std.nn** from the template of decision 0031 (128 threads, a 64 x 64 tile of c, k in steps of
  32, ragged edges stored as 0), generated from one description so they stay alike:
  - `mm_norm_bf16`: the prologue normalizes while a's tile is loaded, `x * rs[row] * g[col]` rounded to bf16 as it is
    stored, with the row scales `rs = 1 / sqrt(mean(x^2) + eps)` from a small reduction kernel (`row_rsqrt_f32`, the
    reduction of `rms_norm_f32`) run first. The normalized stream is never written.
  - `mm_norm_swiglu_bf16`: the same prologue, then two accumulators, one per weight, and the epilogue
    `silu(gate) * up` with the gate rounded to bf16 first, so neither half is written.
  - `mm_swiglu_bf16`: the same without the norm, for a bf16 input.
  - `mm_bias_bf16`: `c = acc + bias[col]` in `f32`, rounded once.
  - `mm_add_bf16`: `c = res + acc.bf16()` in `f32`, the residual add.
- **Host functions** `norm_matmul`, `norm_swiglu`, `swiglu_matmul`, `matmul_bias` and `matmul_add` check shapes with
  `a.matmul(b)`'s rules for 2- and 3-axis operands (batches equal, or one side unbatched) and name the bad operand
  when they refuse. `silu_mul_bf16` is the unfused gate with the same roundings, for comparison and for code that
  has the halves already. std.gpu gains `empty_f32`, `empty_bf16` and `empty_f8e4m3`, new tensors whose elements a
  kernel will write, so the results are not cleared first.
- **Same bits as the unfused path.** Each function is specified as the unfused steps with `gpu.matmul_bf16` as the
  product, and its rounding points are PyTorch's under bf16 autocast: the normalized input and the gate's halves are
  rounded to bf16, sums are in `f32`. The tests check that equality bit for bit on the CPU path, where the kernels
  add exact products in k order as `gpu.matmul_bf16` does.

## Consequences

- A model's projections and feed-forward block can run with a product and its neighbours in one kernel, and the
  normalized stream and the gate's halves no longer go through memory.
- Not run on a GPU yet, as for decisions 0030 and 0031. The benchmark against the unfused path and PyTorch's layers
  comes next: its unfused path needs `.bf16()` and the other conversions on GPU tensors, which still run on the CPU
  only. The tile shape and the lack of `cp.async` double buffering are the same starting points as decision 0031's.
- The row scales are a second, small launch. Folding them into the product would need each block to read a row's
  whole length before its first tile, which is the same traffic; it stays separate unless a measurement says
  otherwise.
- Backward products are not fused yet; autograd (decision 0014) differentiates the unfused kernels.

_Edited on 14 December 2026: reworded to describe the operations in general terms, with no change to the decision._
