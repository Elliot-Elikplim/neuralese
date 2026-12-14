# 0035. f16, bf16 and FP8 elements in kernels

Date: 2026-12-14. Status: accepted.

## Context

Decision 0016 planned tensor-core matrix products for training in bf16, and later FP8. Its first part for
that is the types themselves: a kernel had to be able to take a `Tensor<bf16>` and keep tiles of one in shared
memory, before any warp-wide multiply can read them. Tensors of `f16`, `bf16`, `f8e4m3` and `f8e5m2` already exist on
the host (decision 0008) with their conversions in `runtime/nls_tensor.h`, and those conversions are the rules a
kernel must keep: a model trained partly on the CPU path and partly on a GPU must round the same way on both.

## Decision

- Tensor parameters and shared arrays may be `f16`, `bf16`, `f8e4m3` or `f8e5m2`. Scalars, locals and `@device`
  parameters stay `i32`, `i64`, `f32`, `f64` and `bool`: there is no arithmetic in the narrow types.
- `x[i]` on such an array is an `f32`, exactly. `x[i] = v` takes an `f32` and rounds it to the element type, to
  nearest with ties to even. `x[i] += v` reads, adds in `f32` and rounds once.
- The checker writes the conversions as calls to `@device` functions in `std.gpu`, `bf16_dec` and `bf16_enc` and
  the like, on the element's code (its raw bits in an `i32`). Both back ends then need nothing new but two- and
  one-byte loads and stores: PTX `ld.u16`, `st.u16`, `ld.u8` and `st.u8`, the index scaled by the element's size,
  and `uint16_t` and `uint8_t` arrays on the CPU path.
- `f16`, `f8e4m3` and `f8e5m2` share one encoder and one decoder, given the exponent and mantissa widths and the bias;
  `bf16` is the top half of an `f32`. The results are those of `nls_tenc_f` and `nls_tdec`: past the largest value
  `f16`, `bf16` and `f8e5m2` become infinity and `f8e4m3` (which has no infinity) becomes NaN; NaN keeps its sign,
  and `f16` and `bf16` keep the top bits of its payload. The tests compare the kernel's conversions with the CPU's,
  both ways, bit for bit, over 100,000 random `f32` bit patterns and each type's edge values.
- Shared arrays of these types start on 16 bytes, which `ldmatrix` needs; the others keep 8. The 48 KiB limit counts
  their real size.

## Consequences

- Each conversion is a function call in PTX, a few dozen integer instructions. That is fine for the elementwise
  kernels and for staging tiles, and the matrix-product kernels will not convert element by element: tensor-core
  fragments take the codes as they are. If profiling on a GPU shows the calls matter elsewhere, `cvt.rn.f16.f32`,
  `cvt.rn.bf16.f32` (sm_80) and `cvt.rn.satfinite.e4m3x2.f32` (sm_89) can replace them for the cases where they
  agree with the CPU's rules (they saturate FP8 instead of making NaN or infinity, so not as the default).
- Fused elementwise expressions on GPU tensors (decision 0017) do not take these types yet; that is the next step
  for the elementwise path, and it can use the same functions.
- Not run on a GPU yet: the PTX is checked as text, as for the GPU kernel decisions before it, and the CPU path
  runs for real.

_Edited on 14 December 2026: reworded to describe the operations in general terms, with no change to the decision._
