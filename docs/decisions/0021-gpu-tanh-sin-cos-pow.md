# 0021. tanh, sin, cos and pow on the GPU

Date: 2026-12-13. Status: accepted.

## Context

Kernels had `exp` and `log` as device functions in `std.gpu` (decision 0014), and fused elementwise expressions on
GPU tensors used them (decision 0017). `tanh`, `sin`, `cos` and `pow` were missing from both: a kernel could not call
them, and `x.tanh()` on a GPU tensor stopped the program. Models need `tanh` and `pow`, and RoPE's tables need
`sin` and `cos`. The GPU's fast approximate instructions (`sin.approx`, `ex2.approx`) are off the table for the
reason decision 0014 gives: results must not depend on the hardware, and the CPU path of kernels must give the same
bits as the GPU.

## Decision

- `std.gpu` gets `tanh_f32`, `tanh_f64`, `sin_f32`, `sin_f64`, `cos_f32`, `cos_f64`, `pow_f32` and `pow_f64` as
  `@device` functions, written with `+ - * /`, `sqrt`, `floor`, comparisons, integer bit work and the bit casts, so
  the PTX emitter and the CPU path compute the same bits. No fma, as everywhere in kernels.
- Kernels call them as `tanh(x)`, `sin(x)`, `cos(x)` and `pow(x, y)`, like `exp` and `log`: an `i64` argument
  becomes `f64`, an `i32` one is an error that says how to convert it. Fused expressions take `.tanh()`, `.sin()`,
  `.cos()` and `.pow(p)` with a number for `p`.
- They follow C's special cases: `tanh(+-inf) = +-1`, `sin` and `cos` of an infinity are NaN, signed zeros are kept,
  and `pow` has C99's rules (`pow(x, 0) = 1` and `pow(1, y) = 1` even for NaN, `pow(-0, -3) = -inf`, NaN for a
  negative `x` and a non-integer `y`, the `+-inf` cases by `|x|` against 1). The tests compare these with NumPy bit
  for bit.

### How each one works

- `tanh`: `x` itself below `2^-28` (`2^-13` for `f32`); the Taylor series of `tanh` below 0.625 (21 terms for `f64`,
  12 for `f32`); `1 - 2 / (e^2|x| + 1)` above, with `e^2|x| - 1` computed as `2^k (e^r - 1) + (2^k - 1)` from the
  reduced argument in two parts, so it rounds once; and 1 from 22 (10 for `f32`). fdlibm's `t / (t + 2)` form for
  small `x` reached 2.4 ulps, which is why the series is used there.
- `sin` and `cos`: reduce `x` to `n pi/2 + r` with `|r| <= pi/4` in two parts, then fdlibm's kernels with the Taylor
  coefficients (up to `x^19` for `f64`, `x^13` for `f32`) and the quadrant `n mod 4`.
  - `f64` below `2^20 pi/2`: fdlibm's reduction, `pi/2` in up to three pairs of parts, as many as the cancellation
    needs.
  - `f64` above: Payne and Hanek's method in integers, without arrays (kernels have none). The 60 digits of `2/pi`,
    24 bits each, are a binary search of constants; `x`'s mantissa is cut into four 24-bit pieces and multiplied
    with the ten digits that matter, giving `x 2/pi mod 4` exactly to `2^-140`. That is well below the `2^-114` the
    closest double to a multiple of `pi/2` needs (6381956970095103 `2^797`, which the tests include).
  - `f32` below 102,900: `pi/2` in five 8-bit parts and a sixth, so `n` times each of the first five is exact, with
    the running sum kept in two parts (compensated). Plain multi-part subtraction gave 2.4 ulps and 56 bits of `pi/2`
    gave 3.5 ulps near 52,516; these are the fixes. Above 102,900, `f32` uses the `f64` functions and rounds.
- `pow`: for `f64`, double-double arithmetic (pairs `hi + lo`, Dekker's exact products). Integer `y` from 2 to 64 by
  repeated squaring, so a result that fits in a double comes out exact; otherwise `log x` to about `2^-100`
  (`2 atanh(f / (2 + f))` with the series in double-double), times `y` exactly, and `e^(zh + zl)` with `ln 2` in
  three parts. `f32` uses `e^(y log x)` with `std.gpu`'s `f64` `exp` and `log` (about `2^-45` relative error) and
  rounds; `y` of 2, 1 and -1 are exact shortcuts in both.

### Accuracy

Measured on prototypes in C (no fma, the same operations), which the `std.gpu` versions match bit for bit on 14,000
inputs per type through the CPU path of kernels. Errors in ulps of the exact result, against `long double` (and
40-digit values for the hard cases):

| | `f32` | `f64` |
|---|---|---|
| `tanh` | 1.31, every `f32` input | 1.30, 400,000 per range sampled |
| `sin` | 0.79, every input below 102,900; 0.50 above, sampled | 0.75, sampled from 0 to `2^1024` |
| `cos` | 0.79, the same | 0.77, the same |
| `pow` | 0.50, 2 million sampled | 1.17, 2 million sampled; `n^k` for `n` in -30..30 and `k` in 2..20 correctly rounded |

The C library's own `tanh`, `sin` and `cos` are within about 1 ulp too, so the CPU's tensor operations and the GPU's
can differ in the last bit or two, as with `exp` and `log`. `tests/gpu/test_kernel_features.py` checks the bounds
above (a little looser, for other samples) against NumPy in a wider type, the special values bit for bit, and the
integer powers exactly; `tests/gpu/test_fuse.py` checks fused expressions against the CPU's.

## Consequences

- Elementwise training code can use `tanh`, `sin`, `cos` and `pow` on GPU tensors, and kernels can call them.
- They are longer than the hardware's approximations: `sin` and `cos` for huge `f64` arguments call the reduction
  three times (one value per call, since device functions return one value), but only above `2^20 pi/2`. The
  ordinary path is a reduction and one polynomial, as in any C library.
- Not checked on a GPU yet: the PTX is checked as text here, as for decisions 0014 and 0017.
- Next on the GPU (from decision 0017): integer types and `+=`, then reductions.

_Edited on 14 December 2026: reworded to describe the operations in general terms, with no change to the decision._
