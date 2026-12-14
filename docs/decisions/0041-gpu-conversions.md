# 0041. Conversions between element types on the GPU

Date: 2026-12-14. Status: accepted.

## Context

`.bf16()`, `.f32()` and the other conversions ran only on the CPU, so a GPU tensor had to be copied back to convert
it. bf16 models convert on every step (`rms_norm(x).bf16()` under autocast, bf16 products added to an `f32`
residual), and the unfused path that decision 0032's fused products are measured against needs them on the device.
The CPU's conversions round once: into `f16`, `bf16`, `f8e4m3` and `f8e5m2` straight from `f64` and the integers, not
through `f32`, and they stop the program when a value does not fit an integer type.

## Decision

- Each conversion a program uses between `f32`, `f64`, `i32`, `i64`, `f16`, `bf16`, `f8e4m3` and `f8e5m2` gets one
  generated kernel, a thread per element in a grid-stride loop, launched when the tensor is on a GPU. On a CPU tensor
  the CPU's code runs as before. A tensor that is not contiguous is copied first. The kernels are named
  `nlsk_cast0`, `nlsk_cast1` and on, so a program's fused elementwise kernels keep their numbers.
- Into the narrow types from `f32`, std.gpu's existing encoders round once. From `f64`, the value is first rounded
  to `f32` with round-to-odd (`std.gpu.f32_odd`), which keeps enough bits that the second rounding gives the single
  rounding of the `f64`; `f32` has 24 bits and the narrow types at most 11, more than the two extra bits this needs.
  `i32` goes through `f64` exactly. `i64` is first rounded in integers to the type's bits plus one, with a sticky
  bit, so the `f64` holding it is exact and the same rule applies. NaN keeps its sign and becomes the CPU's NaN.
- Into the integers, the kernel checks the CPU's bounds, including `f32`'s strict lower bound for `i32`, and a value
  outside them or NaN stops the program with the CPU's message, `a value does not fit in i32 (or is not a number)`,
  and the line.
- A conversion to the type a tensor already has returns the tensor, as on the CPU, on any device.

## Consequences

- The results are the CPU's bit for bit. The tests check every pair of the eight types on the CPU path, with values
  chosen at the halfway points of each narrow type, at the integer bounds, NaN, infinities and subnormals, and check
  the cases where rounding through `f32` plainly would round twice.
- One kernel per conversion: a conversion is not yet folded into the elementwise expression around it, so
  `(x * 2.0).bf16()` is two launches. Folding it in is the next step for bf16 layers.
- Other element types (`i8`, `u8` and the rest) still convert only on the CPU and say so.
- Not run on a GPU yet; the kernels are checked on the CPU path and the launches with the fake driver.

_Edited on 14 December 2026: reworded to describe the operations in general terms, with no change to the decision._
