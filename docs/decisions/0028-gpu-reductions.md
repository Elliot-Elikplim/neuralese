# 0028. sum, mean, max and min on the GPU

Date: 2026-12-13. Status: accepted.

## Context

Decisions 0017, 0021 and 0024 put elementwise work on GPU tensors, one kernel per expression. Reductions still
stopped a program that kept its tensors on a GPU: `t.sum()`, `t.mean(1)`, `t.max(-1, true)` and `t.min(0)` refused a
GPU tensor and asked for `.to("cpu")`. Training needs them on the GPU on every step: RMSNorm's mean of squares, the
softmax's row maximum and row sum, the loss's mean, and gradient norms for clipping.

A reduction is usually the end of an elementwise expression: `(x * x).mean(-1, true)`, `(e - m).exp().sum(1)`.
Running the expression and then the reduction writes the whole intermediate tensor to memory and reads it back.

The CPU's rules, which the GPU must keep: `sum` and `mean` of an `f32` run along the innermost axis add in `f64`;
along an outer axis the CPU adds whole `f32` slices in `f32`; integer sums add in `i64`, stop the program on
overflow (`integer overflow in tensor sum`, or `integer overflow in tensor +` along an outer axis), and an `i32`
result that does not fit stops it too (`2147483648 does not fit in an i32`); `max` and `min` return NaN when any
element is NaN; `max` and `min` of nothing stop the program (`max of an empty tensor`, `min over an axis of size 0`),
`sum` of nothing is 0 and `mean` of nothing is NaN; a whole-tensor reduction is a number (`f64` for float tensors,
`int` for integer ones), and along an axis it is a tensor of the same element type, with a size-1 axis there when
`keep` is true.

## Decision

- `sum`, `mean`, `max` and `min` of `f32`, `f64`, `i32` and `i64` tensors, over every element or along one axis
  with `keep`, run on the GPU. The compiler makes each reduction, together with the elementwise expression it is
  called on, one kernel (`fuse.reduce_kernel`): `(x * y).sum(1)` reads `x` and `y` once and writes one number per
  row; the product is never stored.
- Floats add in `f64` and integers in `i64`, whatever the element type, and the result is rounded to the element
  type once at the end. Integer sums check every addition for overflow and an `i32` result for fitting, with the
  CPU's messages at the reduction's line. Shape, axis and empty-tensor errors are found on the CPU before the
  launch, with the CPU's messages.
- Two shapes of kernel. When every operand reads the reduced elements in order (the reduced axes are the innermost
  ones, or broadcast), a block of 256 threads works on each output: each thread combines a strided share of the run,
  then the block combines its 256 values in shared memory over 8 barrier steps. Otherwise, as for `sum(0)` of an
  `[n, 3]` tensor, a thread works on each output and walks its run, so neighbouring threads read neighbouring
  elements.
- A few outputs over long runs would leave most of the GPU idle, so the run is split into parts (up to about 512
  blocks, parts of at least 4096 elements; up to 65536 threads with parts of at least 256 in the other shape). Each
  part is stored and a second launch of the same kernel combines them in order. There are no atomic operations, so
  the result is the same bits on every run and every GPU.
- The kernel walks at most 3 runs of kept axes and 3 of reduced axes, after joining neighbouring axes that are laid
  out one after the other in every operand. Views on the CPU are copied first, as for elementwise work, so only
  broadcasting can leave more. Then each broadcast operand is first copied to a contiguous tensor of the full shape
  (std.gpu's `expand_b32` and `expand_b64`, which copy 4- or 8-byte words through the operand's strides), and the
  copies always join into few enough runs. This costs one copy of each such operand and only happens for shapes of
  four or more axes with broadcasting in between.
- Kernels built by the compiler can stop the program with a message of their own: the kernel IR has a new
  statement, `KFail(message, numbers, line)`, used for the overflow check. Kernels written in the language cannot use
  it.
- As for elementwise work, `NLS_FUSE_CPU=1` runs the generated kernels on CPU tensors, so the tests run them for real
  without a GPU.

## Consequences

- Normalization, softmax, losses and norms keep their tensors on the GPU, and each costs one pass over its input.
- Results differ from the CPU's in two ways, both from the order of additions. A float sum along an inner axis may
  differ in the last bit or so of `f64`. An `f32` sum along an outer axis is the `f64` sum rounded once, which is
  closer to the exact sum than the CPU's `f32` additions; on long axes the two can differ in the fourth significant
  digit.
- Integer overflow is checked on the running sum, whose order differs, so a sum whose total fits but whose partial
  sums overflow in one order and not the other (`[max, 1, -1]`) can stop on one side and not the other. Along an
  outer axis the GPU says `integer overflow in tensor sum` where the CPU says `integer overflow in tensor +`.
- A whole-tensor reduction waits for the GPU to read back its number, so it cannot be recorded in a CUDA graph; along
  an axis it can.
- Not run on a GPU yet (there is none here and NVIDIA's assembler is not installed); the PTX is checked as text.
- Not on the GPU yet: `argmax` and `argmin`, products, variance, cumulative sums (scans), and `f16` and `bf16`
  tensors.

_Edited on 14 December 2026: reworded to describe the operations in general terms, with no change to the decision._
