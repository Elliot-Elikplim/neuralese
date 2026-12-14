# 0017. Elementwise work on GPU tensors, one generated kernel per expression

Date: 2026-12-13. Status: accepted.

## Context

Until now a tensor on a GPU could be moved, reshaped, multiplied by a matrix and given to kernels a program writes.
`x + y`, `x.relu()` and the other elementwise operations stopped the program with "runs on the CPU for now".
Decision 0012 put "elementwise (with fusion)" first among the tensor operations to bring to the GPU, and the owner
agreed on 13 December 2026 to do it next, after the matrix product (decision 0016).

Elementwise work is limited by memory, not arithmetic. `(x * y + 1.0).relu()` done one operation at a time reads and
writes the whole tensor three times; done as one kernel it reads x and y once and writes the result once, about a
third of the traffic. Training steps are full of such chains: residual adds, the SwiGLU gate, RMSNorm's scale,
clamps. So the first GPU version should fuse from the start, not add fusion later.

## Decision

### What becomes a kernel

- In a program that uses the GPU (it has kernels or calls `.to(...)`), the compiler finds every expression made of
  elementwise operations on `f32` or `f64` tensors and makes it one kernel: `+ - * /`, unary `-`, `abs`, `relu`,
  `sqrt`, `exp`, `log`, `sigmoid`, `maximum`, `minimum` and `clamp`, with numbers mixed in. The largest such
  expression is one kernel; its operands (variables, calls, anything else) are evaluated first, once each, in the
  order the CPU code evaluates them.
- Where the expression is evaluated, the program looks at its tensor operands. When one of them is on a GPU, the
  kernel computes the whole expression there. Otherwise the CPU does it one operation at a time, exactly as before,
  so programs on the CPU are unchanged. The kernel is not called for CPU tensors because the CPU's own operations
  are faster than kernels run on the CPU.
- Not in kernels yet: `tanh`, `sin`, `cos` and `pow` (they need device functions in `std.gpu`, as `exp` and `log`
  have; added by decision 0021), integer and low-precision types, in-place and compound assignment (`x += y`). On a
  GPU tensor they still stop the program with the old message.

### Same results as the CPU

- Each operation keeps its rounding: `a * b + c` is a multiply and an add, never an fma (decision 0012). `+ - * /`,
  `sqrt`, `abs`, `relu`, `maximum`, `minimum` and `clamp` give the same bits as the CPU, NaN included: `maximum`,
  `minimum` and `relu` pass a NaN through as the CPU does. `exp` and `log` are std.gpu's (within 1.1 ulps, decision
  0014) and `sigmoid` is `1 / (1 + exp(-x))` built on them, so those three can differ from the C library's in the
  last bit.
- Shapes broadcast as on the CPU. The runtime works out every intermediate shape before launching, so an expression
  that cannot broadcast stops with the CPU's message ("cannot multiply tensors of shapes [2, 3] and [3, 2]") and the
  line of the operation that fails. `clamp` with `lo > hi` stops as on the CPU.
- Operands on two GPUs, or on a GPU and the CPU, stop the program with a message that says how to move one.

### The kernel

- `compiler/fuse.nls` builds the kernel in the kernel IR, so it goes through the same PTX emitter and the same CPU
  path as every kernel (decisions 0012 and 0014). One thread works on elements `gid, gid + stride, ...`, a
  grid-stride loop, launched with 256 threads per block and at most 65,536 blocks.
- When every operand has the result's layout (same shape and contiguous, or a number), the kernel reads and writes
  four elements at a time: `ld.global.v4.f32` and `st.global.v4.f32`, or two `v2.f64` for `f64`, then a loop for the
  last up to three. Two new kernel IR statements, `KLoad4` and `KStore4`, carry those; the CPU path checks their
  index like any other.
- Otherwise each operand gets its strides on the result's axes, zero where it is broadcast. The runtime merges axes
  that are contiguous for every operand, as the CPU iterator does, and passes at most four; the kernel splits the
  element number into four indexes. A result needing more than four axes after merging stops with a message; that is
  rare (broadcasting would have to break up five axes) and can be lifted later.
- Operands on the CPU that are views are copied to contiguous tensors first, which only happens on the CPU path used
  for testing. Tensors on a GPU are always contiguous today.
- A kernel takes the result, up to 16 tensors and 16 numbers, the shape and the strides: up to 137 values, so the
  launch record now holds 160 (a tensor counts as two) and says so when a kernel takes more. An expression with more
  than 16 tensors, 16 numbers or 64 operations stays on the CPU path, which still stops on GPU tensors.

### Testing without a GPU

`NLS_FUSE_CPU=1` makes a program take the kernel path for CPU tensors too, so the generated kernels run for real on
the CPU path and tests compare them with the CPU's own operations. The fake driver checks the launch on a GPU tensor,
and the PTX is checked as text. `bench/elementwise/run.py` times four model expressions on a real GPU and reports the
memory bandwidth they reach.

## Consequences

- Elementwise training code (`std.nn`, autograd's rules) can now keep tensors on the GPU between kernels and matrix
  products instead of copying them back.
- Every program that uses the GPU gets one kernel per elementwise expression in its PTX, even when it only ever
  passes CPU tensors through them. They cost load time, not run time.
- Next: `tanh`, `sin`, `cos` and `pow` as device functions (done, decision 0021); integer types and `op=` (done,
  decision 0024); `f16` and `bf16` with the
  matrix product's tensor-core work; reductions (`sum`, `mean`, `max`, `min`) on the GPU (done, decision 0028); and
  in-place forms, which can
  write the result over an operand.

_Edited on 14 December 2026: reworded to describe the operations in general terms, with no change to the decision._
