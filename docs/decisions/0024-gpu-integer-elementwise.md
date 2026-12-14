# 0024. Integer tensors and op= in elementwise GPU work

Date: 2026-12-13. Status: accepted.

## Context

Decision 0017 made each expression of elementwise operations on `f32` and `f64` tensors one kernel, and decision
0021 added `tanh`, `sin`, `cos` and `pow`. Two things still stopped a program that kept its tensors on a GPU:
`i32` and `i64` tensors (token ids, positions, counts and masks in a training data path), and `x += y` and the other
`op=` forms, which the CPU code does as `x = x + y` through its own operation, one that refuses GPU tensors.

Integer operations have checks floats do not: the CPU stops the program on overflow (`integer overflow in tensor
+`), on division by zero (`division by zero in a tensor`), on unary `-` or `abs` of the smallest value (`integer
overflow in a tensor`), and when a number does not fit in an `i32` tensor. Kernels already check integer overflow
and division by zero (decision 0014), but with kernel messages: `integer overflow in + (in kernel k)`.

## Decision

- Fused expressions take `i32` and `i64` tensors for `+ - * /`, unary `-`, `abs`, `relu`, `maximum`, `minimum` and
  `clamp`, the elementwise operations the CPU has for integers. `/` truncates toward zero, as on the CPU. The kernel
  gets the numbers in the expression as `i32` or `i64` parameters; they reach the runtime as 64-bit integers, not
  through `double`, so every `i64` value is exact.
- The kernels `fuse.nls` makes are marked (`kir.KFunc.tensor_msgs`), and their integer checks fail with the CPU's
  messages at the operation's line: the PTX emitter's check sites and the CPU path of kernels (`nls_kt*` in
  `nls_kcpu.h`) both use them, so a program stops with the same words wherever its tensors are.
- The checks that do not depend on the values run on the CPU before the launch, as for shapes: a number that does not
  fit in an `i32` tensor, `clamp`'s bounds that do not fit, `clamp` with `lo > hi`.
- `target op= value` on a tensor, for `+ - * /`, is one kernel with `value`'s operations: `w -= g * lr + w * wd`
  reads `w` and `g` once and writes once. As on the CPU it makes a new tensor and puts it in `target`, so another
  name for the old tensor keeps the old values, and `value`'s operands are evaluated before `target` is read. Any
  target works: a name, a field, a list element.

## Consequences

- A program whose integer tensors live on a GPU no longer has to bring them back for arithmetic, and optimizer
  steps written with `-=` are one kernel per parameter.
- When both a division by zero and an overflow happen in one expression, the CPU reports the division (it checks all
  elements for each operation in turn) and the GPU reports whichever check a thread fails first. Both stop the
  program; only the message can differ.
- A fused operand on the CPU that is a view starting past the beginning of its storage (a contiguous slice) is now
  copied before the kernel reads it; before, the kernel path refused it.
- Integer remainder `%`, shifts and bit operations on tensors, and `bf16`, are not fused yet.

_Edited on 14 December 2026: reworded to describe the operations in general terms, with no change to the decision._
