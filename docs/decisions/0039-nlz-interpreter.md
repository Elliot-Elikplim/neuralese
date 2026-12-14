# 0039. The NLZ reference interpreter in Neuralese

## Context

`neuralese run kernel.nls --interp` ran a kernel's NLZ program in the reference interpreter of the separate nlz
repository, written in Python with NumPy. It was the last command the Python launcher kept for itself: the command in
Neuralese printed that `--interp` needs the Python command. Since decisions 0034 and 0038 nothing else in using
Neuralese needs Python, and the owner wants nothing to depend on it.

## Decision

`compiler/nlzi.nls` is the reference interpreter, part of `nlsc`, and `neuralese run kernel.nls --interp` uses it:

- It walks the NLZ program one instruction at a time, keeping every value as a `Tensor<f32>`; a number in an
  instruction is a tensor with no axes. The arithmetic, `exp`, `log`, `tanh`, `sin`, `cos`, `relu`, `sqrt`, the
  reductions, `matmul`, `transpose` and `reshape` are the tensor runtime's own operations, with NumPy's broadcasting.
  `gt`, `where`, `scan`, `gather` and the FP8 rounding go element by element, the plain way. `bf16` converts to bf16
  and back; `fp8_e4m3` and `fp8_e5m2` follow the kernel reference (one scale per tensor, clamped, rounded to nearest
  even with subnormals). Words are called with their own names; `loop` copies the names it carries back out.
- Collectives run as a group of one rank, where each is a copy, as in the native backend. Several simulated ranks,
  as `tests/kernels/nlz64.py` has, are left for when a test needs them.
- Inputs and outputs are the native `run`'s: `name=file.npy` or `name=number`, and the outputs printed the same way
  or written with `-o DIR`. Shapes are whatever the inputs have; nothing is compiled.

It is checked two ways. `tests/cases/kernels/interp.nlt` runs example kernels (softmax, attention, a gated linear
recurrence and an MLP) on seeded inputs through both backends and requires them to agree to rtol 1e-3,
atol 1e-4, and it saves each interpreter output's shape, the sum of its absolute values and its largest value. On the
nine examples in `examples/kernels`, run by hand on random inputs, the largest difference from the native backend
was 3e-4 relative (a gradient of a small model, which adds in a different order); most agree exactly.

## Consequences

- No command of `neuralese` needs Python or NumPy any more. The Python launcher passes `--interp` on to `nlsc` too.
- The interpreter is not the nlz repository's Python program, so it is a second definition of NLZ version 0 rather
  than the same one. Where they could differ (the order of additions, the libm behind `exp`), results agree to
  rounding, as the kernel reference already says of its backends.
- The pytest tests that compare the native backend with the nlz repository (`tests/kernels/test_native.py`) still
  use that repository; moving them to cases against this interpreter is the test-runner agent's part.

_Edited on 14 December 2026: reworded to describe the operations in general terms, with no change to the decision._
