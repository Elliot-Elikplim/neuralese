# 0025. Kernel programs on the GPU through plans

Date: 2026-12-14. Status: accepted.

## Context

A training step can be a tensor kernel program (docs/reference/kernels.md). Its only fast back end was the C one:
`compiler/kc.nls` inlines the words, works out every shape, writes out the gradients, fuses elementwise chains and
writes one C file, which std.kernels builds and runs on the CPU. The owner wants the same program to train on their
own GPU, with no Python and no PyTorch, and the code ready before they run it there.

The GPU side already had what a runtime needs: `@kernel` functions compiled to PTX by `nlsc` and launched through
the driver (decision 0012), std.gpu's matrix product (cuBLAS when it is found, our own kernel otherwise) and
std.dist's collectives on GPU tensors (NCCL or our own transports). Two ways to put a kernel program on top of that:

1. Write the program out as Neuralese with `@kernel` functions, one per fused loop, and compile that to PTX: as fast
   as the C (the same fusion), but a new code generator, a PTX build for every program and every shape, and many
   kernels to check one by one.
2. Write the program out as data, after the compiler's passes (inlined, shapes known, gradients written), and run it
   with a library that has a few general kernels: one per kind of operation, taking shapes and strides as arguments.
   Not fused, so each operation reads and writes memory, but a small library, one PTX build, and every operation
   comparable with the C one for one.

## Decision

The second, now; the first can come later behind the same interface, once there are numbers from a real GPU.

- **`neuralese plan kernel.nls -o plan.json`** (`kc.plan` in `compiler/kc.nls`) writes the program as std.kplan
  runs it: inputs and outputs with names, shapes and buffer numbers; the shape of every buffer; and the body, one
  entry per operation (`op`, destination, operands as buffer numbers or `{"n": number}`, axis, permutation), with
  copies and loops (count, counter, carried buffers, final buffers, body) as the C back end has them after its
  passes and before fusion.
- **std.kplan** (`lib/std/kplan.nls`) loads a plan for a device (`"cpu"` or `"cuda:N"`) and a std.dist group, makes
  the buffers and the tables of shapes and strides on the device once, and runs the body. Its kernels: one for every
  elementwise operation, with broadcasting, also used for copies, fills, reshapes and transposes; one for sums and
  maxima along an axis (adding in the C's order); one for scans; one for gathers; two for the FP8 round trip (the
  largest magnitude, then the rounding). Matrix products are `Tensor.matmul`; `all_to_all`, `all_reduce_sum` and
  `sum_values` are std.dist's, with the blocks of an `all_to_all` along an inner axis reordered by the elementwise
  kernel before and after. Loop counts are read back from the device, the one wait per loop.
- **The same plan runs on the CPU**: launches on CPU tensors run the kernels on the CPU with the GPU's rules, so the
  GPU path is tested on every machine, and checked against the C back end.
- **Errors as the C gives them**, as messages: a negative loop count; a gather index out of range (recorded by the
  kernel, reported when the run ends); an `all_to_all` axis that does not divide by the number of ranks (when the
  plan loads); a missing input or one whose shape does not broadcast to the program's.

## Consequences

- Results are the C back end's operation for operation, except that `exp`, `log`, `tanh`, `sin` and `cos` are
  std.gpu's and products may add in another order: about one unit in the last place. `tests/cases/kplan/ops.nlt`
  runs a program with every kind of operation through std.kplan on the CPU and compares each output with the C build
  (written by `tests/kplan/make_cases.py`): equal bit for bit where no such function or product is involved,
  within 2e-6 otherwise. `tests/collectives/test_kplan_dist.py` runs the collectives on two and four ranks against
  NumPy, and on stand-ins for the driver and NCCL.
- Not fused, so a step does more memory traffic than the C: each elementwise operation is a pass over its tensors.
  Fusing (the first way above, or fused entries in the plan) is the next step for speed, measured on a real GPU.
- Nothing here has run on a real GPU yet: the stand-in driver runs no PTX. The owner's GPU is the first check.
- Plans are one more output of `kc.nls`, so a change to its passes shows in both back ends.

While making these tests, opening the first file with std.io was found to replace std.dist's exit hook, so a run
that wrote files left its shared memory in `/dev/shm`. `nls_sys.h` now keeps the hook
that was there and runs it after flushing files (`tests/collectives/test_dist.py`, `test_files_written_with_dist`).

_Edited on 14 December 2026: reworded to describe the operations in general terms, with no change to the decision._
