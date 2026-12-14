# 0031. Matrix products of f16, bf16 and FP8 GPU tensors on tensor cores

Date: 2026-12-14. Status: accepted.

## Context

Models train in bf16, and decision 0016 planned FP8 for the vocabulary head. Decision 0030 gave kernels the tensor-core fragments,
but `a.matmul(b)` on GPU tensors still took only `f32` and `f64`, so a bf16 model had to multiply `f32` copies. And
because a program's PTX was one module, compiled for the newest target any of its kernels needed, putting
tensor-core kernels into std.gpu, which every GPU program gets, would have held every program to compute capability
8.0.

## Decision

- **A module per target.** A program's kernels are compiled into one PTX module for each target they need: `sm_52`
  for plain kernels, `sm_80` for kernels with f16 or bf16 fragments and `sm_89` for FP8 ones. Each module is loaded
  on a device the first time one of its kernels is launched there. Check sites are numbered across the modules, and
  each module has its own error record, all read when the program waits for the GPU. A kernel whose module the GPU
  cannot run stops with `kernel K uses tensor cores, which need a GPU of compute capability 8.0 or later; GPU 0 is
  7.5`; the rest of the program runs. Starting a graph recording loads every module the GPU can run, since loading
  clears memory.
- **Four kernels in std.gpu**, `matmul_f16`, `matmul_bf16`, `matmul_f8e4m3` and `matmul_f8e5m2`, written in
  Neuralese from one template: 128 threads per block make a 64 x 64 tile of c, as 4 warps of 32 x 32, each 2 x 4
  tensor-core tiles of 16 x 8, with k in steps of 32. a's tile is kept with rows of 80 bytes (48 for FP8) and b's
  with rows of 144 bytes, transposed for FP8 since `ldmatrix` cannot transpose bytes; both are 16-byte aligned as
  `ldmatrix` needs and spread over the shared memory banks. Values past the edges are stored as 0, and c's tile goes
  through shared `f32`, so ragged edges need no second code path and each element is rounded once to c's type. Blocks
  loop over tiles and batches by the grid's size.
- **`a.matmul(b)`** on GPU tensors of those types launches them, with the CPU's rules for shapes and the GPU's rule
  for batches (decision 0016). The result has the operands' type, as on the CPU, which multiplies `f32` copies and
  rounds once. On an older GPU it stops with `a matrix product of bf16 tensors on the GPU uses tensor cores, which need
  compute capability 8.0 or later; cuda:0 is 7.5 (multiply .f32() copies there instead)`. It does not go through
  cuBLAS: these are the kernels decision 0016 means to make faster than cuBLAS.

## Consequences

- bf16 and FP8 models can multiply on the GPU in their own type. The sums are in `f32`, as on the CPU, but in another
  order, so results can differ from the CPU's in the last place of the type; on small whole numbers, whose sums are
  exact, they are equal, which the tests check for every type, for ragged shapes, batches and short grids, on the CPU
  path of the kernels. On random values they are checked against the exact sum to within half a unit of the type.
- Not run on a GPU yet, as for decision 0030. Speed is the next step: the tile shape is a starting point, and loading
  the next k step while the current one is multiplied (`cp.async`, double buffering) is the first known gain.
- FP8 here is plain: one type for a, b and c, no scales. An FP8 head needs per-tensor scales and an f32 or bf16
  result; those come with the fused products for transformer layers, built on the same template.
- Programs with tensor-core kernels of their own still run their other kernels on older GPUs.

_Edited on 14 December 2026: reworded to describe the operations in general terms, with no change to the decision._
