# 0030. Tensor-core matrix fragments in kernels

Date: 2026-12-14. Status: accepted.

## Context

Decision 0016 planned our own matrix product on tensor cores for training in bf16, with FP8 later for the
head. Decision 0035 put the types into kernels. What was missing is the warp-wide multiply itself: tensor cores work
on small matrices spread over the 32 threads of a warp, and a kernel needs a way to load such pieces from shared
memory, multiply them and store the result, with the language's checks around each step. Decision 0016 sketched the
functions; this records what was built and how it is checked.

## Decision

- Six kernel functions, as decision 0016 sketched them, with one addition, `frag_bt`:
  - `frag_a(sa, row, col, ld)`: a 16 x 16 piece of a shared `f16` or `bf16` array (16 x 32 for `f8e4m3` and
    `f8e5m2`), row-major with `ld` elements per row, starting at element `row * ld + col`.
  - `frag_b(sb, row, col, ld)`: a 16 x 8 piece of b, row-major (`f16` and `bf16`).
  - `frag_bt(sb, row, col, ld)`: the same piece of b kept transposed, each of its 8 columns' 16 (or 32) values
    together. FP8 needs it, since `ldmatrix` cannot transpose bytes; it also serves weights already stored as
    `[out, in]`, as a vocabulary head's weight often is.
  - `frag_zero()`, `mma(a, b, acc)`, which is `acc + a @ b` with `f32` accumulators, and
    `frag_store(c, acc, row, col, ld)` into an `f32` or narrow tensor or shared array, rounding as `c[i] = v` does.
  `mma` takes `f16` by `f16`, `bf16` by `bf16`, or FP8 by FP8 (`e4m3` and `e5m2` may be mixed).
- Fragments are a new kind of local. They are made by those calls and used only by `mma` and `frag_store`: they
  cannot be passed to `@device` functions, compared, indexed, or assigned with `+=`.
- **The whole warp together.** The checker refuses any of these calls under an `if`, `while` or `for` whose condition
  or bounds can differ between the threads of a warp (they depend on `thread_id`, `global_id`, a tensor element, or a
  value worked out from one of them), in a loop that a `break` or `continue` under such a condition can make threads
  leave at different times, after a `return` that only some threads may have taken, and in `@device` functions. A
  value's dependence is tracked through `let` and assignment, and loops are checked again until it stops spreading.
  The message names the condition and its line.
- **Whole warps per block.** A launch of a kernel that uses fragments stops the program unless its block is a whole
  number of warps.
- **Run-time checks.** Each thread checks the row it gives `ldmatrix`: the 16 bytes lie inside the shared array and
  start on 16 bytes (shared arrays of these types start on 16 bytes, decision 0035). A thread whose row fails records
  the failure with the usual message, and the rest of its warp leaves too (`vote.sync`), since `ldmatrix` needs every
  thread. `frag_store` checks each of a thread's four indices as `c[i] = v` does.
- **PTX.** `ldmatrix.sync.aligned.m8n8` (`.x4` for a, `.x2.trans` for `frag_b`, `.x2` for `frag_bt`, on bytes for
  FP8), then `mma.sync.aligned.m16n8k16.row.col.f32` with `.f16` or `.bf16`, or `m16n8k32` with `.e4m3` and
  `.e5m2`. A kernel that uses fragments is compiled for `sm_80` (PTX 7.0), or for `sm_89` (PTX 8.4) with FP8;
  others keep `sm_52`, so they still run on any GPU the driver supports. Launching such a kernel on an older GPU
  stops with the capability it needs and the one the GPU has. (Decision 0031 gives each target a module of its own;
  at first the whole program was compiled for the newest target its kernels needed.)
- **The CPU path.** Each thread loads the whole pieces it needs from the shared arrays, with the same checks and
  messages, and works out its own four accumulators (rows g and g + 8, columns 2t and 2t + 1 for lane 4g + t, as on
  the GPU) as exact products added in k order with `fma`. This is the one kernel operation whose GPU result is not
  bit for bit the CPU's (decision 0016): NVIDIA does not state the order or rounding of a tensor core's sums. Every
  element is within k units of `f32` rounding of the sum of the products' sizes, which the tests check.

## Consequences

- A kernel can now multiply bf16, f16 and FP8 matrices on tensor cores. The tests run tiled products of every
  supported type pair on the CPU path: exact on small integers (into `f32` and rounded to `bf16`), and within the
  bound above on random values. The next steps are decision 0016's FP8 matrix product and the fused products for
  transformer layers, built from these functions in Neuralese.
- Not run on a GPU yet. The PTX is checked as text and the fake driver checks launches and the capability message,
  as for the GPU kernel decisions before it. `ldmatrix` and `mma.sync` need a real sm_80 or later GPU to confirm.
- The loads use `ldmatrix`, which needs a whole warp of threads per row set. Hopper's `wgmma` and Blackwell's
  `tcgen05`, which work on larger tiles from shared memory directly, come later as separate operations.

_Edited on 14 December 2026: reworded to describe the operations in general terms, with no change to the decision._
