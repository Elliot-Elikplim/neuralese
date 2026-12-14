# 0043. The CPU matrix product: one block of C per thread, matrix-vector paths, A packed once per slice

Date: 2026-12-14. Status: accepted.

## Context

`a @ b` on f32 and f64 CPU tensors runs the packed, register-blocked product in `nls_tensor.h` (decision 0008): A
and B packed per slice of K, a 14 x 32 (f32) or 14 x 16 (f64) block of C kept in AVX-512 registers, with AVX2 and
portable kernels picked at run time. On 13 December 2026 the owner asked for it to match OpenBLAS at every size, not
only on large square products. Measured against NumPy with OpenBLAS on the 4-thread Xeon used for docs/performance.md,
it was 1.1 to 1.7 times slower on large products, 3 to 4.6 times slower on small and skinny ones (64 x 64 x 64,
17 x 1000 x 513), and 2 to 6 times slower when one side was a vector.

Three causes, found by timing each step:

1. The pool was dispatched several times per product (packing B, packing A, the tiles, for every slice of K and
   every block of columns), and small products spent most of their time waiting on those barriers.
2. A was packed again for every 1 MB block of columns of B: at 2048 x 2048 x 2048 on one thread packing A took 16
   percent of the time, while the tiles ran at about the CPU's peak.
3. A product with one row or one column went through packing into 14-row strips, so 13 of 14 rows were padding.

## Decision

- **Matrix-vector paths.** When M or N is 1 and the matrix has contiguous rows, the product is a set of dot products
  (4 rows at a time) or of scaled row additions (columns in L1-sized blocks), with AVX-512 or AVX2 and FMA, else
  portable vectors. They use the pool from 2^17 multiply-adds, since a product limited by memory gains from every
  core's cache much earlier than a packed one; the scaled additions are split in groups of 64 columns, so only the
  last part has a short tail.
- **One block of C per thread.** A product big enough for the pool (2^21 multiply-adds, as before) is cut into one
  block of whole tiles per thread, pr x pc of them, and each thread computes its block alone with its own packing:
  one dispatch per product and no barriers. pr and pc are chosen so the busiest part has the least work, counting a
  packed element as 8 multiply-adds, since parts repack what they share.
- **A packed once per slice of K.** Within one thread, for each slice of K, A is packed a block of rows at a time
  (up to 4 MB), then B a block of columns at a time (about 1 MB, which stays in the core's L2 cache), and every strip
  of A in the block runs across it. A whole 14-row strip is packed reading the 14 rows together and writing in order.
- **A shorter slice of K for f64.** 192 instead of 384, so a strip of A (14 x 192 doubles) fits in L1 beside the
  strip of B being read, as the f32 strip does at 384. About 5 percent at 1024 x 1024 x 1024 on one thread.
- **Kept packing buffers.** Each thread keeps its two packing buffers (up to 16 MB each) between products, so small
  and repeated products do not allocate and touch new pages each time, and frees them when the thread ends.

Every element of C is still the sum of its products in the same order: slices of K in order, and within a slice the
kernel's order. How the product is cut across threads, and whether a block of C is computed alone or as part of a
bigger product, does not change any result (`tests/cases/compiler/matvec.nlt` checks blocks of rows and columns
against the whole product, bit for bit). The matrix-vector paths add in their own order, which depends on the
vector width the CPU has, as the packed kernels already did.

## Results

`x @ y` against NumPy 2 with OpenBLAS 0.3.34, both using the 4 threads, f32 and f64, middle of 3 runs; time with
Neuralese divided by time with NumPy (under 1 is faster), before and after this change:

| m x n x k | f32 before | f32 after | f64 before | f64 after |
|---|---|---|---|---|
| 64 x 64 x 64 | 4.14 | 1.06 | 3.21 | 1.09 |
| 128 x 128 x 128 | 3.10 | 0.56 | 2.79 | 0.46 |
| 300 x 300 x 300 | 1.34 | 0.71 | 1.10 | 0.82 |
| 1024 x 1024 x 1024 | 1.14 | 0.98 | 1.27 | 1.05 |
| 2048 x 2048 x 2048 | 1.10 | 1.03 to 1.13 | 1.22 | 1.04 |
| 4096 x 4096 x 4096 | 1.29 | 1.09 | 1.28 | 1.09 |
| 256 x 8192 x 256 | 1.43 | 0.89 | 1.73 | 1.07 |
| 1 x 4096 x 4096 | 2.09 | 0.89 | 4.57 | 0.95 |
| 4096 x 1 x 4096 | 6.03 | 1.00 | 4.18 | 0.97 |
| 17 x 1000 x 513 | 3.76 | 0.77 | 4.64 | 0.95 |
| 1000 x 17 x 513 | 2.49 | 1.19 | 1.37 | 1.02 |

On one thread the f32 product now matches OpenBLAS at 2048 (102 to 108 ms against 103) and is 3 percent behind at
4096. Still behind: 1000 x 17 x 513 in f32 (17 columns fill 17 of a tile's 32), 2048 x 2048 x 64 in f64 (1.3,
limited by writing 32 MB of C), and the largest products by about 5 to 10 percent on 4 threads. The machine is a
shared virtual one, so single runs vary by up to 10 percent.

## Consequences

- Small and skinny products no longer wait on the pool, so a model's many small products (per-group mixes,
  a batch of one at inference) run at the library's speed on the CPU.
- A product's parts repack what they share: up to pr copies of B and pc copies of A. The cost model keeps that
  small; for very large products shared packing could still win a few percent.
- The kernel C back end's `nls_sgemm` (`runtime/nls_gemm.c`) is separate and unchanged.

_Edited on 14 December 2026: reworded to describe the operations in general terms, with no change to the decision._
