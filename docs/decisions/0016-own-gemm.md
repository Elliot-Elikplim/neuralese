# 0016. Our own matrix product on the GPU, measured against cuBLAS

Date: 2026-12-13. Status: accepted.

## Context

Decision 0012 put GPU matrix products on NVIDIA's libraries: cuBLAS for f32 and f64, then cuBLASLt for f16, bf16,
int8 and FP8 with the bias and activation fused in. Neuralese's own kernel in `std.gpu` was only for machines without
cuBLAS, one thread per element of the result. Item 5 of the GPU plan (docs/STATUS.md) was "FP8 through cuBLASLt".

On 13 December 2026 the owner changed that: Neuralese builds its own matrix product and aims to match and beat
cuBLAS, instead of relying on cuBLAS and cuBLASLt. That fits the rest of the plan. Neuralese is meant to be vendor
neutral, and NVIDIA's libraries are NVIDIA's only. Decision 0012 already listed "replacing NVIDIA's libraries with
Neuralese kernels" for later.

A training step's products are its projections, feed-forward layers and vocabulary head, each run again with
transposed operands in the backward pass. Models that split their width across GPUs or groups run them batched,
with a small k and a very large m, unlike the square products libraries are usually tuned for.

## Decision

### Our kernels are the target, cuBLAS is the baseline

- The kernels are written in Neuralese, in `std.gpu`, and compiled by the same PTX emitter as every other kernel. No
  CUDA C, no NVRTC, no CUTLASS: those are NVIDIA's only and need NVIDIA's compilers.
- cuBLAS stays, and cuBLASLt can come, as the baseline in `bench/gemm/run.py` and as a library a program can use.
- `t.matmul` keeps using cuBLAS where it is found, for now. Our kernels become the default for a dtype and a size
  class only once `bench/gemm/run.py` shows them at least as fast on a real GPU, with the numbers and the GPU's name
  in docs/performance.md. `NLS_CUBLAS=off` runs ours everywhere, as before.
- `gpu.matmul_f32` and `gpu.matmul_f64` are public, so tests and benchmarks can launch them directly, on GPU
  tensors or, through the CPU path of decision 0014, on CPU tensors. The runtime launches them with 16 x 16 threads
  per block and one block per 64 x 64 tile of the result. Blocks loop over tiles and batches by the grid's size, so a
  smaller grid also works.

### fma in kernels

`fma(a, b, c)` is `a * b + c` rounded once: PTX `fma.rn`, C `fma` and `fmaf` on the CPU path, for `f32` and `f64`.
Decision 0012 said a fused multiply-add would be an explicit function, and this is it. Written out, `a * b + c` is
still two roundings, and the compiler never fuses on its own. So GPU and CPU still give the same bits, which is what
lets the tests check the kernel exactly. `fma` of an `f32` and an `f64` is an error naming both types, like the
other operators.

### Step 1, this change: a tiled kernel without tensor cores (f32, f64)

A block of 256 threads works out a 64 x 64 tile of c, each thread a 4 x 4 piece of it: rows `ty`, `ty + 16`,
`ty + 32` and `ty + 48`, and columns likewise from `tx`. Along k it steps 16 at a time:

1. Its threads copy a 64 x 16 piece of a and a 16 x 64 piece of b into shared memory, 4 values each, with
   neighbouring threads reading neighbouring addresses.
2. They wait at a barrier, do 16 fma's per k from 8 shared reads, and wait again.

a's piece is stored with k outermost and rows 65 apart, so the 16 threads writing one k column hit 16 different
banks. Reads are broadcasts: within a warp, a's and b's tiles are read at 2 and 16 addresses. Past the edges of a
and b the tiles hold 0, so a ragged edge needs no second code path. An element of c gets an infinity or NaN only
from its own row of a and column of b.

Every element of c is the fma of its k products in order, starting from 0. The result therefore does not depend on
the tile shape or on how many blocks run. `tests/gpu/test_gemm.py` checks the kernel bit for bit against that sum,
worked out in Python: on ragged shapes, with batches on one side or both, and on a grid too small for the shape.

### Steps that follow, in order

2. **Tensor cores for f16 and bf16, f32 accumulate.** Training runs in bf16, and these are the cores that matter.
   - The kernel language gets `f16` and `bf16` values (tensors of them exist on the host already, decision 0008),
     and a warp-level matrix multiply-accumulate on fragments: PTX `mma.sync.aligned.m16n8k16` (sm_80 and later),
     with `ldmatrix` to load fragments from shared memory.
   - Asynchronous copies (`cp.async`) let the next k step load while this one multiplies.
   - This adds kernel types and warp-wide operations, which the language does not have yet. The design is below,
     under "Design for steps 2 and 3".
3. **FP8 (E4M3 and E5M2), f32 accumulate.** `mma.sync` with `.e4m3` and `.e5m2` inputs runs on sm_89 and later: Ada,
   Hopper and Blackwell, including the RTX 5060 Laptop GPU that decision 0012 was checked on.
   - Scales are per tensor, from the absolute maximum, as tensorwise FP8 training does.
   - This replaces 0012's "FP8 through cuBLASLt" and STATUS blocker 5.
   - Hopper's `wgmma` and Blackwell's `tcgen05` instructions come after it, as separate kernels for those GPUs.
4. **Tuning, for the shapes general programs run.** The kernels are for any program on any NVIDIA
   GPU, so a change is judged on square, ragged, tall, wide, small-k, large-k, batched and matrix-vector products
   together (`bench/gemm/run.py`'s general set), with a transformer layer's shapes as one set among them. This means:
   - several tile shapes chosen by size class (small k and large m want tall tiles);
   - split-k where m and n leave the GPU idle;
   - the bias, activation and FP8 scales applied as c is written, which is what cuBLASLt's "epilogues" do;
   - dropping the index checks the compiler can prove.

   Kernels keep the language's checks, an index check per tensor and shared access (decision 0012). In a GEMM's
   inner loop they cost more than elsewhere. Proving them away is a compiler optimisation. It is not a change to the
   rules, so a kernel never silently loses a check it needs.

   **Built: value ranges in the PTX emitter.** `compiler/ptx.nls` keeps a range for every integer expression it can
   bound: literals; `thread_id` (0 to 1023), `block_dim`, `block_id`, `grid_dim` and `global_id` from CUDA's limits;
   a `let` that is never assigned again; a `for` counter (from its start to its end minus one); and `+ - * / % & >>`,
   casts, `abs`, `min` and `max` of bounded values. A check is left out only where the range proves it can never
   fail: an add, subtract, multiply or negation that stays inside its type, a division or remainder by a value that is
   never 0 or -1, a shift count inside the width, a cast that fits, and an index into a `Shared` array (whose size is
   known when the kernel is compiled) that stays inside it. Anything the ranges cannot bound keeps its check, and
   tensor indexes always do, since a tensor's length is known only when the kernel runs.

   std.gpu's matmul kernels write `thread_id(0) & 15`: the runtime always launches them as 16 x 16 blocks, so the
   mask changes nothing and proves every tile index in range. Their inner loop (8 shared loads and 16 fma per k)
   now has no checks; the loads of a and b from global memory keep theirs.

   **Built: two tile sizes for f32.** `matmul_f32_t128` works in 128 x 128 tiles of c with the same 16 x 16 threads,
   each working out 8 x 8 values (rows ty + 16 i, columns tx + 16 j) and stepping k by 8: 16 shared reads for 64
   multiply-adds, against 8 for 16 in the 64 x 64 kernel. It needs 124 registers a thread on sm_120, so two blocks fit
   on a multiprocessor. The runtime takes it when there are at least two of its tiles for each multiprocessor
   (asked of the driver once per GPU) and they cover at most 1/8 more of c than 64 x 64 tiles would, and the 64 x 64
   kernel otherwise: its four times as many blocks keep the GPU busy on smaller products, and a side of 64 in
   128-wide tiles would work out twice what it needs (65536 x 1024 x 64 took 15.1 ms in big tiles, 11.1 in small). Each element of c is the fma of its products in k order in both, so the choice
   never changes a result. f64 keeps one size for now: consumer GPUs run f64 at a small fraction of f32's rate, so
   its tiles matter less.

### Design for steps 2 and 3 (not built yet)

**Narrow types in kernels.**

- Tensor parameters and shared arrays may be `f16`, `bf16`, `f8e4m3` or `f8e5m2`.
- Reading an element gives an `f32`; every value of these types fits exactly.
- Writing one takes an `f32` and rounds to nearest even, with the host's rules from decision 0008's table: past
  the largest value, `f16`, `bf16` and `f8e5m2` become infinity and `f8e4m3` becomes NaN.
- The conversions are `@device` functions in `std.gpu`, written in Neuralese as `exp` and `log` are, so the GPU and
  the CPU agree bit for bit.
- There is no arithmetic in the narrow types: values are `f32` once read.

**Matrix fragments, warp-wide.** Tensor cores multiply small matrices spread over the 32 threads of a warp. In
kernels:

```
let fa = frag_a(ta, row, k, ld)    # 16 x 16 of a shared bf16 or f16 array, row-major, ld elements per row (16 x 32 for FP8)
let fb = frag_b(tb, k, col, ld)    # 16 x 8 of b, row-major; for FP8, 32 x 8 with b stored transposed (k contiguous)
var acc = frag_zero()              # 16 x 8 accumulators in f32
acc = mma(fa, fb, acc)             # acc + fa @ fb
frag_store(c, acc, row, col, ld)   # into a tensor or shared array, each element index-checked
```

- Fragments are a new kind of kernel value. They cannot be passed to `@device` functions, compared or indexed.
- Vocabulary head weights are usually stored transposed (`[vocab, d]`, with the product using the transpose).
- The compiler checks that every warp-wide call is reached by the whole warp together. It may not sit under an `if`
  or a loop whose condition depends on `thread_id` or `global_id`, or on a value worked out from them, and the error
  names that condition.
- A kernel that uses them must be launched with a whole number of warps per block; otherwise the launch stops the
  program with a message.
- `frag_a` and `frag_b` check at run time that the piece lies inside its shared array and that each row starts on
  16 bytes, which the hardware needs.
- PTX: `ldmatrix.sync.aligned.m8n8` (`.x4` for a, `.x2.trans` for b), then `mma.sync.aligned.m16n8k16.row.col` for
  `f16` and `bf16` (sm_80 and later) and `m16n8k32` with `.e4m3` or `.e5m2` (sm_89 and later).
- Only kernels that use these get the newer PTX target, as decision 0012 already says for newer instructions.
  Launching one on an older GPU stops with the capability it needs.

**The one exception to "the same bits".** Tensor cores multiply exactly but do not round their sums the way a chain
of `fma` does. NVIDIA leaves the order and rounding of the accumulation unstated, and FP8 sums may truncate on some
GPUs. So `mma` is the one kernel operation whose GPU result is not bit for bit the CPU path's.

- On the CPU path each thread works out its own accumulator elements from the shared arrays, with exact products
  added in k order with `fma`.
- Tests compare against that within a stated bound instead of exactly.
- Everything around `mma` (loads, conversions, the epilogue) keeps the rule.

### Measuring

`python bench/gemm/run.py` builds `bench/gemm/gemm.nls` and runs each shape twice on the same GPU, with
cuBLAS and with `NLS_CUBLAS=off`. Both runs time `t.matmul` itself with GPU events, best of 5 rounds, so both pay
the same allocation of c. It prints milliseconds, TFLOP/s, ours as a percentage of cuBLAS, and how far apart the two
results' sums are. `--shapes general` (the default) runs the kinds of products general programs run, `--shapes
square` square sizes from 512 to 8192, `--shapes llm` one transformer layer's, and `--shapes all` every one. On a machine without a
GPU it says so and measures nothing.

## Consequences

- There are no speed numbers yet: the cloud machines this was written on have no GPU. Step 1 is checked for
  correctness only, on the CPU path and the stand-in driver. The next run on a GPU should record the table.
- Without tensor cores, f32 is the fair comparison for step 1: cuBLAS's `sgemm` does not use TF32 unless asked. bf16
  and FP8, where training time goes, need steps 2 and 3. Until then, cuBLAS stays the default where it is found.
- Steps 2 and 3 change the kernel language (new value types and a warp-wide operation). That is more work than
  calling cuBLASLt. In exchange, the same kernels can later be emitted for other vendors' GPUs.

## Rejected

- **FP8 through cuBLASLt (decision 0012).** It is quicker, but NVIDIA's only, and it would leave the hottest
  product of training in a library Neuralese cannot change or fuse into. It can still be added as a baseline.
- **CUTLASS or hand-written CUDA C.** Both need NVIDIA's C++ compiler at build time, and the result is NVIDIA's only.
- **Keeping the one-thread-per-element kernel as the fallback.** It reads every value of a and b from global memory
  once per element of c, and stays far from cuBLAS at any size.

_Edited on 14 December 2026: reworded to describe the operations in general terms, with no change to the decision._
