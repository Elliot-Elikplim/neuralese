# 0014. Kernel features for real models: shared arrays, barriers, device functions, exp and log, a CPU path

Date: 2026-12-13. Status: accepted.

## Context

Decision 0012 gave `@kernel` functions one thread's worth of code: arithmetic, tensor indexing, loops and a few maths
functions. That is enough for elementwise work and the matrix product, and not enough for the layers of a
transformer: RMSNorm and softmax add up a row across threads, and SwiGLU and softmax need `exp`. Step 1 of "Replacing the Python CUDA path" in decision 0012 turns
reductions and scans into kernels; they need memory that a block's threads share and a way to wait for each other.

The work also has to be checked without a GPU: the cloud machines that do most of the work have none, and the
stand-in driver (`tests/gpu/fake_cuda.c`) only runs two kernels written in C. A kernel that cannot be run cannot be
compared with a reference.

## Decision

### Shared arrays and barriers

```
let tile: Shared<f32> = shared(256)    # at the top of a kernel's body; f32, f64, i32 or i64
tile[thread_id(0)] = v
barrier()                              # every thread of the block waits here
```

- A shared array is declared with `let` at the top level of a kernel's body, with a length written as a number. A
  kernel's shared arrays hold at most 48 KiB in all, the amount every NVIDIA GPU since 2010 gives a block without
  asking. The compiler checks each of these and says what to write instead.
- It is used through its elements and `len(tile)`, with the same index check as a tensor: an index out of range stops
  the program and names the array.
- `barrier()` is a statement. Every thread of the block that has not ended waits at it. PTX: `bar.sync 0`; shared
  arrays are `.shared` variables of the kernel.

### Device functions

A function marked `@device` is called from kernels and from other `@device` functions, never from the host. It takes
and returns the kernel value types (`i32`, `i64`, `f32`, `f64`, `bool`; `int` and `float` mean `i64` and `f64`), may
not be generic, must return a value on every path, may not use `barrier()` or shared arrays, and may not call
itself, directly or through others (a GPU has a small stack and PTX gives no way to check it). In PTX it is a `.func`
called with `call.uni`. A failed check inside one ends the thread with the device function's name in the message:
`panic at line 3: division by zero (in device function div)`.

Libraries put kernel code in `@device` functions, so a fix in one place reaches every kernel.

### exp and log

`exp(x)` and `log(x)` in a kernel call `@device` functions in `std.gpu` (`exp_f32`, `log_f32`, `exp_f64`,
`log_f64`) for `f32` and `f64`. They are written in Neuralese, not taken from the GPU's fast approximate instructions,
so the result is the same on every vendor and on the CPU path:

- `exp`: Cody and Waite's reduction `x = k ln 2 + r` with `ln 2` split in two, a Taylor polynomial (degree 8 for
  f32, 13 for f64), and the scaling by `2^k` done in two halves so that results near the smallest and largest numbers
  are right.
- `log`: fdlibm's form, `log(1 + f) = f - (hfsq - s (hfsq + R))` with `s = f / (2 + f)`, on the mantissa, plus
  `k ln 2`. Subnormals are scaled up first. `log(0)` is `-inf`, `log(x < 0)` is NaN.
- The bit casts `f32_bits`, `f32_from_bits`, `f64_bits` and `f64_from_bits` work in kernels for this (PTX
  `mov.b32` and `mov.b64`).

Measured worst errors, against 40-digit references (`Decimal`) for f64 and the platform's double-precision library
for f32, over 45,000 inputs each that cover the whole range, subnormals included: `exp_f32` 1.01 ulps, `log_f32` 0.74
ulps, `exp_f64` 1.09 ulps, `log_f64` 0.76 ulps. `tests/gpu/test_kernel_features.py` checks a sample on every run.

### Kernels run on the CPU when their tensors are there

`k.launch(...)` with every tensor on the CPU runs the kernel on the CPU. Before this decision that was an error
("x is on the CPU, and kernel k runs on a GPU"). Mixing CPU and GPU tensors in one launch is still an error and
names both.

The compiler writes each kernel a second time as C (`compiler/kcpu.nls`), from the same checked kernel IR the PTX
comes from, with the same rules: integer checks with the GPU's messages, round to nearest, no fused multiply-add
(`#pragma STDC FP_CONTRACT OFF`), `exp` and `log` from the same `std.gpu` code. The runtime is
`src/neuralese/runtime/nls_kcpu.h`:

- A kernel without `barrier()` runs its threads one after another, block by block.
- A kernel with `barrier()` runs each block with one system thread per GPU thread (at most 1024), meeting at a
  barrier made of a mutex and a condition variable. A thread that has ended counts as arrived. Threads waiting at
  different `barrier()` lines stop the program, which a GPU would leave undefined. (Decision 0044 replaced the system
  threads with stacks that take turns on the launching thread; the rest holds.)
- A failed check stops the program at once with the message the GPU path reports.
- Shared arrays start at zero for each block. (On a GPU they start undefined; code must not read an element before
  writing it, and the CPU path does not catch that.)

This makes every kernel testable without a GPU, and gives a CPU fallback that follows the GPU's rules exactly. It
is not fast: it exists for checking, and for programs that must run where there is no GPU.

### std.nn: forward layers

`lib/std/nn.nls` holds f32 forward kernels for transformer layers, each called through a function that takes and returns
tensors on one device (CPU or a GPU) and checks shapes:

| Function | Definition | Kernel |
| --- | --- | --- |
| `rms_norm(x, w, eps)` | RMSNorm | one block of 256 threads per row, sum of squares in shared memory |
| `silu_mul(g, u)`, `swiglu(h, wg, wu, wd)` | the SwiGLU feed-forward | elementwise; the products are `matmul` |
| `rope_tables(T, hd, base)`, `apply_rope(x, cos, sin)` | RoPE (halves, not pairs) | one thread per pair |
| `softmax(x)`, `causal_softmax(s, scale)`, `causal_attention(q, k, v)` | softmax; SDPA with `is_causal` | block max and sum in shared memory |

`causal_attention` builds the whole score matrix, which is right for checking and short sequences only. Long
sequences need a tiled (flash-style) kernel; that is the next item of blocker 1.

### Where this sits in decision 0012's plan

Step 1 of "Replacing the Python CUDA path" makes reductions, scans and fused elementwise work into GPU kernels.
Shared arrays, barriers and `exp`/`log` are what those kernels are made of, and `std.nn` is the first set of them.
The CPU C path here is for `@kernel` functions; it is separate from `compiler/kc.nls`, which writes C for the tensor
kernel language.

## What has not been checked

There is no GPU in the environment this was built in, so on real hardware none of the following has run yet:

- the PTX for `.func`, `call.uni`, `.shared` and `bar.sync` going through the driver's compiler (the text is
  checked by tests, not loaded);
- a failed check inside a device function on a GPU (it records the error and calls `exit`);
- `std.nn` on a GPU, and its speed anywhere.

`tests/gpu/test_device.py` runs on a GPU and skips elsewhere. It now runs each `std.nn` layer on the GPU and on the
CPU path and expects them to agree within 1e-6 relative; the first run on the owner's laptop is the first real check.

## Consequences

- Kernels can now hold block reductions, scans and maths, which is what a transformer's forward pass needs.
- Every kernel can be checked in the cloud against a NumPy reference.
- A program that hands CPU tensors to a kernel now runs it on the CPU instead of stopping.
- Backward kernels for these layers come with autograd (blocker 3), built on the same features.

_Edited on 14 December 2026: reworded in general terms; the selective-scan kernel listed here at first moved out of std.nn._
