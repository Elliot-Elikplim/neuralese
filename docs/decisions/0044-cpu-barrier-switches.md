# 0044. Kernels with barrier() on the CPU: a block's threads take turns on one thread

Date: 2026-12-14. Status: accepted. Changes how `0014-kernel-features.md` runs barriers on the CPU.

## Context

A kernel launched on CPU tensors runs as C (`0014-kernel-features.md`, `nls_kcpu.h`). One that calls `barrier()` ran
each block with one system thread per GPU thread, meeting at a mutex and a condition variable. Starting and joining
a thread costs tens of microseconds and every barrier woke them all, so std.nn's RMSNorm on 256 rows (256 blocks of
256 threads) took 9.2 s, almost all of it in the kernel of the operating system. Checks of the fused
transformer layers on the CPU path ran past their 60 s limit and had to be cut to a fraction of their rows.

## Decision

A block's GPU threads run on the thread that launched the kernel, each on its own stack, and take turns:

- In each round every thread that has not returned runs until it waits at a barrier or returns, then the next one
  runs. When all have had their turn, every thread still running waits at the same barrier, and the next round lets
  them past it. A thread that has returned counts as arrived, as before; threads waiting at different `barrier()`
  lines still stop the program with the same message.
- Switching uses the stack switch tasks already use (`nls_ctx_switch` and `nls_ctx_new` in `nls_task.h`, decision
  0009): the registers a C function keeps, the stack pointer and the floating-point modes, with no system call. The
  compiler writes that part of `nls_task.h` (between `#ifndef NLS_CTX_H` and its `#endif`) before `nls_kcpu.h`; a
  program with tasks as well keeps one copy. It stays inside `nls_task.h` so that the seed compiler (decision 0034),
  which pastes `nls_task.h` whole, still builds today's compiler.
- Each GPU thread has 256 KiB of stack, as the system threads had, from one mapping per launch used again for every
  block, with a page that cannot be touched below each, so running off a stack still stops the program. The system
  gives memory only for the pages used.
- The switches tell AddressSanitizer and ThreadSanitizer which stack runs, as tasks do.
- Still Linux and macOS only, and still at most 1024 threads a block, as on a GPU.

## Consequences

- RMSNorm on 256 rows: 9.2 s to 23 ms. The fused-layer checks run at full size again, in
  seconds. A million GPU threads (1024 blocks of 1024) through 12 barriers each take 0.7 s on one core.
- The order the threads run in is fixed, so a kernel that reads and writes shared memory between the same two
  barriers (a race on a GPU) now gives the same result every run on the CPU instead of varying. It is still a race on
  the GPU; the CPU path does not find it.
- A block uses one core; blocks still run one after another. Running blocks on the thread pool is left for when a
  CPU kernel with barriers is the slow part of something.
