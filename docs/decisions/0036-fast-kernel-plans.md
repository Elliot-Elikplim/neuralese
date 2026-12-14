# 0036. Fewer launches for kernel plans: fusion, views and CUDA graphs

Date: 2026-12-14. Status: accepted.

## Context

Decision 0025 runs a kernel plan with one launch per operation. A transformer's training program can have 2474 operations in
its step, so a step on a GPU is about 2500 small launches, most of them elementwise work on a few thousand numbers. On a
GPU that is mostly launch overhead and reads and writes of buffers that live for one operation. Decision 0015 gave
the language streams and CUDA graphs; this decision uses them, and cuts the launches before that.

The kernels agent's fused matrix products for transformer layers and the FP8 head are not on main yet, so this decision
does not use them. It covers what the plan itself can do.

## Decision

- **Fusion at load.** When a plan loads, runs of elementwise operations, copies, fills and transposes over the same
  output shape are grouped, in program order, and each group becomes one launch of `fused_f32`. That kernel is a
  small interpreter: each thread keeps 24 registers in shared memory, loads up to 8 inputs through their own
  broadcast strides, runs the group's steps (an operation code and up to three operands, each a register or a
  number) and stores up to 6 outputs. A group holds at most 16 operations. An output is stored only when something
  outside the group reads it, or when it is a loop carry, an output of the plan or a value a loop reads.
- **Same bits.** The interpreter calls the same `apply` the separate kernel calls, so a fused plan gives exactly the
  numbers of an unfused one. `tests/cases/kplan/ops.nlt` runs every operation both ways and compares bit for bit,
  and a training program's losses and clip values are identical with and without fusion.
- **Grouping rules.** An operation joins the group of its shape only if it reads the group's values at the same
  position (no broadcast of a value made in the group) and writes nothing the group has read. Any other read of a
  group's value, a matrix product, a reduction, a scan, a gather, a collective or a loop ends the group first. Loops
  are fused inside, each body on its own.
- **Views and constants.** A reshape becomes a view of its source and launches nothing; a reshape of a loop index
  or carry stays a copy, since those buffers are replaced on each pass. A fill of a number whose buffer is written
  once and is not an input, output or loop value is made when the plan loads, not on each run.
- **Graphs by pieces.** On a GPU, the plan gets a stream of its own. The first pass of a loop runs as before (NCCL,
  cuBLAS and the GPU's libraries set themselves up there). After it, each pass is cut at its collectives: the work
  between two collectives is recorded once as a CUDA graph and replayed on later passes, and the collectives run
  between the graphs. Buffers a graph uses stay where they are: matrix products and collectives copy their result
  into the existing buffer instead of replacing it, and a run copies its inputs into the plan's buffers. A loop
  whose body has a nested loop with a count that comes from a buffer is not recorded.
- **Switches.** `NLS_KPLAN_FUSE=0` and `NLS_KPLAN_GRAPHS=0` turn each part off; `kplan.load_with(text, dev, group,
  kplan.Opts { fuse, graphs })` sets them directly, and `p.summary()` prints the counts.

For the training program the tests used, this took a step from 2474 launches to 813 (287 of them fused, standing for 1576
operations), with 275 reshapes as views and 97 constants made at load.

## Why collectives stay out of the graphs

NCCL calls can be recorded into a graph, and std.dist's collectives run on the current stream for that reason. The
stand-in NCCL that the tests use cannot record, and no one has yet run a training program on two real GPUs, so a step with its
all_to_all calls inside one graph is not checked anywhere. Pieces keep every collective eager, which is what was
checked. With two ranks and two layers a pass has a handful of collectives, so the pieces are few. Recording whole
passes with NCCL inside is the next step to try once the program has run on two real cards.

## Consequences

- On the CPU path (the GPU's rules on the CPU, for checking), a fused plan is slower than an unfused one: the
  interpreter runs every step for every thread in turn. A training check takes about 17 seconds instead of 6. Set
  `NLS_KPLAN_FUSE=0` to check quickly; the results are the same.
- Nothing here has run on a real GPU yet. The stand-in driver checks that a recording neither touches the default
  stream nor frees memory, which the driver refuses during a capture, and that the number of recordings and replays
  is as planned.
- When the kernels agent's fused products and FP8 head land on main, the plan should call them for those layers in
  place of its separate matrix products and elementwise groups.

_Edited on 14 December 2026: reworded to describe the operations in general terms, with no change to the decision._
