# 0013. Collectives: std.dist, its transports, a launcher, and the plan for our own library in place of NCCL

Date: 2026-12-13. Status: accepted for the first part (the interface, the shared-memory transport, NCCL as a stopgap,
the launcher); the native transports are the plan below.

## Context

Training across several GPUs needs collectives: every rank (one process per GPU) takes part in the same call and
gets data from the others. The first workload is sharded training, but the
library is general purpose: data parallel, tensor parallel, pipeline and mixture-of-experts models need it too.

What a sharded training program typically uses:

- `all_to_all_single` with equal splits along axis 0, often the most frequent call when a model's width is split
  across GPUs: several exchanges per layer, split into smaller calls so compute overlaps the transfer, and routing
  rows to the rank that owns them. In fp8 a payload and its scales go as two calls. Its backward is the same
  all-to-all.
- `all_reduce` with SUM for norms, losses and gradient-norm clipping, and with MAX for limits shared by every rank.
- Checkpoints: `all_gather_object` of hashes, a barrier, a flag all-reduced so every rank raises together.
- The collectives are asynchronous so compute overlaps them, and CUDA graphs capture forward and backward with the
  collectives inside, which needs a non-default stream.

Other models add all-gather and reduce-scatter (sharded data parallel), broadcast (start-up), send and receive
(pipeline stages), all-to-all with uneven splits (mixture of experts) and subgroups (tensor parallel inside a node,
data parallel across nodes).

The owner wants our own collectives library to replace NCCL: faster than it, on PCIe, NVLink, RoCE and InfiniBand,
vendor neutral like the rest of the stack. The machines available now have no GPU (the build machine) or one GPU
(the owner's laptop), so collectives across GPUs cannot be measured yet.

## Decision

### The interface: std.dist

```
import std.dist
let g = dist.init()?                      # reads NLS_RANK, NLS_WORLD, NLS_LOCAL_RANK, NLS_DIST_ID
g.rank(), g.size(), g.local_rank(), g.gpu()   # g.gpu() is "cuda:" + local rank
let y = g.all_to_all_f32(x)               # axis 0 split into size() equal blocks; block j goes to rank j
let s = g.all_reduce_bf16(t, dist.Op.Sum) # Sum, Max, Min
g.barrier()
let shas = g.all_gather_str(sha)          # every rank's text, in rank order
```

There are no generic externs, so each collective is one method per element type (all_to_all for all 10 element
types with a byte size, all_reduce for f32, f64, i32, i64, f16 and bf16). A program without NLS_WORLD is a group of
one, so the same program runs alone.

Every call is checked: each rank says which call it is making (its number, the operation, the element type, the
shape, the device) and std.dist stops every rank with a message when they differ, rather than hanging or mixing up
data, which is the most common way distributed training goes wrong. A rank that ends, or a wait longer than
NLS_DIST_TIMEOUT (600 s by default), stops the others with a message naming the rank and the call.

Results are exact and the same on every rank: an all-reduce combines in rank order, f16 and bf16 are combined in
f32 and rounded once, an integer sum that overflows stops the program, and NaN wins in max and min. NCCL differs
on the last three (its order depends on the algorithm, integer sums wrap, NaN handling depends on the build), so a
program should not rely on them on a GPU until our own GPU transport exists.

### Transports

std.dist owns the group (who is in it, the checks, the barrier). A transport only moves the bytes of a collective,
behind a small table of functions in `nls_dist.h` (`nls_dist_transport` for CPU tensors, `nls_dist_gpu_transport`
for GPU tensors). Two exist:

- `shm`: shared memory between processes on one machine (`/dev/shm/nls-dist-ID*`), for CPU tensors. It is what the
  tests run on and what tests all-to-all and all-reduce for real at 2, 4 and 8 ranks without a GPU.
- `nccl`: NVIDIA's library, opened at run time like the driver (`libnccl.so.2`, no build-time dependency), for GPU
  tensors. All-to-all is a group of send and receive calls, all-reduce is ncclAllReduce, on the default stream.
  It is a stopgap so programs can run on several GPUs before our own GPU transport exists.

NLS_DIST_TRANSPORT and NLS_DIST_GPU choose a transport by name. Two GPU transports of our own followed (see the
addendum on our first GPU transports below): `p2p` and `staged`.

### The launcher

`nlsc launch N FILE [ARGS...]` and `neuralese launch -n N FILE [ARGS...]` start N processes with NLS_RANK,
NLS_WORLD, NLS_LOCAL_RANK and one NLS_DIST_ID, in place of torchrun. A `.nls` FILE is built first; anything else is
run as it is. When a rank fails, the others get SIGTERM, then SIGKILL two seconds later, and the launch exits with
the failing rank's code. It removes any shared memory a killed rank left. It is written in Neuralese
(`lib/std/launch.nls`) on three new std.os functions: spawn, wait_any and kill. One machine only for now; across
machines, NLS_RANK and NLS_WORLD would come from the scheduler and the rendezvous from the TCP transport.

## Plan: our own collectives library in place of NCCL

The aim is a library that matches NCCL's bandwidth on large messages and beats it where we control more than NCCL
can: a program's own shapes, fusing the collective into the kernels around it, and small-message latency.

### Transports, in order

1. **GPU peer to peer in one machine (PCIe and NVLink).** Each rank exports its receive buffers with
   `cuIpcGetMemHandle` (or `cuMemExportToShareableHandle` with the virtual memory API) and the others map them with
   `cuIpcOpenMemHandle`; copies and reductions are kernels or `cuMemcpyPeerAsync` on the rank's own stream. NVLink
   and PCIe use the same calls; the driver picks the link. Where peer access is off (some PCIe topologies, WSL),
   it falls back to staging through pinned host memory. The control plane (who is ready, which call) stays in
   shared memory, as in `shm`.
2. **Verbs between machines (InfiniBand and RoCE).** `libibverbs` opened at run time, reliable-connected queue
   pairs, RDMA writes into registered buffers. With GPUDirect RDMA (`ibv_reg_dmabuf_mr` on a dma-buf of GPU
   memory) the NIC reads and writes GPU memory directly; without it, through pinned host memory. RoCE and
   InfiniBand differ only in addressing (GID and RoCE v2 over UDP, or LID), not in the code that moves data.
3. **TCP sockets** as the fallback that works on any network, and as the rendezvous (exchanging queue pair numbers
   and memory handles) for the verbs transport.

A proxy thread per rank drives the network transports, as NCCL's does; GPU-initiated transfers (the GPU writes the
work requests itself) come later, after measuring.

### Algorithms

- **All-reduce:** ring (reduce-scatter then all-gather, bandwidth optimal: each rank sends `2(n-1)/n` of the data)
  for large messages; a tree (double binary tree across machines, as NCCL's) or recursive doubling for small ones,
  where latency matters. In a machine with NVLink switches, one-shot and two-shot all-reduce (each rank reads every
  peer's buffer directly) beat the ring for small and medium messages.
- **All-to-all:** pairwise exchange in `n-1` steps (step k pairs rank r with `r xor k` when n is a
  power of two, `r + k mod n` otherwise), so every link is busy and no rank is hit by all others at once. Across
  machines, hierarchical: gather a machine's traffic for each other machine first over NVLink or PCIe, send it in
  one transfer per pair of machines, scatter on arrival.
- **All-gather, reduce-scatter, broadcast, reduce, send and receive:** ring and tree as above; send and receive are
  the building block every algorithm uses.
- Every algorithm splits large messages into chunks and pipelines them, so a link sends chunk k+1 while the
  reduction of chunk k runs. Small messages use a low-latency mode that puts a flag next to each piece of data so
  the receiver polls memory instead of waiting on a separate signal.

### API, over time

The full usual set: all_reduce, all_gather, reduce_scatter, broadcast, reduce, all_to_all with equal and with uneven
splits, send, recv, barrier, subgroups (`g.split(colour)`), and asynchronous calls that return a handle so compute
can overlap them, on a stream that CUDA graphs can capture (STATUS item 4). First: fp8 all-to-all
of payload and scales in one call, and all-to-all fused into the kernel that produces its input.

### How we measure against NCCL

- A benchmark program like nccl-tests for every collective, message sizes from 8 bytes to 8 GB doubling each time,
  reporting time, algorithm bandwidth and bus bandwidth (all-reduce: `algbw * 2(n-1)/n`; all-gather,
  reduce-scatter and all-to-all: `algbw * (n-1)/n`), run against NCCL on the same machines: one machine with 2, 4
  and 8 GPUs on PCIe, the same with NVLink, and two or more machines on InfiniBand and on RoCE.
- A real training program's sizes and its step time end to end, which is the number that matters.
- Every run first checks results against the CPU transport, which is exact.
- "Beats NCCL" means: at least NCCL's bus bandwidth on large messages, lower latency on small ones, and a faster
  training step. A transport that is slower on some size keeps NCCL as the choice there until it is not.

### Testing without the hardware

The CPU transport tests the semantics at any rank count. Stand-in libraries (`tests/gpu/fake_cuda.c`,
`tests/gpu/fake_nccl.c`) test the GPU code paths, including how ranks share NCCL's id. TCP can be tested over
loopback. Soft-RoCE (the kernel's `rdma_rxe` driver with rdma-core) runs the verbs code over ordinary Ethernet, but
not on the build machine: its kernel is built without InfiniBand support and without loadable modules. It can run on
any Linux machine whose kernel has `rdma_rxe` (`rdma link add rxe0 type rxe netdev eth0`), and on WSL only with a
custom kernel. Real bandwidth needs real cards.

## What stays untested until there are two or more GPUs

NCCL itself (only the stand-in is exercised), GPU-to-GPU transfer over PCIe or NVLink, speed, NCCL inside WSL, how
the driver's primary context and NCCL's runtime calls share a device, and overlap with compute (everything is on
the default stream until streams land).

## Addendum: collectives in the kernel language

The gradient compiler (docs/decisions/0014) works on kernel programs, so it can only differentiate a collective that
is an operation there. Three are: `all_to_all(x, axis=)`, `all_reduce_sum(x)` and `sum_values(x)`
(docs/reference/kernels.md). They keep their input's shape, so shape inference stays local, and each has a gradient
that is itself a collective (`all_to_all` with the same axis, `all_reduce_sum`) or nothing (`sum_values`, for sums of
losses or counts).

The generated C does not link std.dist. It exports `nls_set_collectives(n, all_to_all, all_reduce)` and calls through
those pointers, and the host passes std.dist's functions (`runtime/nls_kc_dist.c`, joined once per process). A program
that nobody sets up is a group of one, so a single-process program needs nothing new. `all_to_all` along an axis other
than the first packs each rank's blocks into one run, exchanges, and unpacks; on axis 0 it sends the input as it is.
Only float32 for now, as the kernel language is. When the native transports land, the host passes their functions
instead and the generated C does not change.
## Addendum: our first GPU transports, p2p and staged

The first step of the plan above, for one machine. Both live in `nls_dist.h` and move data with a few functions
that `nls_gpu.h` gives (`nls_gpu_share_*`, `nls_gpu_copy`, `nls_gpu_to_host`, `nls_gpu_from_host`,
`nls_gpu_reduce`), so NVIDIA's names stay in `nls_gpu.h`.

- **p2p.** Each rank allocates one GPU buffer, exports it (CUDA IPC, `cuIpcGetMemHandle`) and puts the 64-byte handle
  in the control block; the others open it once and again only when it grows. all_to_all: after a barrier, each
  rank copies block j straight into rank j's buffer (starting with the next rank, so no rank is written by all at
  once), waits for its copies, meets the others, and copies its buffer into the result. all_reduce: each rank puts
  its input in the first half of its buffer; after a barrier, rank r takes its share of the elements from every
  rank (one copy each into its own GPU) and combines them in rank order with std.gpu's reduce kernels (written in
  Neuralese, `lib/std/gpu.nls`), into the second half; after another barrier, every rank copies every share. So
  results have the same bits as on the CPU, NaN wins as there, and an integer sum that overflows stops the program.
  The driver sends copies between GPUs over NVLink or PCIe peer to peer where the GPUs allow it (the handle is
  opened with peer access enabled), and through the host where they do not. f16 and bf16 all_reduce go through the
  CPU for now, as std.gpu has no kernels for them yet.
- **staged.** The tensor is copied to the rank's shared-memory block, the CPU transport does the work, and the result
  is copied back. It works wherever the GPUs work, including WSL and Windows, which cannot share GPU memory between
  processes, and it is the exact reference.

NLS_DIST_GPU picks one (`auto`, `p2p`, `staged`, `nccl`). Unset, or `auto`, takes NCCL when every rank finds it, then
p2p when every rank's GPU can share memory, then staged: the ranks agree in one extra step the first time a GPU
collective runs. NCCL stays first until our transports are measured against it on real GPUs.

What this first version leaves for later: copies and barriers are synchronous (the host waits for the GPU between
steps), there is one buffer and no chunking or pipelining, and the all-to-all is one round of copies rather than the
pairwise schedule. Tested on the driver stand-in, which makes its memory shareable between processes with files in
/dev/shm (`FAKE_CUDA_IPC=1`) and does the reduce kernels' work in C: that checks the protocol, the handles, the
ordering and the results at 2, 4 and 8 ranks, but not the kernels' PTX, the real driver's IPC, or speed.

## Addendum: large messages in pieces

A message moves in pieces of at most `NLS_DIST_CHUNK` bytes (4 MiB by default; at least 256, rounded down to a
multiple of 64) in the shared-memory, staged and p2p transports. A rank's shared block (or GPU buffer) holds two
pieces, used in turn: the ranks write piece k + 1 into one half while the slowest is still reading piece k from the
other, and one barrier per piece keeps them in step, as a rank writes a half again only after every rank has passed
the barrier that follows its reads. all_to_all splits each rank's block; all_reduce splits each rank's share of the
elements, and each piece is staged, combined in rank order and gathered on its own. A message of one piece moves as it
did before, with the same number of barriers.

What it gains: memory for a collective is bounded by `2 * (n + 1) * NLS_DIST_CHUNK` per rank instead of twice the
message, which matters for /dev/shm (64 MiB in a default container) and for GPU memory next to a model; and the
piece loop is the shape the TCP and RDMA transports need, where a piece is one send. What it does not gain yet: on a
GPU the copies of one rank still run in order on one stream, so piece k + 1's sends do not overlap piece k's reads on
the same GPU (they do across GPUs). Two streams, one for sends and one for reads, with events between them, are the
next step there; that needs stream support in `nls_gpu.h`, which belongs with the streams work in the plan's item 4.
Every rank must use the same `NLS_DIST_CHUNK`; one that differs from the first rank's stops when it joins.

## Addendum: TCP, across machines

`NLS_DIST_ADDR` (rank 0's `host:port`) puts a group on TCP, on one machine or several. Rank 0 listens; every other rank
connects (retrying until `NLS_DIST_TIMEOUT`, so the order in which machines start does not matter) and sends a greeting
with its rank, the world size, its chunk size, its run id and the address it listens on. Rank 0 checks them all
(same world, chunk and id, no rank twice) and sends back either an error, which every rank prints, or the table of
addresses. Then rank i connects to ranks 1 to i - 1 and accepts from the ranks above it, so every pair has one
connection, with TCP_NODELAY and large socket buffers. The control plane is small: the call check gathers the call
records at rank 0 and sends back the verdict, the barrier and the GPU library's id go through rank 0, and all_gather_str
gathers and broadcasts. A closed connection while a rank waits names the rank that ended, as on one machine.

The `tcp` transport moves CPU tensors over these connections, sending and receiving at once with poll so no pair
deadlocks on full buffers. all_to_all is n - 1 pairwise steps (in step s, rank r sends to r + s and receives from
r - s). all_reduce keeps the rank order of the other transports, so results are the same bits on every transport:
each rank owns a share of the elements, receives every rank's slice of its share in pieces of `NLS_DIST_CHUNK` bytes,
combines them in rank order, and sends the result to every rank. That is a direct reduce-scatter and all-gather,
which sends `2 * (n - 1) / n` of the message per rank like a ring but in n - 1 messages at once instead of n - 1
steps; on a few machines it is faster, and a ring for many machines is a later algorithm with the same results.
GPU tensors cross machines through `staged` or NCCL; `p2p` stops with an error, as it shares GPU memory.

`launch.run_nodes` and `nlsc launch N --nodes M --node K --addr HOST:PORT` start one machine's ranks, numbered by
machine. Tested on one machine with 2 to 8 ranks over loopback; across real machines, and the speed of TCP against
NCCL's socket transport, are not tested here. TCP is the fallback and the control plane for plugins (last addendum),
which exchange their connection details over these connections.

## Addendum: transports as plugins

A transport for a network std.dist has none of its own for (InfiniBand or RoCE, for example) is a plugin: a shared
library built against `src/neuralese/runtime/nls_dist_plugin.h`, opened when the first collective runs. Any name in
`NLS_DIST_TRANSPORT` other than `shm` and `tcp` is one: std.dist opens `NLS_DIST_PLUGIN` when it is set, or else
`libnls_dist_NAME.so` from the library path, and calls its `nls_dist_plugin_open` with a host table. The plugin
returns its `all_to_all` and `all_reduce`.

std.dist keeps the group: the call check runs before a plugin is called, and a plugin that cannot start, or stops,
says why through the host's `stop`, which ends every rank with the message, as std.dist's own errors do. The host
table gives a plugin what a network transport needs from the group: its rank and size, `NLS_DIST_CHUNK` and
`NLS_DIST_TIMEOUT`, a gather and a swap over the TCP connections (to exchange connection details), whether a rank's
connection has closed (so a rank waiting on its own links can name a rank that ended), std.dist's reductions, and
the pairwise algorithms of the `tcp` transport, which a plugin can run over its own pair function to get the same
bits as every other transport. A plugin needs `NLS_DIST_ADDR`.

The interface has a version. A plugin built for another one stops with a message; later versions only add fields
at the end of the host table. A program built by a compiler that does not paste the header (an older C seed) has no
plugin support and says so when asked for one.

Why a plugin and not a transport in the runtime: transports for particular networks and the tuning that goes with
them can be built, shipped and changed apart from the language, by whoever runs that network, and the runtime stays
the same for everyone. The verbs transport that was here at first now lives outside Neuralese as such a plugin.
`tests/collectives/test_dist_plugin.py` checks the interface with a small plugin (`plugin_gather.c`) that gathers
every rank's input over the control connections: the same bits as the built-in transports, and the messages for a
missing plugin, a library that is not one, a plugin that refuses to start, another version, and no `NLS_DIST_ADDR`.

_Edited on 14 December 2026: reworded in general terms, and the verbs transport replaced by the plugin interface (last addendum)._
