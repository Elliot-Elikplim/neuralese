# 0015. Streams, events and CUDA graphs

Date: 2026-12-13. Status: accepted.

## Context

Item 4 of the GPU plan (docs/STATUS.md) is streams and CUDA graphs, plus one process per GPU in place of
torchrun. The launcher is already there: decision 0013 added `nlsc launch N FILE` and `neuralese launch -n N FILE`,
one process per rank, with `g.gpu()` naming the rank's GPU.

Until now every kernel, copy, matrix product and collective went on each GPU's default stream, one after another.
A multi-GPU training step wants two things that needs:

- Overlap. A sharded model sends tokens with all-to-all while the GPU works on the attention of the next block, and
  overlaps the gradient all-reduce with the backward pass. Work on one stream runs in order, so overlap needs a second
  stream and a way to say "this waits for that" between them.
- Less CPU per step. A step is a few hundred small kernels; sending each from the CPU costs several microseconds, and
  with small batches the GPU waits for the CPU. A CUDA graph records the step's work once and sends it again with one
  call. PyTorch does the same with `torch.cuda.graphs`.

Both have to be tested on machines without a GPU, like everything else here.

## Decision

### Streams and the current stream

```
let s = gpu.stream("cuda")                   # a new stream on cuda:0
gpu.on(s, fn() { y = layer(x) })             # work inside goes on s
s.sync()                                     # wait for s alone
```

- Each GPU has a current stream, the one kernels, matrix products (cuBLAS's stream is set before each call), copies
  on the GPU and NCCL collectives go on. At first it is the GPU's default stream. `gpu.on(s, work)` makes `s` current
  for `work` and puts the one before back. This is PyTorch's `torch.cuda.stream(s)` without a context manager.
- Streams are made with the driver's default flags, so they wait for the default stream and it waits for them. That
  keeps every existing rule true: `t.to("cpu")` and `gpu.sync()` wait for the whole GPU, a tensor freed while a kernel
  on another stream still reads it is freed after that kernel (cuMemFree waits), and a program that never makes a
  stream behaves as before.
- `gpu.current_stream(d)` and `gpu.default_stream(d)` give the others. A `Stream` is a GPU and a number; number 0 is
  the default stream. Streams are not destroyed: a program makes a few and keeps them, as PyTorch programs do.

### Events

```
let e = gpu.event("cuda")
a.record(e)                                   # e is done when a's work so far is
b.wait(e)                                     # b's later work starts after that
let ms = end.ms_since(start)                  # GPU time between two events
```

`e.sync()` waits for it, `e.done()` asks without waiting. Recording an event again moves it, as in CUDA, so a program
makes its events once and records them each step. Waiting for an event never recorded stops the program with a
message, since CUDA would treat it as done and the ordering the program meant would silently be lost.

### Graphs

```
let s = gpu.stream("cuda")
let g = gpu.capture(s, fn() { out.push(step(x)) })   # recorded, nothing runs
for batch in batches {
    gpu.copy_f32(x, batch)                           # new input, into the memory the graph reads
    g.replay()
    ...out[0]...
}
g.release()
```

- `gpu.capture(s, work)` runs `work` with `s` current while the driver records (`cuStreamBeginCapture_v2`, relaxed
  mode) and returns a `Graph` (`cuStreamEndCapture`, `cuGraphInstantiateWithFlags`). `g.replay()` sends it on its
  GPU's current stream, `g.replay_on(s)` on another stream of that GPU.
- A graph reads and writes the same memory every time it runs. So every tensor storage that the recorded work reads
  or writes, and every one allocated while recording, gets one more reference, held by the graph until
  `g.release()`. A tensor the program drops stays allocated while a graph may still use it; nothing else changes for
  the program. This is how PyTorch's graph memory pool behaves, done with the reference counts every tensor already
  has instead of a separate allocator. Memory freed while recording is freed when the recording ends, because the
  driver does not allow cuMemFree during a capture.
- New inputs reach a graph through `gpu.copy_f32` and `gpu.copy_f64`, which copy into an existing GPU tensor on the
  current stream (from the CPU or the same GPU). `gpu.zeros_like_f32` and `_f64` make a cleared tensor on the
  current stream, so layers can make their outputs inside a capture; `std.nn` uses it.
- One graph records at a time, from a stream made with `gpu.stream` (the default stream cannot record), with work
  for that GPU only, on that stream. Steps that cannot be recorded stop the program with a message that names the
  step and the recording: copies between the CPU and a GPU, waiting (`gpu.sync`, `s.sync`, events), kernels whose
  tensors are on the CPU (they would run at once), work on another GPU or stream, and making streams or events. The
  kernels, cuBLAS and the error record are loaded before recording starts, because loading them clears memory, which
  is not allowed while recording.
- A kernel that fails a check inside a replayed graph is reported at the next wait, as any kernel is.

### Where the driver is too old

The stream and graph functions are looked up apart from the ones every program needs. A driver without them (older
than CUDA 11.4) still runs every program that does not use streams; `gpu.stream` and the others stop with the
driver's missing function named. The vendor-specific code stays in `nls_gpu.h`; `std.gpu` only calls it.

### Testing without a GPU

The fake driver (`tests/gpu/fake_cuda.c`) models what can go wrong: work sent to a stream made with `cuStreamCreate`
is queued and done only when something waits for it (a stream or event sync, a wait on an event, or work on the
default stream, which first finishes every queue). So a program that forgets an event between two streams reads
stale data in the tests, as it might on a GPU. Recording puts the work in a list instead, work on the default stream
breaks a recording with CUDA_ERROR_STREAM_CAPTURE_IMPLICIT as the driver does, cuMemFree fails during one, and
replay runs the list with the arguments it was recorded with. Freed device memory is poisoned and kept, and a kernel
that touches it makes later calls fail with CUDA_ERROR_ILLEGAL_ADDRESS, so a graph that outlived its memory would
fail the tests. The fake cuBLAS puts its products on the handle's stream the same way, so a matrix product in a
graph is recorded and replayed. Event times are a fixed half millisecond per piece of work, so tests can check the
order.

## What is not tested here

- NCCL inside a graph: the fake NCCL waits for its stream before acting, which ends a recording, so a collective
  inside `gpu.capture` fails in the tests. NCCL supports graphs since 2.9; this needs two or more real GPUs.
- cuBLAS inside a graph on a real GPU. NVIDIA supports it; some cuBLAS versions want a workspace set with
  `cublasSetWorkspace` for graphs, which is not done yet.
- Real overlap and timing, and the driver's own rules on relaxed capture with cuMemAlloc: everything above is checked
  against the fake driver. `tests/gpu/test_device.py` runs the stream and graph programs on a real GPU when there is
  one.

## Alternatives

- A separate memory pool per graph, as PyTorch has. It reuses memory between graphs, which matters for many graphs
  of large models; reference counts are enough for one training step's graph, and a pool can come later behind the
  same API.
- Streams that do not wait for the default stream (`CU_STREAM_NON_BLOCKING`). Faster when a program mixes
  default-stream work with stream work, but then `t.to("cpu")` would no longer see every result and frees could race
  with kernels. Programs that want overlap make their own streams anyway.
- Recording through `cudaStreamBeginCaptureToGraph` or building graphs node by node. Capture is what PyTorch and
  code written for it assume, and it needs nothing new from the compiler.

_Edited on 14 December 2026: reworded to describe the operations in general terms, with no change to the decision._
