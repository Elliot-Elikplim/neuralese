# Standard library reference

Last updated: 13 December 2026.

The standard library is written in Neuralese and lives in `lib/std/`. Import a module by its dotted name and call
its public functions through the last part of the name, or through an alias:

```
import std.strings
import std.lists as L

fn main() {
    print(strings.join(["a", "b"], ", "), L.sorted([3, 1, 2]))
}
```

Functions that can fail return `Result<T, str>`, where the error is the operating system's message (for example
`No such file or directory`). Nothing in the standard library panics on bad input from outside the program.

## std.strings

| Function | Result |
|---|---|
| `join(parts: [str], sep: str) -> str` | the parts with `sep` between them |
| `repeat(s: str, n: int) -> str` | `s` written `n` times |
| `pad_left(s: str, width: int, fill: str) -> str` | `s` with `fill` added on the left up to `width` characters |
| `pad_right(s: str, width: int, fill: str) -> str` | the same on the right |
| `reverse(s: str) -> str` | the characters in reverse order (UTF-8 aware) |
| `is_digit(c: str) -> bool` | whether `c` is one of `0` to `9` |
| `parse_int(s: str) -> Option<int>` | the integer in `s`, with an optional sign; `None` if it is not one or overflows |
| `words(s: str) -> [str]` | `s` split on runs of spaces, tabs and newlines |

## std.lists

Generic over the element type. The bounds say what a function needs from it: `sorted`, `min` and `max` need `Ord`,
`contains` and `index_of` need `Eq`, `sum` needs `Num`. Numbers and strings have all of these; a struct or enum
gets `Eq` and `Ord` from an `impl` (see Traits in the language reference).

| Function | Result |
|---|---|
| `sorted<T: Ord>(xs: [T]) -> [T]` | a sorted copy (merge sort, stable) |
| `sorted_by(xs: [T], less: fn(T, T) -> bool) -> [T]` | sorted by a comparison |
| `sorted_by_key<K: Ord>(xs: [T], key: fn(T) -> K) -> [T]` | sorted by a key, each key computed once |
| `reverse(xs: [T]) -> [T]` | a reversed copy |
| `contains<T: Eq>(xs: [T], x: T) -> bool` | whether `x` is in `xs` |
| `index_of<T: Eq>(xs: [T], x: T) -> Option<int>` | the first position of `x` |
| `sum<T: Num>(xs: [T]) -> T` | the total |
| `min<T: Ord>(xs: [T]) -> Option<T>`, `max<T: Ord>(xs: [T]) -> Option<T>` | the smallest or largest; `None` for an empty list |
| `range_list(lo: int, hi: int) -> [int]` | `[lo, lo + 1, ..., hi - 1]` |
| `map(xs: [T], f: fn(T) -> U) -> [U]` | `f` applied to each element |
| `filter(xs: [T], keep: fn(T) -> bool) -> [T]` | the elements for which `keep` is true |
| `fold(xs: [T], start: A, f: fn(A, T) -> A) -> A` | `f` applied left to right from `start` |
| `any`, `all`, `count` `(xs: [T], test: fn(T) -> bool)` | whether one or every element passes; how many pass |
| `find(xs: [T], test: fn(T) -> bool) -> Option<T>` | the first element that passes |
| `each(xs: [T], f: fn(T))` | calls `f` on each element |

## std.bits

Bit operations that go with the operators `& | ^ ~ << >> >>>`. An `int` has 64 bits. The 32-bit functions read
the low 32 bits of their argument and return a value from 0 to `0xffff_ffff`, the way 32-bit words are kept in an
`int`. The wrapping functions work modulo 2^64, for hashes and checksums where an overflow is wanted.

```
import std.bits

fn main() {
    print(bits.rotl32(0x8000_0001, 1), bits.popcount(0xff), bits.hex(-1))   # 3 8 ffffffffffffffff
}
```

| Function | Result |
|---|---|
| `rotl32(x, n)`, `rotr32(x, n)` | the low 32 bits of `x` rotated by `n` (taken modulo 32) |
| `rotl64(x, n)`, `rotr64(x, n)` | `x` rotated by `n` (taken modulo 64) |
| `u32(x)` | the low 32 bits, from 0 to `0xffff_ffff` |
| `wrapping_add(a, b)`, `wrapping_sub(a, b)`, `wrapping_mul(a, b)` | the result modulo 2^64, never an overflow error |
| `popcount(x)` | how many bits are set |
| `leading_zeros(x)`, `trailing_zeros(x)` | zero bits above the highest set bit, below the lowest; 64 for 0 |
| `ult(a, b)`, `ucmp(a, b)` | `a < b` and `a.cmp(b)` with both read as unsigned, so `-1` is the largest |
| `bit(x, i)`, `set_bit(x, i)`, `clear_bit(x, i)` | bit `i` (0 is the lowest) as 0 or 1; `x` with it set or cleared |
| `hex(x)` | unsigned lower-case hex without leading zeros: `hex(255)` is `"ff"` |
| `f64_bits(x)`, `f32_bits(x)` | the IEEE 754 bits of `x` as a 64-bit float, and of `x` rounded to a 32-bit float: `f32_bits(1.0)` is `0x3f80_0000` |

## std.random

Random numbers that are the same as NumPy's default generator, bit for bit: PCG64 seeded through SeedSequence, as
`np.random.default_rng(seed)` makes it. A program can reproduce a Python run's shuffles and draws from the same seed,
which is how a training run in Neuralese reads its data in the same order as the same run in PyTorch. Each method
takes from the stream exactly what NumPy's method of the same name takes, so a sequence of calls stays in step with the
same sequence there. Not for secrets: use `crypto.random_bytes`.

```
import std.random

fn main() {
    var g = random.Generator.seeded([1234, 3])   # np.random.default_rng([1234, 3])
    print(g.permutation(5), g.random(), g.integers(0, 10))
}
```

| Function or method | Result |
|---|---|
| `Generator.seeded(entropy: [int])` | NumPy's `default_rng(entropy)` for a list of ints from 0 to 2^63 - 1; a negative one panics |
| `Generator.new(seed)` | `default_rng(seed)`, the same as `seeded([seed])` |
| `g.next_u64()` | the next 64 random bits as an `int` (negative when the top bit is set): `bit_generator.random_raw()` |
| `g.next_u32()` | the next 32 bits, from 0 to `0xffff_ffff`: the low half of a 64-bit draw, then its high half, as NumPy keeps it |
| `g.random()` | a `float` in [0, 1) with 53 random bits: `random()` |
| `g.integers(lo, hi)` | an `int` from `lo` to `hi - 1`: `integers(lo, hi)`, with NumPy's method (Lemire's); `lo >= hi` panics |
| `g.permutation(n)` | 0 to `n - 1` in a random order: `permutation(n)` |
| `g.shuffle(xs: [int])` | `xs` in a random order, in place: `shuffle(xs)`. Another kind of list takes the same order from `permutation`: item `k` of the result is `xs[p[k]]` with `p = g.permutation(len(xs))` |

A `Generator` is a value: `let h = g` copies the state, and the two then give the same numbers. The methods that draw
change `g`, so it must be a `var`.

## std.gpu

The NVIDIA GPUs on this machine, for programs with `@kernel` functions (see GPU kernels in the language reference and
[decision 0012](../decisions/0012-gpu.md)). The driver library is opened the first time one of these runs, and nothing
is installed or linked: on a machine with no driver or no GPU, `count()` is 0 and `why()` says which.

```
import std.gpu

fn main() {
    match gpu.device(0) {
        Ok(d) => print(d.name, d.capability, d.memory / (1 << 20), gpu.driver_version())   # name, compute capability, MiB, CUDA version
        Err(e) => print(e)                                                               # no GPU can be used: no NVIDIA driver was found (libcuda.so.1)
    }
}
```

| Function | Result |
|---|---|
| `count()` | how many GPUs the driver can use |
| `why()` | why `count()` is 0, or `""` |
| `device(i)` | `Result<Device, str>`: GPU `i` (`"cuda:i"`), with `index`, `name`, `memory` in bytes, `capability` like `"12.0"` and `multiprocessors` |
| `driver_version()` | the CUDA version the driver supports, like `"12.8"`, or `""` |
| `sync()` | waits for every kernel launched so far, and stops the program if one failed a check |
| `matmul_library()` | what `t.matmul` on the GPU runs on: `"cuBLAS"`, or `"std.gpu"` for the kernels below |
| `matmul_f32`, `matmul_f64` | kernels for `t.matmul` on the GPU when cuBLAS is not found or `NLS_CUBLAS=off`: 64 x 64 tiles, launched with 16 x 16 threads per block (decision 0016); a launch on CPU tensors runs them on the CPU |
| `matmul_f16`, `matmul_bf16`, `matmul_f8e4m3`, `matmul_f8e5m2` | tensor-core kernels for `t.matmul` on GPU tensors of these types, always (decision 0031): 64 x 64 tiles, launched with 128 threads per block, f32 sums rounded once to the type; they need compute capability 8.0, or 8.9 for FP8 |
| `exp_f32`, `log_f32`, `exp_f64`, `log_f64` | the `@device` functions that `exp` and `log` in a kernel call (decision 0014) |
| `stream(device)` | a new `Stream` on `"cuda"` or `"cuda:N"`: work sent to it runs in order, and may run alongside other streams |
| `default_stream(device)`, `current_stream(device)` | the device's default stream (id 0), and the stream its work goes on now |
| `on(s, work)` | runs `work()` with `s` as the current stream of its device, then puts the old one back |
| `capture(s, work)` | a `Graph` of the GPU work `work()` sends, recorded on `s` instead of run (the rules are under Streams and graphs in the language reference) |
| `event(device)` | a new `Event`, to record on the device's streams |
| `empty_f32(shape, device)`, `empty_bf16(shape, device)`, `empty_f8e4m3(shape, device)` | a new tensor on `device` (`"cpu"` or `"cuda:N"`) whose elements are not set: on the CPU they are 0, on a GPU whatever the memory held. For results a kernel writes in full |
| `zeros_like_f32(t)`, `zeros_like_f64(t)` | a tensor of zeros shaped like `t` on its device, cleared on the current stream |
| `copy_f32(dst, src)`, `copy_f64(dst, src)` | copies `src` (on the CPU or the same GPU) into the GPU tensor `dst`, which has the same shape |
| `s.device()`, `s.sync()`, `s.record(e)`, `s.wait(e)`, `s.capture(work)` | a stream's device; wait for it; mark `e` at this point of it; make what is sent next wait for `e`; `capture(s, work)` |
| `e.sync()`, `e.done()`, `e.ms_since(start)` | wait for an event; whether it is done, without waiting; milliseconds of GPU time from `start` to it |
| `g.replay()`, `g.replay_on(s)`, `g.release()` | run a graph on the current stream of its GPU, or on `s`; free it and the tensors it kept |

The compiler adds `std.gpu` to every program that uses the GPU, whether or not it imports it, so that the matmul
kernels are there. Streams, events and graphs are designed in [decision 0015](../decisions/0015-streams-graphs.md).

## std.nn

Forward kernels for the layers of transformer models, with PyTorch's definitions (decision 0014). Each
function takes contiguous `Tensor<f32>` values on the CPU or on one GPU and returns a new tensor on the same device;
the kernels run where the tensors are.

| Function | Result |
|---|---|
| `rms_norm(x, w, eps)` | `x / sqrt(mean(x^2) + eps) * w` over the last axis |
| `silu_mul(g, u)` | `silu(g) * u` elementwise |
| `swiglu(h, wg, wu, wd)` | `silu_mul(h.matmul(wg), h.matmul(wu)).matmul(wd)` |
| `rope_tables(T, hd, base)` | `[cos, sin]`, each `[T, hd / 2]`, worked out in `float` and rounded to `f32`, on the CPU |
| `apply_rope(x, cos, sin)` | rotary embedding on `x` `[B, T, H, hd]`, rotating the first half of each head against the second |
| `softmax(x)` | softmax over the last axis |
| `causal_softmax(s, scale)` | softmax of `scale * s` over `[..., T, T]` scores, with each query's later keys at 0 |
| `causal_attention(q, k, v)` | causal attention on `[B, H, T, hd]`; builds the whole score matrix, so for short sequences |
| `transpose_last(x)` | `x` with its last two axes swapped, as a new contiguous tensor (on a GPU, `t.transpose` is a view, which GPU tensors cannot be) |

`tests/gpu/test_nn.py` checks each against a NumPy port of PyTorch's definitions on the CPU path.

### Fused products

Transformer layers' matrix products with the work before and after them in the same kernel, so each operand is read once and the
intermediate results never go to memory ([decision 0032](../decisions/0032-fused-matmul.md)). They run on the
tensor-core template of `gpu.matmul_bf16` (compute capability 8.0 or later on a GPU) and take its shapes: `a` is
`[m, k]` or `[B, m, k]`, the weight `[k, n]` or `[B, k, n]`. Each gives the same bits as the unfused steps it
replaces, with `gpu.matmul_bf16` as the product.

| Function | Result |
|---|---|
| `norm_matmul(x, g, w, eps)` | `rms_norm(x, g, eps).bf16().matmul(w)`, `x` in `f32` |
| `norm_swiglu(x, g, wg, wu, eps)` | `silu_mul_bf16(h.matmul(wg), h.matmul(wu))` with `h = rms_norm(x, g, eps).bf16()` |
| `swiglu_matmul(h, wg, wu)` | `silu_mul_bf16(h.matmul(wg), h.matmul(wu))` |
| `matmul_bias(a, w, bias)` | `a @ w + bias` with `bias` an `f32` `[n]`, rounded once to `bf16` |
| `matmul_add(a, w, res)` | `res + (a @ w).bf16()` in `f32`: a product added to an `f32` residual stream |
| `silu_mul_bf16(g, u)` | `silu(g)` rounded to `bf16`, times `u`, rounded again: PyTorch's roundings under bf16 autocast |

### FP8 head

Tensorwise FP8 training's head in Neuralese ([decision 0033](../decisions/0033-fp8-head.md)): tensorwise scales and a product of
`f8e4m3` tensors with a `bf16` result, on tensor cores (compute capability 8.9 or later on a GPU).

| Function | Result |
|---|---|
| `quantize_e4m3(x)` | an `Fp8` with `q`, `x / scale` clamped to +-448 in `f8e4m3`, and `scale`, `max(amax(abs(x)), 1e-12) / 448` as a 1-element `f32` tensor on `x`'s device |
| `fp8_matmul_t(a, b)` | `(a.q @ b.q^T) * a.scale * b.scale` in `bf16`, for `a.q` `[m, k]` and `b.q` `[n, k]`, the weight's layout in `fp8.py` |
## std.dist

Collectives between processes, one per rank (one per GPU), in place of `torch.distributed` (see
[decision 0013](../decisions/0013-collectives.md)). Start the ranks with `nlsc launch N FILE [ARGS...]` or
`neuralese launch -n N FILE [ARGS...]`; a program started on its own is a group of one.

```
import std.dist

fn main() -> int {
    let g = dist.init().unwrap()                          # reads NLS_RANK, NLS_WORLD, NLS_LOCAL_RANK, NLS_DIST_ID
    let x = Tensor.arange(g.size() * 2).f32()
    let y = g.all_to_all_f32(x)                           # block j of axis 0 goes to rank j
    let s = g.all_reduce_f32(y, dist.Op.Sum)
    print(g.rank(), s.to_list())
    return 0
}
```

| Function or method | Result |
|---|---|
| `init() -> Result<Group, str>` | joins the group; an error names a bad environment variable |
| `g.rank()`, `g.size()`, `g.local_rank()` | this rank, the number of ranks, the rank on this machine |
| `g.gpu()` | `"cuda:"` and the local rank: the GPU this rank uses |
| `g.all_to_all_<t>(x)` | axis 0 of `x` split into `size()` equal blocks; block `j` goes to rank `j`, and block `j` of the result came from rank `j`. `<t>` is any element type with a byte size (`f32`, `f64`, `i32`, `i64`, `f16`, `bf16`, `f8e4m3`, `f8e5m2`, `i8`, `u8`) |
| `g.all_reduce_<t>(x, op)` | every rank's `x` combined with `dist.Op.Sum`, `Max` or `Min`, the same on every rank. `<t>` is `f32`, `f64`, `i32`, `i64`, `f16` or `bf16` |
| `g.all_gather_str(s) -> [str]` | every rank's `s`, in rank order |
| `g.barrier()` | every rank reaches it before any goes on |
| `g.gpu_library()` | what GPU collectives run on (`"NCCL 2.21.5"`, `"std.dist p2p (GPU to GPU)"`, `"std.dist staged (through the CPU)"`); before the first GPU collective, what this rank would bring |

Every rank must make the same calls in the same order with the same shapes and element types; when one does not,
every rank stops with a message that says which call differs. A rank that ends, or a wait longer than
`NLS_DIST_TIMEOUT` seconds (600 by default), stops the others too. On the CPU, results are exact: an all-reduce
combines in rank order, `f16` and `bf16` in `f32` rounded once, an integer sum that overflows stops the program, and
NaN wins in `Max` and `Min`.

Tensors on a GPU go through one of three transports, which `NLS_DIST_GPU` picks: `p2p` (ours: the ranks share GPU
memory and copy GPU to GPU, combining on the GPU in rank order, so the results are the CPU's), `staged` (ours: through
the CPU, for machines where GPUs cannot share memory, such as WSL) or `nccl` (NVIDIA's NCCL, which combines in its own
order and wraps integer sums). Unset or `auto` takes NCCL when every rank finds it, then p2p, then staged.
Our transports move a large message in pieces of at most `NLS_DIST_CHUNK` bytes (4 MiB by default, at least 256),
so a collective needs about `2 * (ranks + 1)` pieces of shared memory per rank rather than the whole message. Every
rank must set the same value.

On several machines, the ranks talk over TCP. Set `NLS_DIST_ADDR` to rank 0's `host:port`, the same on every rank:
rank 0 listens there, the others connect to it (retrying until `NLS_DIST_TIMEOUT`), and then every pair of ranks
opens its own connection. CPU tensors then go through the `tcp` transport and GPU tensors through `staged` or `nccl`
(`p2p` shares GPU memory, so it needs one machine). `NLS_DIST_TRANSPORT` names the CPU transport (`shm` or `tcp`);
unset, it is `tcp` with `NLS_DIST_ADDR` and `shm` without. Every rank checks with rank 0 that it was started with the
same `NLS_WORLD`, `NLS_DIST_CHUNK` and (when set) `NLS_DIST_ID`. TCP also works on one machine, which is how it is
tested.

Any other name in `NLS_DIST_TRANSPORT` is a plugin: a shared library built against
`src/neuralese/runtime/nls_dist_plugin.h` that moves CPU tensors, and staged GPU tensors, for a network std.dist has
no transport of its own for (InfiniBand or RoCE, for example). std.dist opens `NLS_DIST_PLUGIN` when it is set, or
else `libnls_dist_NAME.so` from the library path, at the first collective, and keeps the group, the call check and
the barrier itself. A plugin needs `NLS_DIST_ADDR`: it sets itself up over the TCP connections. The header says what
a plugin gets (the rank, the group's size, a gather and a swap over the control connections, std.dist's reductions and
its pairwise algorithms) and what it gives (`all_to_all` and `all_reduce`); `tests/collectives/plugin_gather.c` is a
small one.

## std.launch

`launch.run(n, argv) -> int` starts `argv` as ranks 0 to `n - 1` and waits for them; it is what `nlsc launch` runs.
`launch.run_nodes(n, nodes, node, addr, argv)` starts this machine's `n` ranks of a group on `nodes` machines: on
machine `node` they are ranks `node * n` to `node * n + n - 1`, and they get `NLS_DIST_ADDR=addr`. Run it on every
machine with the same `addr` (machine 0's address and a free port):

```
nlsc launch 8 --nodes 2 --node 0 --addr 10.0.0.1:29500 train.nls      # on 10.0.0.1
nlsc launch 8 --nodes 2 --node 1 --addr 10.0.0.1:29500 train.nls      # on the second machine
```

`neuralese launch -n 8 --nodes 2 --node 1 --addr 10.0.0.1:29500 train.nls` does the same.
When a rank ends with a nonzero code, the others are sent SIGTERM and, two seconds later, SIGKILL, and `run` returns
that code. A rank's output is written a line at a time once it joins the group, so a stopped rank keeps its lines.

## std.kernels

Runs a tensor kernel program (docs/reference/kernels.md) natively from a program. `kernels.compile_c(source)` takes
the C that `neuralese c kernel.nls` writes, builds it into a shared library with the system C compiler (`cc`, or
`$CC`; `-O3 -march=native -fopenmp`) under `kernels.cache_dir()` (`$NEURALESE_CACHE`, or `neuralese-cache` in the
temporary directory), named by the hash of the source so it builds once, and opens it. `kernels.load(so)` opens one
already built.

```
import std.kernels

fn main() {
    let k = kernels.compile_c(source).unwrap()
    for a in k.inputs { print(a.name, a.shape) }        # what it takes, in order
    let out = k.run({"x": x, "w": w}).unwrap()         # {name: Tensor<f32>}, one entry per output
    k.close()
}
```

`k.run(inputs)` broadcasts each input to its shape (a scalar, or size-1 axes) and returns an error for a missing input,
a shape that does not broadcast, or the program's own stop (a gather index out of range, a failed collective and so
on). A program that uses `all_to_all` or `all_reduce_sum` runs in std.dist's group: under `neuralese launch -n N`,
each rank's program exchanges with the others'; started on its own, it is a group of one.

## std.kplan

Runs a tensor kernel program on a GPU from the plan that `neuralese plan kernel.nls -o plan.json` writes
([decision 0025](../decisions/0025-kernel-plans-on-the-gpu.md)). `kplan.load(text, device, group)` takes the plan's
JSON, a device (`"cuda:N"`, or `"cpu"` to run the same kernels on the CPU) and a std.dist group for the collectives,
and makes its buffers on the device.

```
import std.dist
import std.fs
import std.kplan

fn main() {
    let g = dist.init().unwrap()
    var p = kplan.load(fs.read("step.json").unwrap(), g.gpu(), g).unwrap()
    for a in p.inputs { print(a.name, a.shape) }          # what it takes, in order
    let out = p.run({"x": x, "w": w}).unwrap()           # {name: Tensor<f32>}, on the CPU
}
```

`p.run(inputs)` copies each input to the device, broadcast to its shape, runs the program and returns the outputs on
the CPU. It returns an error for a missing input, a shape that does not broadcast, a negative loop count or a gather
index out of range; `load` does for an `all_to_all` axis that does not divide by the number of ranks. Results match
`neuralese run` to about one unit in the last place.

To launch fewer kernels ([decision 0036](../decisions/0036-fast-kernel-plans.md)), `load` groups elementwise
operations over the same shape into one launch each, makes reshapes views and fills of a number once, and on a GPU
records the passes of a loop as CUDA graphs, in pieces between the collectives. The results are the same bits as
without these. A matrix product of two bf16 values whose result only `bf16` reads, as bf16 programs write it,
runs on tensor cores through `gpu.matmul_bf16` on a GPU of compute capability 8.0 or later, and the same way on the
CPU: the result is the same up to the order of the sums. `NLS_KPLAN_FUSE=0`, `NLS_KPLAN_GRAPHS=0` and
`NLS_KPLAN_BF16=0` turn these off; `kplan.load_with(text, device, group, kplan.Opts { fuse: true, graphs: false,
bf16: true })` chooses directly (`kplan.opts()` reads the three variables), and `p.summary()` gives the counts, for
example `operations 59, launches 27, fused kernels 7 (35 operations), views 1, made at load 3, bf16 products 0,
graphs 0`. Training programs run this way.

## std.npy

NumPy's `.npy` files as tensors. `npy.read_f32(path)` reads little-endian `f4`, `f8`, `f2`, `i8`, `i4`, `i1`, `u1`
and `b1` arrays, in C or Fortran order, converted to `Tensor<f32>` as `np.asarray(a, dtype=np.float32)` converts
them. `npy.write_f32(path, t)` writes what `np.save` writes for a float32 array, byte for byte. `npy.decode_f32(b)`
and `npy.encode_f32(t)` do the same with `bytes`, and `npy.header(b)` gives the header (`descr`, `fortran`, `shape`,
`data_at`). Other element types and big-endian files are an error that names the type.

## std.json

Reading and writing JSON (RFC 8259).

```
import std.json

fn main() {
    let v = json.parse("{\"name\": \"Ama\", \"langs\": [\"en\", \"tw\"]}").unwrap()
    print(v.get("name").unwrap().as_str(), v.find("langs.1").unwrap().as_str())   # Some("Ama") Some("tw")
    print(json.stringify(v))                                                       # {"name":"Ama","langs":["en","tw"]}
}
```

A value is the enum `Json`: `Null`, `Bool(bool)`, `Int(int)`, `Float(float)`, `Str(str)`, `Arr([Json])` or
`Obj({str: Json})`. Objects keep their keys in the order they were read or added, and a repeated key keeps its last
value. A whole number that fits in an `int` is read as `Int`; any other number is a `Float`.

| Function | Result |
|---|---|
| `parse(s: str) -> Result<Json, str>` | the value in `s`, or an error with the line and column, such as `line 1, column 4: expected a value` |
| `stringify(v: Json) -> str` | compact JSON with no spaces |
| `pretty(v: Json, indent: int) -> str` | JSON with one value per line, indented by `indent` spaces a level |
| `quote(s: str) -> str` | `s` as a JSON string literal, quotes and escapes included |
| `max_depth() -> int` | 512: arrays and objects nested deeper are refused, so a hostile document cannot exhaust the stack |

| Method on `Json` | Result |
|---|---|
| `get(key) -> Option<Json>` | the value under `key` in an object |
| `at(i) -> Option<Json>` | the element at `i` in an array |
| `find(path) -> Option<Json>` | the value at a path of keys and indexes: `"users.0.name"` |
| `as_bool`, `as_int`, `as_float`, `as_str`, `as_list`, `as_map` | the contents as an `Option`; `as_int` also takes a `Float` with no fraction, and `as_float` an `Int` |
| `is_null() -> bool` | whether it is `Null` |
| `len() -> int` | the elements of an array or keys of an object; 0 for anything else |

`Json` implements `Eq`: `==` compares deeply, ignores the order of object keys and treats `Int(1)` and `Float(1.0)`
as equal. Strings are UTF-8 in both directions; `\u` escapes, surrogate pairs included, are decoded, and control
characters are escaped when writing. NaN and infinity have no JSON form and are written as `null`.

### Typed reading and writing

A type that implements `Encode` and `Decode` is written and read straight from its fields, with no `Json` tree in
between. `@derive` writes both impls from the declaration:

```
import std.json

@derive(json.Encode, json.Decode)
struct Point { x: int, y: int }

@derive(json.Encode, json.Decode)
struct Order {
    @json("order_id") id: int          # the member's name in the JSON text
    points: [Point]
    note: Option<str>                  # null when written; None when null or missing
    by_tag: {str: [int]}
    @json(skip) cache: int             # neither written nor read; 0 after reading
    @json(default) retries: int        # may be missing; 0 then
}

fn main() {
    let text = json.encode(Point { x: 1, y: 2 })                # {"x":1,"y":2}
    let p: Result<Point, str> = json.decode(text)
    let ps: Result<[Point], str> = json.decode_list("[{\"x\": 1, \"y\": 2}]")
}
```

A derived struct is an object with a member per field, in declaration order. Reading takes the members in any order,
skips ones the struct does not have, keeps the last of a repeated one, and fails with `missing field "name"` when a
member is absent, except `Option` fields (`None`) and `@json(default)` ones. Field types can be `int`, `float`, `bool`,
`str`, any type with the trait (a generic struct gets it when its parameters have it), and lists, maps with `str`
keys and `Option`s of those. `bytes`, functions and maps with other keys are refused at compile time.

A derived enum follows serde's default form: a variant with no values is its name as a string, a variant with one
value is `{"Name": value}`, and one with more is `{"Name": [a, b]}`. `@json("name")` renames a variant. An unknown
variant name is an error that lists the ones the enum has.

| Field attribute | Effect |
|---|---|
| `@json("name")` or `@json(rename = "name")` | the member's name in the JSON text |
| `@json(skip)` | not written or read; the field gets its empty value (0, false, "", empty list or map, `None`) |
| `@json(default)` | may be missing when read; the field then gets its empty value |

The impls can also be written by hand, for a JSON shape the derive does not make; the `Encoder` and `Decoder`
methods below are what the derived code calls.

| Function | Result |
|---|---|
| `encode(v: T) -> str`, `encode_list(xs: [T]) -> str` | compact JSON for a `T: Encode`, or an array of them |
| `decode(s: str) -> Result<T, str>`, `decode_list(s: str) -> Result<[T], str>` | the `T: Decode` in `s`, or an array of them, or the first error with its line and column |
| `write_list(e: Encoder, xs: [T])`, `read_list(d: Decoder) -> [T]` | an array inside an `encode` or `decode` |
| `read(d: Decoder) -> T` | one `T` inside a `decode`, for a `T` the code cannot name (write the type where it goes) |

`Encoder` methods: `begin_object`, `end_object`, `begin_array`, `end_array`, `key(k)`, `int(n)`, `float(f)`,
`str(s)`, `bool(b)`, `null()` and `text()`. They follow the shape of the document; the commas are written for you.

`Decoder` methods: `begin_object` and `more_in_object()` (true while another member follows; call `key()` next),
`begin_array` and `more_in_array()`, `int()`, `float()` (any number), `str()`, `bool()`, `null()` (reads a `null`
when one is next and returns whether it did), `skip()` (one value of any kind, such as a member the type does not
have), `peek()` (the next character without reading it, -1 at the end), `fail(message)` (stop with an error of your
own, such as a value out of range), `missing(field)`, `failed()` and `error()`. A decoder stops at the first thing that does not fit, such as a string where an int
should be; every call after that returns an empty value, and `decode` returns the error. `int`, `float`, `bool` and
`str` implement both traits.

## std.time

Dates and times in UTC, ISO 8601 and durations.

```
import std.time

fn main() {
    let t = time.parse("2026-12-13T08:30:05.25+02:00").unwrap()
    print(time.format(t), time.weekday_name(t))       # 2026-12-13T06:30:05.250Z Sunday
    print(time.format_duration_ms(3723004))           # 1h 2m 3.004s
}
```

`DateTime` is a struct with `year`, `month` (1 to 12), `day`, `hour`, `minute`, `second` and `ms`, always in UTC.
It implements `Eq` and `Ord`, so times compare with `==` and `<` and sort with `std.lists.sorted`. Dates use the
proleptic Gregorian calendar from year 1 to 9999.

| Function | Result |
|---|---|
| `now() -> DateTime`, `now_ms() -> int` | the current time; milliseconds since 1970-01-01 UTC |
| `monotonic_ns() -> int` | a clock that never goes back, in nanoseconds, for measuring intervals |
| `from_unix_ms(ms) -> DateTime`, `to_unix_ms(t) -> int` | conversion from and to milliseconds since 1970; negative values are before 1970 |
| `add_ms(t, ms) -> DateTime` | `t` moved by `ms` milliseconds, across days, months and years |
| `parse(s) -> Result<DateTime, str>` | ISO 8601: `2026-12-13`, `2026-12-13T08:30`, `2026-12-13 08:30:05.25Z`, `2026-12-13T08:30:05+02:00`, `...-0530`, `...+05`; an offset is converted to UTC, and no offset means UTC |
| `format(t) -> str`, `format_date(t) -> str` | `2026-12-13T06:30:05.250Z`; `2026-12-13` |
| `weekday(t) -> int`, `weekday_name(t) -> str` | 0 for Monday to 6 for Sunday; `Monday` to `Sunday` |
| `day_of_year(t) -> int` | 1 to 366 |
| `is_leap(year) -> bool`, `days_in_month(year, month) -> int` | |
| `format_duration_ms(ms) -> str` | `250ms`, `1m 0s`, `1h 2m 3.004s` |

A bad date or time gets an error that says what is wrong: `February 2023 has no day 29`,
`the time 25:00:00 is not valid`, `at character 7 of 2026-1-01: expected 2 digits for the month`.

## std.path

File paths as text, with `/` as the separator. Nothing here touches the file system; `std.fs` does.

| Function | Result |
|---|---|
| `join(a, b) -> str`, `join_all(parts) -> str` | the parts with one `/` between them; an absolute part replaces what came before |
| `is_abs(p) -> bool` | whether `p` starts with `/` |
| `base(p) -> str`, `dir(p) -> str` | the last part and what comes before it: `c.txt` and `a/b` for `a/b/c.txt`; `dir("c.txt")` is `.` |
| `ext(p) -> str`, `stem(p) -> str` | `.gz` and `a.tar` for `a.tar.gz`; a name that starts with a dot, like `.bashrc`, has no extension |
| `with_ext(p, e) -> str` | `p` with its extension replaced; `e` may be `""` to remove it |
| `parts(p) -> [str]` | the non-empty parts: `["usr", "lib"]` for `/usr//lib/` |
| `normalize(p) -> str` | `.` dropped, `..` applied and repeated slashes collapsed: `a/c/d` for `a/./b/../c//d/` |
| `relative(from, to) -> Option<str>` | the path to `to` from the directory `from`: `Some("../../d")` from `/a/b/c` to `/a/d`; `None` when one is absolute and the other is not |

## std.fs

| Function | Result |
|---|---|
| `read(path) -> Result<str, str>` | the whole file |
| `read_lines(path) -> Result<[str], str>` | the lines, without `\n`, every `\r` removed |
| `write(path, data) -> Result<int, str>` | replaces the file (creating it); the number of bytes written |
| `append(path, data) -> Result<int, str>` | adds to the end (creating it) |
| `exists(path) -> bool`, `is_dir(path) -> bool`, `is_file(path) -> bool` | `is_file` is true for a regular file, following links |
| `size(path) -> Result<int, str>` | size in bytes |
| `list(path) -> Result<[str], str>` | the names in a directory, sorted, without `.` and `..` |
| `mkdir(path) -> Result<int, str>` | creates the directory and any missing parents |
| `remove(path) -> Result<int, str>` | removes a file or an empty directory |
| `rename(from, to) -> Result<int, str>` | moves a file or directory |
| `touch(path) -> Result<int, str>` | sets an existing file's access and modification times to now |
| `join(a, b) -> str` | `a/b`, without doubling the slash |

## std.io

Buffered files and the standard streams, for reading and writing in pieces: line by line, in chunks, or as `bytes`.
Each file has a 64 KiB buffer, so many small writes cost one system call per 64 KiB.

```
import std.io

fn main() {
    let src = io.open("in.txt").unwrap()
    let out = io.create("out.txt").unwrap()
    var line = src.read_line().unwrap()
    while line.is_some() {
        out.write_line(line.unwrap().upper()).unwrap()
        line = src.read_line().unwrap()
    }
    out.close().unwrap()
}
```

| Function | Result |
|---|---|
| `open(path) -> Result<File, str>` | opens a file for reading |
| `create(path) -> Result<File, str>` | opens a file for writing, creating or emptying it |
| `append(path) -> Result<File, str>` | opens a file for writing at its end, creating it if needed |
| `stdin()`, `stdout()`, `stderr() -> File` | the standard streams |
| `copy(src, dst) -> Result<int, str>` | copies everything left in `src` to `dst` in 64 KiB pieces; the number of bytes |

| Method on `File` | Result |
|---|---|
| `read(n) -> Result<bytes, str>` | up to `n` bytes; fewer than `n` is not the end of the file, an empty result is |
| `read_exact(n) -> Result<bytes, str>` | exactly `n` bytes; an error if the file ends first |
| `read_all() -> Result<bytes, str>` | everything left |
| `read_str() -> Result<str, str>` | everything left as text; an error unless it is valid UTF-8 |
| `read_line() -> Result<Option<str>, str>` | the next line without `\n` or `\r\n`, or `None` at the end; a last line with no `\n` still counts |
| `lines() -> Result<[str], str>` | every line left |
| `each_line(f) -> Result<int, str>` | calls `f(line)` for each line left without keeping them; the number of lines |
| `write(b)`, `write_str(s)`, `write_line(s) -> Result<int, str>` | writes bytes, text, or text and `\n`; the number of bytes |
| `flush() -> Result<int, str>` | sends what waits in the buffer to the operating system |
| `seek(pos)`, `seek_by(delta)`, `seek_end(delta) -> Result<int, str>` | moves from the start, the current position or the end; the new position (`seek_by(0)` is the current one) |
| `close() -> Result<int, str>` | flushes and closes; the standard streams are flushed and stay open |

Files open for writing are flushed when the program ends, by returning from `main`, by `exit()` or by a panic. `close()`
flushes earlier and is where a late write error (a full disk, for example) is reported. A `File` is a small handle:
copies refer to the same open file, and using any of them after `close()` is the error `file is closed`, never
another file that reused the slot. Reading a file opened for writing, or the other way round, is an error value too.
`stdout()` and `stderr()` share their buffers with `print()`, so output keeps its order. `stdin()` has a buffer of its
own: read standard input with `std.io` or with `input()`, not both. Lines are returned as read, without a UTF-8 check,
like `fs.read`; `read_str` checks. One file is meant to be used by one thread at a time.

## std.crypto

Cryptographic building blocks on `bytes`, the groundwork for post-quantum TLS. Each function is checked against
published test vectors and runs in time that depends only on the lengths of its inputs, so it is safe on secrets.

AES-GCM uses the processor's AES and carry-less multiply instructions on x86-64 when it has them, and constant-time
portable code otherwise. The portable AES is slow (about 3 MB/s, against about 250 MB/s for ChaCha20-Poly1305), so on
machines without those instructions prefer `ChaCha20Poly1305`. `NEURALESE_CRYPTO_PORTABLE=1` forces the portable code.

The signature checks only verify. Their inputs are all public, so they take variable time; the arithmetic is in the C
runtime and the RSA padding checks and DER parsing are in Neuralese. Checked against RFC 8032, the Wycheproof
vectors for each function, and signatures from OpenSSL.

| Function | Result |
|---|---|
| `aes_hardware() -> bool` | true when AES-GCM runs on the processor's AES instructions; `std.tls` puts ChaCha20-Poly1305 first when it does not |
| `random_bytes(n) -> bytes` | `n` bytes from the operating system's cryptographic random source (`getrandom` on Linux); the program stops if there is none |
| `sha3_224(b)`, `sha3_256(b)`, `sha3_384(b)`, `sha3_512(b) -> bytes` | SHA-3 digests (FIPS 202) |
| `shake128(b, n)`, `shake256(b, n) -> bytes` | `n` bytes of SHAKE output (FIPS 202) |
| `sha256(b)`, `sha384(b)`, `sha512(b) -> bytes` | SHA-2 digests (FIPS 180-4) |
| `Hash` | `Sha256`, `Sha384`, `Sha512`, with `.digest(b)`, `.size()` (digest bytes) and `.block_size()` |
| `hmac(h, key, msg) -> bytes`, `hmac_verify(h, key, msg, tag) -> bool` | HMAC (RFC 2104) with hash `h`; `hmac_verify` compares in constant time |
| `hkdf_extract(h, salt, ikm) -> bytes` | HKDF-Extract (RFC 5869); an empty salt means `h.size()` zero bytes |
| `hkdf_expand(h, prk, info, n) -> Result<bytes, str>` | HKDF-Expand: `n` bytes, at most `255 * h.size()` |
| `pbkdf2(h, password, salt, iterations, n) -> Result<bytes, str>` | PBKDF2 (RFC 8018) with HMAC-`h`: `n` bytes; for protocols that need it, such as SCRAM. For storing new passwords prefer a memory-hard function |
| `Aead` | `Aes128Gcm`, `Aes256Gcm`, `ChaCha20Poly1305`, with `.key_size()` (16 or 32), `.nonce_size()` (12) and `.tag_size()` (16) |
| `alg.seal(key, nonce, aad, plaintext) -> Result<bytes, str>` | the ciphertext with the 16-byte tag appended (AES-GCM: SP 800-38D; ChaCha20-Poly1305: RFC 8439); an error for a key or nonce of the wrong size. Never seal twice with the same key and nonce |
| `alg.open(key, nonce, aad, sealed) -> Result<bytes, str>` | the plaintext, or an error if the tag does not match (any change to the ciphertext, tag, nonce or `aad`) |
| `ed25519_verify(public, message, signature) -> bool` | Ed25519 (RFC 8032), cofactorless with S below the group order, as in Go and BoringSSL |
| `Curve` | `P256`, `P384`, with `.size()` (bytes in a coordinate) |
| `ecdsa_verify(curve, public, digest, signature) -> bool` | ECDSA (FIPS 186-5); `public` is `04 || x || y`, `digest` the message's hash (its leftmost `curve.size()` bytes are used), `signature` DER, as in TLS and X.509; both `s` and `n - s` verify |
| `ecdsa_verify_rs(curve, public, digest, r, s) -> bool` | the same with `r` and `s` as big-endian bytes |
| `ecdsa_public(curve, private) -> Result<bytes, str>` | the public key `04 || x || y` for a private scalar (big-endian, `1 <= d < n`); P-256 only so far |
| `ecdsa_sign(curve, private, digest) -> Result<bytes, str>` | a DER signature; the nonce is RFC 6979 with 32 random bytes mixed in, and the arithmetic on the key and nonce runs in constant time; P-256 only so far |
| `ecdsa_sign_rs(curve, private, digest) -> Result<bytes, str>` | the same as `r || s`, 64 bytes |
| `ecdsa_sign_deterministic(curve, private, digest) -> Result<bytes, str>` | the RFC 6979 signature `r || s` with nothing random mixed in, for test vectors |
| `p256_private() -> bytes` | a new P-256 private key: 32 random bytes between 1 and the group order |
| `p256_ecdh(private, public) -> Result<bytes, str>` | ECDH on P-256 (secp256r1): the 32-byte x coordinate of `private` times the peer's point `public` (`04 || x || y`); a point not on the curve is refused. Constant time in `private` |
| `rsa_pkcs1_verify(h, n, e, message, signature) -> bool` | RSASSA-PKCS1-v1_5 (RFC 8017) with hash `h`; `n` and `e` are big-endian, moduli of 512 to 4096 bits |
| `rsa_pss_verify(h, n, e, message, signature) -> bool` | RSASSA-PSS with MGF1 over `h` and a salt as long as the digest, the form TLS 1.3 uses |
| `mgf1(h, seed, n) -> bytes`, `bit_length(n) -> int` | MGF1 mask output; the bit length of a big-endian number |
| `x25519_private() -> bytes` | a new X25519 private key: 32 random bytes |
| `x25519_public(private) -> Result<bytes, str>` | its 32-byte public key |
| `x25519(private, public) -> Result<bytes, str>` | the 32-byte shared secret (RFC 7748); an error for keys that are not 32 bytes and for a public key of small order, whose result would be all zeros |
| `x25519_raw(k, u) -> bytes` | the RFC 7748 function with no check on the result, for test vectors |
| `mlkem768_keygen() -> MlKemKeys` | a new ML-KEM-768 key pair (FIPS 203): `encaps` (1184 bytes, public) and `decaps` (2400 bytes, secret) |
| `mlkem768_encaps(encaps) -> Result<MlKemSent, str>` | a fresh `shared` secret (32 bytes) and the `ciphertext` (1088 bytes) that carries it; an error for an invalid key |
| `mlkem768_decaps(decaps, ciphertext) -> Result<bytes, str>` | the shared secret; a tampered ciphertext gives a different, unpredictable secret rather than an error |
| `mlkem768_keygen_from(d, z)`, `mlkem768_encaps_from(encaps, m)` | the same from given 32-byte seeds, for test vectors |
| `mlkem768_encaps_key_ok(k)`, `mlkem768_decaps_key_ok(k) -> bool` | the key checks of FIPS 203 sections 7.2 and 7.3 |

## std.data

Tables of typed columns, read from CSV or from `.nld` files, for loading training data
([decision 0010](../decisions/0010-data-loading.md)). A column has a name, an element type (`i64`, `i32`, `f64`, `f32`
or `str`) and a shape per row (`[]` for one value per row, `[784]` for a flattened image). A `Table` is a handle like a
`std.io` file: copies refer to the same table, and `close()` frees it early.

```
import std.data

let t = data.read_csv("train.csv")?                        # types found from the values
let x = t.group(["p0", "p1", "p2"], "pixels", "f32")?      # three columns become one shaped [3] column
let _ = x.write("train.nld")?
let d = data.open("train.nld")?                            # memory-mapped, nothing read yet
print(d.rows(), d.columns(), d.shape("pixels")?)
```

| Function | Result |
|---|---|
| `read_csv(path) -> Result<Table, str>` | a CSV file with a header line. A column is `i64` if every value is an integer, `f64` if every value is a number, `str` otherwise |
| `read_csv_with(path, Csv { sep, types }) -> Result<Table, str>` | the same with a one-character separator (`""` for `,`) and each column's type in order (`""` to find it); `types: []` finds every type |
| `open(path) -> Result<Table, str>` | a `.nld` file, or a directory written by `write_shards`, memory-mapped |
| `open_read(path) -> Result<Table, str>` | the same, read with `pread` instead of mapping |
| `convert_csv(src, dst) -> Result<int, str>` | read a CSV and write it as `.nld`; the number of rows |

| Method | Result |
|---|---|
| `rows() -> int`, `columns() -> [str]`, `parts() -> int` | the number of rows, the column names, the number of files behind the table |
| `dtype(col) -> Result<str, str>`, `shape(col) -> Result<[int], str>` | a column's element type and shape per row |
| `ints(col)`, `floats(col)`, `strs(col)` | every value of the column as a list (a shaped column gives each row's values in turn); `ints` needs `i64` or `i32`, `floats` needs `f64` or `f32` |
| `ints_range(col, start, end)` and the same for floats and strs | the values of rows `start` up to `end` |
| `int_at(col, row)`, `float_at(col, row)`, `str_at(col, row)` | one value |
| `select(cols) -> Result<Table, str>` | a new table with these columns in this order |
| `cast(col, dtype) -> Result<Table, str>` | a new table with one number column converted (ints to any number type, floats to `f64` or `f32`) |
| `group(cols, name, dtype) -> Result<Table, str>` | a new table where these number columns are one column of type `dtype`, shaped `[their values per row]`, in the place of the first |
| `write(path) -> Result<int, str>` | write as one `.nld` file (through a temporary name, then renamed) |
| `write_shards(dir, rows_per_shard) -> Result<int, str>` | write as numbered `.nld` files plus `dataset.json`; the number of shards |
| `close()` | free the table now |

CSV follows RFC 4180: double-quoted fields may hold separators, line ends and doubled quotes; `\n` and `\r\n` line
ends; blank lines are skipped; a UTF-8 byte order mark is ignored. Numbers are parsed exactly: a decimal is rounded to
the nearest `f64`, the value `float()` gives. An empty value in a number column is an error naming the line and the
column, as is a line with the wrong number of fields. Files over 1 MB are parsed in pieces on up to 8 threads
(`NEURALESE_DATA_THREADS` sets the number).

`.nld` files are columnar and uncompressed, with every column aligned to 4096 bytes, so a column is read in place.
Opening a file checks its header (magic, version, checksum) and that every column fits in the file, so a damaged or
truncated file is an error when it is opened.

### Loaders: batches as tensors

```
var o = data.options()
o.shuffle = true
o.seed = 42
let loader = data.loader(d, 256, o)?
for epoch in 0..10 {
    loader.start(epoch)
    for i in 0..loader.batches() {
        let b = loader.batch(i)?
        let x: Tensor<f32> = b.f32("pixels")?      # shape [256, 3]
        let y: Tensor<i64> = b.i64("label")?       # shape [256]
    }
}
```

| | |
|---|---|
| `data.options() -> Options` | the defaults: in order, seed 0, one worker per processor (at most 8), prefetch twice the workers, every number column |
| `data.loader(table, batch_size, options) -> Result<Loader, str>` | a loader over the table's number columns |
| `loader.start(epoch)` | begin an epoch: its order of rows, and the workers start on its first batches |
| `loader.batches() -> int` | batches in an epoch (a short final batch counts unless `drop_last`) |
| `loader.batch(i) -> Result<Batch, str>` | batch `i`: rows `i * batch_size` up to `(i + 1) * batch_size` of the epoch's order |
| `b.f32(col)`, `b.f64(col)`, `b.i32(col)`, `b.i64(col)` | a column of the batch as a tensor shaped `[rows, the column's shape per row]` |
| `b.rows() -> int`, `b.index() -> int` | rows in the batch, and its number |
| `t.f32(col)` and the others, on a `Table` | a whole column as one tensor |
| `loader.close()` | stop the workers and free the loader |

`Options` fields: `shuffle`, `seed`, `workers` (`-1` for the default, `0` to gather each batch when it is asked for),
`prefetch` (`-1` for the default), `drop_last`, `columns` (empty for every number column) and `shard_shuffle`.

- The order of an epoch depends only on the seed, the epoch number and the table: a Fisher-Yates permutation driven by
  a counter-based generator (splitmix64), the same with any number of workers. `shard_shuffle: n` shuffles the
  order of a sharded dataset's files, then rows within each group of `n` files.
- Worker threads gather batches ahead of the loop into `prefetch` slots, in batch order. Taken in order, a batch is
  already gathered; any other batch is gathered when asked for.
- A batch's tensors own their memory (one copy from the file per batch). A `Batch` can be read until the loader's
  next `batch()` or `start()`; the tensors taken from it stay valid.
- An in-order loader asks the kernel to read ahead in large pieces (`MADV_SEQUENTIAL`, or `POSIX_FADV_SEQUENTIAL`
  for a table opened with `open_read`). A shuffled loader keeps normal read-ahead, and a reader thread reads the file
  ahead when it fits in half the free memory, or the next groups of files with `shard_shuffle`.
  `NEURALESE_DATA_READAHEAD=0` turns the reader thread off. `docs/performance.md` has the measurements: mapping is
  faster with the file in memory, `open_read` with `shard_shuffle` for datasets larger than memory.
- A loader keeps its table open; closing the table first is fine.

## std.base64

| Function | Result |
|---|---|
| `encode(b) -> str`, `decode(s) -> Result<bytes, str>` | Base64 (RFC 4648) with `=` padding; `decode` takes padded or unpadded text and skips whitespace |
| `encode_url(b)`, `decode_url(s)` | the URL-safe alphabet (`-` and `_`), without padding |

## std.der

A reader for ASN.1 DER, strict about the encoding: single-byte tags, shortest lengths, minimal integers.

| | |
|---|---|
| `read(b) -> Result<Element, str>` | the one element in `b` |
| `Reader.new(b)`; `.next()`, `.expect(tag)`, `.optional(tag)`, `.peek()`, `.done()`, `.finish()` | read elements in order; `optional` reads only if the tag matches; `finish` fails if anything is left |
| `.sequence() .set() .integer() .bit_string() .octet_string() .oid() .null()` | `expect` for the common tags (`oid` returns the dotted text) |
| `context(n)`, `context_primitive(n)` | the tags `[n]` constructed (`0xa0 + n`) and primitive (`0x80 + n`) |
| Element: `tag`, `.size()`, `.content()`, `.raw()`, `.reader()` | contents, the whole element, a reader over a constructed one |
| Element: `.small_int() .unsigned_bytes() .int_bytes() .boolean() .bit_bytes() .bit_flags() .oid() .text() .time()` | values; `time` gives seconds since 1970 from UTCTime or GeneralizedTime |

## std.x509

X.509 certificates for TLS clients. Keys: RSA (2048 to 4096 bits), ECDSA P-256 and P-384, Ed25519; signatures with
SHA-256/384/512 (SHA-1 is refused). Written in Neuralese on top of `std.der` and `std.crypto`.

| | |
|---|---|
| `parse(der) -> Result<Certificate, str>`, `parse_pem(text) -> Result<[Certificate], str>` | one certificate; every CERTIFICATE block in PEM text |
| `pem_blocks(text, label) -> Result<[bytes], str>` | the decoded blocks with that label |
| `system_roots() -> Result<[Certificate], str>` | the trusted roots from `SSL_CERT_FILE` or the system bundle (Debian, Red Hat, Alpine, macOS paths) |
| `verify(chain, roots, host, at) -> Result<int, str>` | checks a server chain (leaf first) for `host` at time `at` (seconds); returns the path length to a root |
| `matches_host(cert, host) -> bool`, `signed_by(cert, key) -> bool`, `ip_bytes(s)`, `now()` | host names against subjectAltName (wildcard as the whole leftmost label, IPv4 and IPv6); one signature check |
| `Certificate` | `raw tbs version serial signature_algorithm signature issuer subject subject_cn not_before not_after key dns_names ip_addresses is_ca max_path_len key_usage ext_key_usage unknown_critical` |
| `PublicKey` | `Rsa(n, e)`, `Ec(curve, point)`, `Ed25519(key)`, `Other(oid)` |

`verify` checks validity times, the server-auth extended key usage, key usage bits, basic constraints and path
length (trust anchors included), and refuses unknown critical extensions; name constraints are not implemented, so
a certificate that has them is refused. It matches names in subjectAltName only, never the common name. Revocation
(CRL, OCSP) is not checked.

## std.tls

A TLS 1.3 client and server (RFC 8446). Only TLS 1.3 is spoken.

```
import std.tls

fn main() {
    var conn = tls.connect("example.com", 443).unwrap()
    let _ = conn.write_str("GET / HTTP/1.1\r\nHost: example.com\r\nConnection: close\r\n\r\n").unwrap()
    print(conn.read_all().unwrap().to_str())
    conn.close()
}
```

**Key exchange.** The first ClientHello carries two key shares: X25519MLKEM768 (ML-KEM-768 and X25519 together,
so the session keys stay secret unless both are broken) and X25519 alone, for servers that do not support the hybrid
yet. secp256r1 (P-256 ECDH) is accepted too but sent only when a server asks for it with a HelloRetryRequest, as
PostgreSQL before version 18 does; a server lists it in its own `groups` to accept clients that offer nothing
else. To refuse any connection that is not post-quantum, set `cfg.groups` and `cfg.shares` to
`[tls.Group.X25519MlKem768]`; a server without the hybrid then fails the handshake. `conn.group().post_quantum()`
says what a connection got.

**Algorithms are lists.** Key exchange groups (`Group`), signature schemes (`Scheme`) and cipher suites (`Suite`)
are enums with their TLS code points, and a `Config` lists the ones to offer, best first. Adding an algorithm means
adding a case and its code; switching one off means leaving it out of the list. RSA is used only to check
signatures (PKCS#1 v1.5 in certificates, PSS in the handshake), never for key exchange.

**Certificates** are checked with `std.x509.verify` against `cfg.roots` (the system bundle by default) and the host
name in `cfg.host`. Name constraints and revocation are not checked (see `std.x509`).

| | |
|---|---|
| `connect(host, port) -> Result<Conn, str>` | a connection with the defaults for `host` |
| `connect_with(addr, port, cfg) -> Result<Conn, str>` | to `addr` (name or IP) with `cfg`; `cfg.host` is the name checked in the certificate |
| `config(host) -> Result<Config, str>`, `config_with_roots(host, roots) -> Config` | the defaults, with the system roots or given ones |
| `Config` | `host roots groups shares suites schemes alpn verify min_rsa_bits now timeout_ms` |
| `Conn`: `.write(b)`, `.write_str(s)`, `.read()`, `.read_all()`, `.close()` | `read` gives the next data, empty after the server's close_notify, and an error if the connection ends without one |
| `Conn`: `.group()`, `.suite()`, `.alpn()`, `.peer_certificates()` | what the handshake chose |
| `Group` | `X25519MlKem768`, `X25519`, with `.code()`, `.name()`, `.post_quantum()`; `all_groups()` |
| `Suite` | `Aes128GcmSha256`, `Aes256GcmSha384`, `ChaCha20Poly1305Sha256`, with `.code()`, `.name()`, `.aead()`, `.hash()`; `default_suites()` puts AES-GCM first only with AES instructions |
| `Scheme` | ECDSA P-256/P-384, Ed25519, RSA-PSS and PKCS#1 v1.5 with SHA-256/384/512; `all_schemes()` |
| `client(cfg) -> Result<Client, str>` | the protocol without a socket: `.feed(received)`, `.take_output()`, `.take_data()`, `.send(b)`, `.close()`, `.connected()` |
| `expand_label`, `derive_secret`, `handshake_secret`, `master_secret`, `finished`, `message_hash` | the key schedule (RFC 8446 section 7.1) |

Supported: HelloRetryRequest (with cookie), middlebox compatibility mode, ALPN, record_size_limit, KeyUpdate in both
directions (the client also updates its own keys before 2^24 records), a server's CertificateRequest (answered with
no certificate), and TLS alerts. Not yet: session resumption and PSK, 0-RTT, client certificates and P-256 key
exchange.

**The server.** `server_config_files(chain, key)` reads a PEM certificate chain (leaf first, then intermediates, as
certificate authorities issue them) and a PEM private key, and checks that the key belongs to the certificate. The
key must be ECDSA P-256, in an `EC PRIVATE KEY` (SEC 1) or unencrypted `PRIVATE KEY` (PKCS #8) block; an encrypted
key, an RSA key or a key on another curve is refused with a message saying so. `server_config(chain_pem, key_pem)`
takes the text instead. `server(cfg)` is the protocol with no socket, like `client`: `.feed(received)`,
`.take_output()`, `.take_data()`, `.send(b)`, `.close()`, `.connected()`, and after the handshake `.host` (the
name the client asked for), `.alpn`, `.key_group()` and `.cipher()`. `http.serve_tls` runs it on every connection
of an https server.

| `ServerConfig` | |
|---|---|
| `chain` | the certificates to send, leaf first |
| `key` | the 32-byte private key |
| `groups` | key exchange groups, best first: X25519MLKEM768, then X25519 |
| `suites` | cipher suites, best first (`default_suites()`) |
| `alpn` | application protocols, best first: `["http/1.1"]`; a client that offers others only is refused |

The server takes its first choice of group among those the client supports. A client that supports X25519MLKEM768
but sent only an X25519 key share is asked for the hybrid with a HelloRetryRequest, so every client that can do
post-quantum key exchange gets it, at the cost of one more round trip for those that guessed otherwise. A client that
does not offer TLS 1.3, ecdsa_secp256r1_sha256 signatures, a common group or a common suite gets an alert. A
handshake message over 64 KiB is refused before any key is agreed. Signing a handshake takes about 0.17 ms
(OpenSSL: 0.034 ms); speeding up P-256 signing is planned.

Checked against Go 1.24's crypto/tls client (the hybrid, X25519 alone, every suite, ALPN, a P-256-only client and a
TLS 1.2 client refused), OpenSSL 3.0 through Python's `ssl` module and `openssl s_client`, and std.tls's own client
for HelloRetryRequest, in `tests/std/test_tls_server.py`.

Checked byte for byte against the three RFC 8448 traces that apply to a client (simple handshake,
HelloRetryRequest, compatibility mode), and against Go 1.24's crypto/tls (every group, suite and certificate key
type, ALPN, retries, bad certificates) and OpenSSL 3.0's `s_server` (KeyUpdate) in `tests/std/test_tls_interop.py`.

## std.os

| Function | Result |
|---|---|
| `args() -> [str]` | the command line; `args()[0]` is the program |
| `env(name) -> Option<str>` | an environment variable |
| `time_ms() -> int` | wall-clock time in milliseconds since 1970 |
| `clock_ns() -> int` | a monotonic clock in nanoseconds, for measuring intervals |
| `sleep_ms(ms)` | pauses the program |
| `cpus() -> int`, `pid() -> int` | processors this process may run on; this process's id |
| `cwd() -> str` | the working directory, as an absolute path |
| `run(cmd) -> Result<Output, str>` | runs `cmd` with `/bin/sh` and collects `Output { code: int, out: str }` |
| `spawn(argv, env) -> Result<int, str>` | starts `argv` without waiting (found on `PATH`), with extra `"NAME=value"` entries; its process id. On Linux it gets SIGTERM if this program ends first |
| `wait_any(ms) -> Option<Exit>` | waits up to `ms` for a started program to end: `Exit { pid, code }`, the code 128 + the signal when a signal ended it; `None` when none ended or none is left |
| `kill(pid, sig) -> bool` | sends a signal (15 SIGTERM, 9 SIGKILL); `false` when it could not |
| `call(cmd) -> Result<int, str>` | runs `cmd` with `/bin/sh` on the program's own input and output; the exit code |
| `exec(argv, env, dir, input) -> Result<Output, str>` | runs `argv` without a shell (found on `PATH`, so nothing needs quoting) and waits: extra `"NAME=value"` entries in `env`, the folder `dir` (`""` for this one) and `input` on its standard input; `Output { code, out }` with what it wrote to its standard output and error. The code is 127 when it could not start |
| `exec_call(argv, env, dir) -> Result<int, str>` | as `exec`, on the program's own input and output; the exit code |
| `platform() -> str` | the system the program runs on: `"linux"`, `"macos"`, `"windows"`, `"freebsd"` or `"unix"` |

## std.http

An HTTP/1.1 server and client.

```
import std.http

fn route(req: http.Request) -> http.Response {
    if req.path == "/" { return http.text(200, "hello\n") }
    if req.path == "/greet" { return http.html(200, "<p>hi " + req.param("name").unwrap_or("you") + "</p>") }
    return http.not_found()
}

fn main() {
    http.serve(8080, fn(req) => route(req)).unwrap()
}
```

`serve(port, handler)` runs each connection as a task in the current process: while one connection waits on its
socket, or its handler waits (on a request to another server, `os.sleep_ms`, a channel), the others run.
`serve_workers(port, n, handler)` runs `n` worker processes that each accept on the same port with `SO_REUSEPORT`,
so the kernel spreads connections across cores. Both support keep-alive and pipelined requests, and a slow client
never blocks the others. `serve_loop(port, handler)` is the earlier single-process epoll loop, kept for comparison
(`bench/http`).

### Running a server in production

`serve_with(cfg, handler)` takes every setting. Start from `config()` and change what you need:

```
var cfg = http.config()            # port from PORT, else 8080
cfg.workers = os.cpus()
cfg.proxies = 1                    # behind one proxy that adds x-forwarded-for, such as Render's or Railway's
http.serve_with(cfg, fn(req) => app.handle(req)).unwrap()
```

| Setting | Default | |
|---|---|---|
| `port` | `PORT`, else 8080 | |
| `workers` | 1 | processes; with more than 1, a supervisor process starts them and starts a crashed one again |
| `idle_timeout_ms` | 65000 | a kept-alive connection with no new request is closed |
| `header_timeout_ms` | 10000 | a request's line and headers must arrive within this of its first byte (408 after) |
| `body_timeout_ms` | 30000 | each wait for more of a body (408 after) |
| `write_timeout_ms` | 30000 | each wait to send |
| `max_connections` | 10000 | open connections per process; new ones wait in the system's queue past this, and from 90% on, connections idle for over a second are closed to make room |
| `max_head` | 65536 | bytes of request line and headers (431 past it) |
| `max_body` | 16777216 | bytes of body, after chunked coding is removed (413 past it) |
| `drain_ms` | 25000 | how long requests in progress may take to finish when the process is asked to stop |
| `access_log` | true | one JSON line per request on standard output |
| `proxies` | 0 | proxies in front that add `x-forwarded-for`, used for `req.remote` |

On SIGTERM or SIGINT (what Render, Railway, Docker and Kubernetes send before replacing a server) the server stops
taking connections, lets requests in progress finish within `drain_ms` (their responses say `connection: close`),
closes idle connections and ends the process with exit code 0. With several workers the supervisor passes the signal
on, waits for them, and stops any still running after `drain_ms`. A worker that crashes (a panic, for example) is
started again at once, or after a second when it has crashed five times within ten seconds. A worker that cannot
open the port stops the supervisor, which exits with code 1.

The access log line has `time`, `id`, `remote`, `method`, `path`, `status`, `bytes` (of the body), `ms` (time in
the handler) and `agent` (the user agent, cut to 256 bytes). Standard output and error are written a line at a
time, so a container's log is always current.

Every response carries `date` and `x-request-id`. The id is the request's own `x-request-id` when it is at most 128
letters, digits and `-_.:`, and otherwise made from the process id, its start time and a counter. A header value
with a line break in it is not sent, so a value copied from a request cannot add headers. 204 and 304 responses
have no body.

Requests are bounded and read strictly, as RFC 9112 asks, so that a proxy in front and this server never disagree
about where a request ends. A head over `max_head` is answered with 431 and a body over `max_body` with 413; a
malformed request line, a lowercase method, a header line with no colon or a space in its name, a folded header
line, a request with both `Content-Length` and `Transfer-Encoding`, and a bad `Content-Length` with 400; a
`Transfer-Encoding` other than `chunked` with 501; and an HTTP version other than 1.0 and 1.1 with 505. Chunked
bodies are decoded (trailer fields are read and dropped), and a request with `expect: 100-continue` gets
`100 Continue` before its body is read. After a refusal the connection is closed; what the client is still sending
is read and dropped for up to two seconds first, so the refusal reaches it.

`Request` has `method`, `path` (percent-decoded, without the query), `query` (as sent), `version`, `headers`
(names in lower case), `body`, `params` (the path parameters a router matched), `remote` (the client's address)
and `id`. `req.header(name)` looks a header up in any case and `req.param(name)` decodes a query parameter; both
return `Option<str>`. `request_for(method, target)` builds a request in code, for testing handlers.

`Response` has `status`, `headers` and `body`. Build one with `respond(status, content_type, body)`, `text`,
`html`, `json`, `redirect(location)` (302) or `not_found()`. `status_text(code)` gives the reason phrase.

`file(root, path)` answers a request for a file in the folder `root`, as a built site is served: `/about` and
`/about/` give `about/index.html`, the content type comes from the extension (`mime(path)`), a path with `..` or a
NUL byte gets 400, and a missing file gets `root/404.html` with status 404 when there is one, else `not_found()`.

```
http.serve(8080, fn(req) => http.file("dist", req.path)).unwrap()
```

`router()` maps methods and paths to handlers. A handler gets the request and the path's parameters:

```
var app = http.router()
app.get("/", fn(req: http.Request, p: {str: str}) => http.html(200, "<h1>home</h1>"))
app.get("/posts/:id", fn(req: http.Request, p: {str: str}) => http.json(200, post(p["id"])))
app.post("/posts", fn(req: http.Request, p: {str: str}) => create(req.body))
app.files("/", "dist")
http.serve(http.port(8080), fn(req) => app.handle(req)).unwrap()
```

`get`, `post`, `put`, `patch`, `delete` and `add(method, ...)` add routes, tried in the order they were added. A
pattern's segments match one by one: `:name` takes any one segment and a last `*` takes the rest (`p["*"]`); a
trailing slash makes no difference. HEAD is answered by a GET route, and a path that only other methods take gets
405 with an `allow` header. `files(prefix, folder)` serves a folder with `file` for GET paths under `prefix` that no
route takes. `port(default)` is the `PORT` environment variable that hosts such as Render and Railway set, or the
default. The path parameters are also in `req.params`.

`app.cors(["https://example.com"])` lets pages from those origins call the routes from a browser: a preflight
`OPTIONS` request from an allowed origin gets 204 with the methods the path takes, one from any other origin gets
403, and responses to an allowed origin carry `access-control-allow-origin` and `vary: origin`. `"*"` allows every
origin, for public data only. `hardened(resp, https_only)` adds `x-content-type-options`, `x-frame-options`,
`referrer-policy` and, when `https_only`, `strict-transport-security`.

`serve_tls(cfg, tc, handler)` serves https with the same settings, using a `tls.ServerConfig`:

```
let tc = tls.server_config_files("/etc/app/fullchain.pem", "/etc/app/key.pem").unwrap()
http.serve_tls(http.config(), tc, fn(req) => app.handle(req)).unwrap()
```

The TLS handshake must finish within `header_timeout_ms`. Behind a host that ends TLS itself (Render, Railway and
most platforms do), use `serve_with`.

The client sends `http://` and `https://` requests: `get(url)`, `post(url, content_type, body)` and
`request(method, url, headers, body)`, each returning `Result<Response, str>`. https is TLS 1.3 with post-quantum
key exchange first, the certificate checked against the system's roots (or the file in `SSL_CERT_FILE`) and the
host name. The reply is read as far as its `content-length` or chunked coding says, so a server that closes without
TLS's close_notify after a whole reply is fine; a reply with neither is read to the end of the connection, and over
https that end must be a close_notify. Interim replies such as `100 Continue` are skipped, and a reply over 64 MiB
is refused. A URL, method or header with a line break or a space where none can be is refused before anything is
sent. Called from several tasks, requests run at the same time. Connecting, sending and each read give up after 30
seconds.

## std.pg

A PostgreSQL client written in Neuralese: the frontend/backend protocol 3.0 over TCP or TLS, for PostgreSQL 10 and
newer (and services that speak its protocol).

```
import std.os
import std.pg

fn main() {
    var db = pg.connect_url(os.env("DATABASE_URL").unwrap()).unwrap()
    let _ = db.batch("create table if not exists notes (id bigserial primary key, text text not null)").unwrap()
    let _ = db.exec("insert into notes (text) values ($1)", ["hello"]).unwrap()
    for r in db.query("select id, text from notes where id > $1", ["0"]).unwrap().rows {
        print(r.get_int("id"), r.text("text"))
    }
    db.close()
}
```

**Values travel apart from the SQL.** `query` and `exec` send the statement and its values (`$1`, `$2`, ...)
separately through the extended protocol, so a value can never change what the statement does. Values go and come
back as text, the way the server writes them: `1`, `t` for true, `2026-12-14 04:00:00+00` for a timestamp; NULL is
`None`. `batch` runs SQL that may hold several statements separated by `;` and takes no values, for migrations.

**Errors** are `Err` strings that start with the SQLSTATE code: `pg 23505: duplicate key value violates unique
constraint ...`; `pg.code(e)` gives the code, `""` for errors that are not the server's (`pg: the server closed the
connection`). After a server error the connection is still usable; after a broken one (`broken()`), open another.

**Sign-in and TLS.** SCRAM-SHA-256, the server's default since PostgreSQL 14, with the server's proof checked; a
cleartext password when the server asks for one; or none. MD5 is refused (set `password_encryption` to
`scram-sha-256` and set the password again). `sslmode` follows libpq: `disable`; `prefer`, the default, which uses
TLS when the server offers it; `require`, which refuses a server without TLS; and `verify-ca` and `verify-full`,
which also check the server's certificate against the system's roots (or `sslrootcert`) and its name. `prefer` and
`require` encrypt but do not check who the server is, as in libpq: use `verify-full` where someone could sit
between the program and the database. Unlike libpq, `verify-ca` checks the name too. Over TLS the SCRAM sign-in is
tied to the connection with channel binding (SCRAM-SHA-256-PLUS, `tls-server-end-point`) whenever the server offers
it, as libpq does, so a machine in the middle that ended the TLS itself cannot pass the sign-in on;
`channel_binding=require` (in Neon's connection strings, for example) refuses any other sign-in, and `disable` turns
it off.

**Tasks.** Every wait for the server lets the thread's other tasks run. A `Conn` runs one statement at a time;
`Pool` keeps up to `size` connections, opened when needed and shared between tasks: a task that finds all of them
busy waits for one (up to `timeout_ms`). Before reusing an idle connection the pool checks that the server has not
ended it, so a database restart costs no failed request once the server is back.

| Function | Result |
|---|---|
| `parse_url(url) -> Result<Config, str>` | settings from `postgres://user:password@host:port/database?sslmode=...` (also `postgresql://`); user and password may be percent-encoded; query settings `sslmode`, `sslrootcert`, `channel_binding`, `application_name`, `connect_timeout` (seconds); any other is an error |
| `config(host, user, password, database) -> Config` | the same from parts: port 5432, `ssl` `"prefer"`, 30 second waits (`timeout_ms`) |
| `connect(cfg)`, `connect_url(url) -> Result<Conn, str>` | a signed-in connection |
| `c.query(sql, values: [str]) -> Result<Rows, str>` | one statement with its values; `c.query_nulls(sql, values: [Option<str>])` where a value may be NULL |
| `c.exec(sql, values) -> Result<int, str>` | one statement; the rows it inserted, changed or deleted |
| `c.batch(sql) -> Result<int, str>` | statements with no values |
| `c.begin()`, `c.commit()`, `c.rollback()`; `c.in_transaction() -> bool` | transactions |
| `c.param(name) -> str` | what the server reported, such as `server_version` |
| `c.broken() -> bool`, `c.close()` | whether the connection failed; say goodbye and close |
| `Rows` | `columns: [str]`, `types: [int]` (type oids: 20 int8, 23 int4, 25 text, 16 bool, 1184 timestamptz), `rows: [Row]`, `tag` (`"INSERT 0 1"`); `.affected()`, `.len()` |
| `Row` | `get(name) -> Option<str>` (`None` for NULL), `text(name)` (`""` for NULL), `get_int(name) -> Option<int>`, `get_bool(name)`, `is_null(name)`, `values: [Option<str>]` |
| `pool(cfg, size) -> Pool` | a pool; `p.query`, `p.query_nulls`, `p.exec`, `p.batch` each borrow a connection for one call; `p.take()` and `p.give(c)` for a transaction; `p.open()`, `p.close()` |
| `code(err) -> str` | the SQLSTATE code of an error from this module |
| `scram_first`, `scram_final`, `scram_final_bound`, `scram_check` | the SCRAM-SHA-256 steps (RFC 5802, RFC 7677), public for tests |

COPY, LISTEN/NOTIFY and binary values are not supported yet. A connection that a pool gets back inside a transaction
is closed rather than reused.

## std.net

TCP sockets. A call that has to wait (accept with no connection yet, read with nothing arrived, write with the send
buffer full, connect) waits as a task: inside a task, the thread's other tasks run meanwhile. Outside a task it
blocks the thread like an ordinary call.

```
import std.net

fn echo(c: net.Conn) {
    while true {
        let s = c.read().unwrap()
        if s == "" { break }                          # the other side closed
        c.write(s).unwrap()
    }
    c.close()
}

fn main() {
    let l = net.listen(9000).unwrap()
    while true {
        let c = l.accept().unwrap()
        task(fn() { echo(c) })                        # one task per connection
    }
}
```

| Function | Result |
|---|---|
| `listen(port) -> Result<Listener, str>` | a listener on every interface; port 0 picks a free port |
| `listen_shared(port) -> Result<Listener, str>` | the same with `SO_REUSEPORT`, for one listener per thread or process on one port |
| `connect(host, port) -> Result<Conn, str>` | a connection, waiting up to 30 seconds; `connect_timeout(host, port, ms)` sets the limit |
| `l.accept() -> Result<Conn, str>` | the next connection |
| `l.port() -> int`, `l.close()` | the port it listens on; stop listening |
| `c.read() -> Result<str, str>` | what has arrived, up to 64 KiB; `""` once the other side has closed its end |
| `c.read_timeout(ms) -> Result<str, str>` | the same, with `Err("read: timed out")` after `ms` |
| `c.write(s) -> Result<int, str>` | sends all of `s`; `c.write_timeout(s, ms)` gives up after `ms` |
| `c.close()` | closes the connection |

On one thread, one task at a time may wait to read a given socket and one to write it (a second is an error). Looking up a host name in `connect` blocks the thread (numeric
addresses and `localhost` are quick).
