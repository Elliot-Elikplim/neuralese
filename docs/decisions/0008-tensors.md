# 0008. Tensors in programs

Date: 2026-12-13. Status: proposed.

## Context

Neuralese has two halves today. Programs (`fn main()`) have numbers, strings, lists, maps, structs and the rest of a
general-purpose language. Tensor kernels (`main(x: [4, 10]) -> y`) are a separate language: every value is a float32
tensor with a shape fixed at compile time, and the C back end fuses and runs them fast. A program cannot hold a tensor,
loop over training steps with ordinary control flow, read a file of weights into one, or print one.

The goal further on is a full machine learning stack written in Neuralese: a torch-like layer with automatic
differentiation, compiled graphs and fused kernels, multi-GPU training with all-reduce in the core so that a program
sees every connected accelerator (over PCIe, RoCE or InfiniBand) as one machine, and back ends for more than one vendor.
Training large models is the first work planned on it. None of that is in this record, but the tensor type decided here is
the value all of it passes around, so its layout has to leave room for it.

This record decides the tensor type for programs, its memory layout, its operations and how they run on the CPU.
Accelerators are not implemented; the record only reserves what they need.

## Decision

### The type: `Tensor<D>`

```
let x = Tensor.from([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])     # Tensor<f32>, shape [2, 3]
let w: Tensor<f32> = Tensor.rand([3, 4], 42)
let y = (x @ w).relu() + 1.0
print(y.shape(), y.sum(), y.mean(1))
```

- `D` is the element type. It is part of the static type, so `Tensor<f32> + Tensor<f64>` is a compile error and a
  kernel's element type is known when the C is written. Converting is explicit: `.f32() .f64() .bf16() .i8()` and so
  on, one method per element type. The element types are listed under "Element types" below.
- The shape is not part of the type. A tensor's rank (up to 8) and sizes are known at run time, as in NumPy and
  PyTorch, and checked there: a shape mismatch stops the program with the line, like an index out of range. Static
  shapes stay in the kernel language, where they buy fusion and compile-time shape errors; a later step can infer
  shapes inside programs where they are constant.
- `f32` and the other element names are only valid as `Tensor` arguments. Reading an element gives a `float` for a
  floating-point element type and an `int` for an integer one; storing converts, and storing an `int` that does not
  fit (in an `i32`, an `i8`...) stops the program.
- Defaults follow PyTorch: `Tensor.zeros(shape)` and `Tensor.from([1.0, 2.0])` are `f32`, `Tensor.from([1, 2])` is
  `i64`. The type the value goes into overrides it: `let t: Tensor<f64> = Tensor.zeros([3])`.

The main alternative was one `Tensor` type with the element type held only at run time, as in PyTorch and NumPy. It
needs no type argument, but element reads would have to return one static type for every element type, every kernel
would branch on the element type, and mixing types would be found only by running the program. A static element type
is the usual choice for a compiled language (Rust's ndarray, Eigen) and costs a type argument that inference
mostly fills in.

### Element types

| Kind | Types | Bits |
|---|---|---|
| Floating point | `f64`, `f32`, `f16` (IEEE half), `bf16` (bfloat16) | 64, 32, 16, 16 |
| 8-bit floating point | `f8e4m3`, `f8e5m2` (the OCP FP8 formats used for training and inference) | 8 |
| 4-bit floating point | `f4e2m1` (the OCP FP4 format, as in MXFP4 and NVFP4) | 4 |
| Integer | `i64`, `i32`, `i8`, `i4`, `u8` | 64, 32, 8, 4, 8 |
| Truth values | `bool` | 8 |

The first version ships `f32`, `f64`, `i32` and `i64`. The rest follow in the next step, and the layout below is
already sized for them, so adding them changes no existing code:

- Storing and converting are exact on every machine: round to nearest, ties to even, with the special values each
  format defines. `f8e4m3` and `f4e2m1` have no infinity; what an out-of-range value becomes follows the OCP
  specification and PyTorch, and the reference manual states it per type. Every encoding of the 8- and 4-bit types is
  checked against a reference table (the `ml_dtypes` package, which NumPy, JAX and others use, where it is installed).
- On the CPU, arithmetic on 16-, 8- and 4-bit floats loads each element as `f32`, computes in `f32` and rounds once
  when the result is stored, as PyTorch does on CPUs. Sums and products of matrices accumulate in `f32`. Where a CPU
  has instructions for these types (AVX-512 BF16 and FP16 on x86-64, for example), the kernels use them for the same
  results.
- Matrix products of `i8`, `u8` and `i4` accumulate in 32 bits, the way quantized inference needs them.
- Tensors scaled per block (MXFP8, MXFP4, NVFP4: small values plus one scale for each block of 16 or 32) are values
  of these types plus a tensor of scales. Their type and operations get their own record when they are built.

### Memory layout

```
storage:  rc | device | bytes | data (64-byte aligned)
tensor:   rc | dtype | device | ndim | offset | shape[8] | strides[8] | storage
```

- The storage is one block of memory on one device, counted like a list. A tensor is a view of a storage: an offset,
  a shape and strides, counted in elements. Several tensors can view one storage.
- 4-bit types are packed two to a byte, the lower half first: element k of a storage is in byte k / 2. Offsets and
  strides still count elements, so every view works the same for them. Writing one element changes half a byte, so
  work split across threads is split at even element positions.
- Views share memory and copy nothing: `reshape` (of a contiguous tensor), `transpose`, `permute`, `t`, `slice`,
  `select`, `unsqueeze`, `squeeze`, `expand` (a stride of 0 repeats an axis) and `flatten`. A change through one view
  is seen through the others, as in PyTorch. `contiguous()` and `clone()` copy.
- Tensors are shared like lists and bytes: assigning a tensor to a second name does not copy it.
- The element type and the device are stored in the tensor as well as in its type, so a tensor handed to C, to
  another process or to a device can be read without the compiler's types.
- Data is 64-byte aligned so a SIMD load of a contiguous row never splits a cache line at its start, and so the same
  buffer can be registered with a network card or a device for direct transfers later.

### Devices

`device` is a kind and an index: `cpu:0` today. The kinds are not tied to one vendor; NVIDIA (CUDA), AMD (HIP) and
others are meant to fit as further kinds. Each operation goes through a table with one entry per device kind, and a
new back end is a new table of kernels plus an allocator for its storage. Operations on two tensors on different
devices are an error; moving between devices will be explicit (`.to(device)`), never implicit. `x.device()` returns
`"cpu"` for now.

The multi-device design (one program addressing every connected accelerator, collectives such as all-reduce as
operations of the core) will get its own record when GPU work starts. What this record fixes for it: storage is
always owned by exactly one device, and nothing in the tensor header assumes the data is in host memory.

### Operations

| Group | Operations |
|---|---|
| Making | `Tensor.zeros(shape)`, `ones`, `full(shape, v)`, `from(list)` (nested lists, any depth), `arange(n)`, `arange(start, end, step)`, `linspace(a, b, n)`, `eye(n)`, `rand(shape, seed)`, `randn(shape, seed)` |
| Facts | `.shape() .strides() .ndim() .numel() .dtype() .device() .is_contiguous()`, `len(t)` (the first size) |
| Elements | `t.at(i, j, ...)`, `t.set(i, j, ..., v)`, `.item()` (a tensor of one element), `.to_list()` (flat) |
| Views | `.reshape(shape) .view(shape) .transpose(a, b) .permute(axes) .t() .slice(axis, start, end) .select(axis, i) .unsqueeze(axis) .squeeze(axis) .expand(shape) .flatten()` |
| Copies | `.contiguous() .clone()`, and one conversion per element type: `.f32() .f64() .i32() .i64()` and the others |
| Elementwise | `+ - * /` between tensors and with numbers on either side, unary `-`, `.exp() .log() .sqrt() .abs() .relu() .tanh() .sigmoid() .sin() .cos() .pow(p) .maximum(o) .minimum(o) .clamp(lo, hi)` |
| In place | `.fill(v) .copy_(src) .add_(o) .sub_(o) .mul_(o) .div_(o)` |
| Reductions | `.sum() .mean() .max() .min() .argmax()` over everything (a number), and the same with `(axis)` or `(axis, keep)` (a tensor) |
| Scans | `.cumsum(axis) .cumprod(axis) .cummax(axis) .cummin(axis)`: the same shape, each element combining everything before it along the axis |
| Products | `a @ b` and `.matmul(b)` with NumPy's rules: matrix products, batched over leading axes with broadcasting, a 1-D operand treated as a row or a column |
| Comparing | `.equal(o)` (same shape and elements), `.allclose(o, rtol, atol)` |

Rules:

- Elementwise operations broadcast like NumPy: shapes are lined up from the right, and a size of 1 stretches.
- Integer tensors follow the language's integer rules: overflow and division by zero stop the program with the line.
  `/` on integers truncates. Floating-point operations follow IEEE 754, as `float` does.
- A number mixed with a tensor takes the tensor's element type. A `float` with an integer tensor is a compile error.
- `exp`, `log`, `mean` and the other operations that need fractions are compile errors on integer tensors.
- `print(t)` shows the element type, the shape and the values: `Tensor<f32>[2, 3] [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]`.
  Floats print the way `float` prints; a float32 uses the fewest digits that read back as the same float32. More
  than 1000 elements print the first and last three along each long axis, like NumPy.

Planned soon after, and not in the first version: the element types beyond the first four (above), `t[i, j]` and
`t[a:b, :]` indexing syntax, boolean masks and `where`, and reading and writing tensors in files.

### How it runs on the CPU

- The runtime is a C header, `src/neuralese/runtime/nls_tensor.h`, pasted into a program only when the program uses
  tensors, like the other runtime parts.
- Every operation has a fast path for contiguous operands and a general path that walks any strides, so views never
  force a copy.
- Matrix products use a cache-blocked kernel that packs panels of both operands and computes a small block of the
  result in registers. The inner kernel is written with the C compiler's vector extensions, and versions for wider
  vector units (AVX2 with FMA, AVX-512 on x86-64) are compiled into the same file and chosen at run time from the CPU's
  features, so one executable runs on any machine of the architecture and uses what it has. Other architectures get
  the portable version.
- Large operations are split across a pool of worker threads owned by the tensor runtime, started the first time an
  operation is big enough to need them. `NLS_TENSOR_THREADS` sets the number (default: the number of CPUs). Small
  operations stay on the calling thread. When the language's own threads (`spawn`, `join`) are on `main`, tensors
  follow their rules for values that move between threads.
- Summing float32 data adds in float64 across vector lanes; the conversion vectorizes, so a long sum still runs at
  the speed of memory. Results agree with NumPy to rounding, not bit for bit.

### Checking and measuring

- Every operation is tested against NumPy on the same inputs, including views, broadcasting and odd sizes, and every
  test program also runs under AddressSanitizer and UndefinedBehaviorSanitizer like the rest of the suite.
- `bench/tensors` compares the same operations with NumPy, and with PyTorch on the CPU when it is installed, on the
  same machine, with the spread over repeated runs.

### What comes after

Gradients (reverse-mode automatic differentiation recorded on tensors), then compiling a recorded graph through the
kernel back end so chains of elementwise operations fuse into one pass, then the first accelerator back end. The
operation set above is close to NLZ version 0 on purpose, so a graph of program tensor operations can be lowered to
the kernel back end without translating meanings.

Libraries built on tensors and `std.io`, outside the core type: loading data for training (datasets streamed in
chunks from files or object storage, shuffled and batched across workers, along the lines of Lightning AI's data
tools), and plotting.

## Consequences

- One new built-in type touches the parser (`@`), the type checker, code generation and a new runtime header. The
  header is separate, so programs without tensors compile exactly as before.
- The element type in the static type rules out some generic code over element types for now (a function generic
  over `D` needs bounds that do not exist yet). Functions over one element type, which is most code, are unaffected.
- Runtime shapes mean a shape mistake is found when the program runs, with the line, not when it compiles.

_Edited on 14 December 2026: reworded to describe the operations in general terms, with no change to the decision._
