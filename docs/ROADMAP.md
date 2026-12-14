# Roadmap

Last updated: 13 December 2026.

Neuralese aims to be a general-purpose compiled language for the same range of work as Rust, Go, C++ and Python:
command-line programs, servers and back ends, systems code, libraries, and AI and ML. This page lists what exists and
what comes next, in order. Each stage ships with tests, documentation and a changelog entry.

## Done

| Area | What exists |
|---|---|
| Core language | int, float, bool, str, lists, maps, structs, enums with payloads and exhaustive `match`, methods, control flow, line-numbered errors, native executables through C |
| Types | generics (monomorphised), traits with bounds, default and static methods, supertraits and operator traits (`Eq`, `Ord`), `Option` and `Result` with `?`, closures and function types |
| Memory | compiler-inserted reference counting, overflow and bounds checks, every test run under sanitizers |
| Modules | `import`, `pub`, folders, aliases |
| Standard library | `std.strings`, `std.lists`, `std.fs`, `std.os`, `std.net` (sockets that wait as tasks), `std.http` (a task per connection, worker processes, client), `std.json`, `std.time`, `std.path` |
| Threads | `spawn` and `join` with values copied between threads, `Channel`, `Mutex`, `Atomic`, ThreadSanitizer builds |
| Interop | `extern fn` to call C |
| Packages | `neuralese.toml`, git and path dependencies, minimal version selection, `neuralese.lock` with hashes, `new`, `add`, `fetch`, `vendor`, `test` |
| Tensor kernels | kernel language, lowering to NLZ version 0, C back end with shape inference, elementwise fusion and a fast matrix product |

## Next

1. **Standard library**: buffered I/O and a byte type.
2. **TLS** in `std.http`, with post-quantum key exchange (ML-KEM) from a vetted library.
3. **Async I/O**: threads, channels, `Mutex`, `Atomic`, tasks, channel and socket waits as tasks, and `std.http` on
   tasks are done; next is the JavaScript mapping of tasks ([decision 0009](decisions/0009-async-tasks.md)).
4. **Package manager**, next stages: a package index and `neuralese publish`, then signed releases and `neuralese audit`.
5. **Front-end language** ([design](decisions/0006-front-end-programs.md)): components, reactive state, pages and
   server functions, scheduled jobs, compiling to JavaScript and WebAssembly, web, desktop and phone targets, and
   interop with React, React Native and Next.js. Stage 1, the JavaScript target for the current language, is done
   ([reference](reference/js.md)).
6. **Tensors in programs**: the kernel language as a native type inside programs, gradients in the compiler.
7. **GPU** ([decision 0012](decisions/0012-gpu.md)): `@kernel` functions compile to PTX in the self-hosted compiler and
   run through the NVIDIA driver, with tensors moved by `.to("cuda")` and `std.gpu` for devices; first checked against
   a stand-in driver in the tests, next on a real GPU. Then cuBLAS matrix products (done), GPU tensor operations,
   shared memory and atomics, low precision, streams, CUDA graphs and NCCL for several GPUs. The tensor kernel
   language is compiled by the self-hosted compiler (`compiler/klang.nls`, `compiler/kc.nls`); the Python CUDA back
   end is gone. Where things stand: [STATUS.md](STATUS.md).
8. **Self-hosting**: the compiler rewritten in Neuralese and built by the current Python compiler
   ([decision 0003](decisions/0003-host-compiler-in-python.md), plan and bootstrap check in
   [decision 0007](decisions/0007-self-hosted-compiler.md)); started once the bitwise operators are in.
9. **Interop** with Python, Rust and C++ through the C output.
