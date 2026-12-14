# Neuralese

Neuralese is a statically typed, compiled programming language. Programs compile through C to native executables,
with generics, closures, pattern matching, errors as values and reference-counted memory with no garbage collector.
The compiler is written in Neuralese and builds itself. GPU kernels are written in Neuralese too and compile to PTX
that the NVIDIA driver loads when the program runs.

```
import std.lists

enum Shape {
    Circle(float)
    Rect(float, float)
}

fn area(s: Shape) -> float {
    match s {
        Circle(r) => return 3.14159 * r * r
        Rect(w, h) => return w * h
    }
}

fn main() {
    let shapes = [Shape.Circle(1.0), Shape.Rect(2.0, 3.5), Shape.Circle(0.5)]
    let big = lists.filter(shapes, fn(s) => area(s) > 1.0)
    print(big.len(), "shapes larger than 1.0")
    print(lists.sorted(lists.map(shapes, fn(s) => area(s))))
}
```

```
$ neuralese run shapes.nls
2 shapes larger than 1.0
[0.7853975, 3.14159, 7.0]
```

## Getting started

You need Linux and a C compiler (`cc`, gcc or clang). Nothing else: programs compile through C to native
executables.

Install a release (Linux on x86_64; the download is checked against its SHA-256):

```
curl -fsSL https://raw.githubusercontent.com/Elliot-Elikplim/neuralese/main/scripts/install.sh | sh
neuralese run hello.nls
```

or with npm, which downloads the same release on first run:

```
npx neuralese run hello.nls
```

The npm package also carries the compiler compiled to JavaScript, so web apps build on Windows, macOS and Linux with
only Node.js, no C compiler and no WSL ([the web target](docs/reference/web.md)):

```
npm install react react-dom esbuild
npx neuralese build --web app.nls
```

or with pip, which also brings NVIDIA's cuBLAS and NCCL when asked:

```
pip install neuralese              # the language
pip install "neuralese[cuda]"      # and NVIDIA's cuBLAS and NCCL for the GPU (about 1 GB)
```

GPU kernels written in Neuralese need only the NVIDIA driver, not the CUDA toolkit. cuBLAS and NCCL are used when they
are installed, for the fastest matrix products and for collectives across GPUs.

To build from source (the compiler is built from a C seed, see below):

```
git clone https://github.com/Elliot-Elikplim/neuralese
cd neuralese
make install PREFIX=$HOME/.local      # builds the compiler, then installs bin/neuralese and lib/neuralese
neuralese run examples/first.nls
neuralese build examples/first.nls -o first && ./first
```

`make install` builds the compiler once (about 65 seconds, most of it the C compiler at `-O2`) and puts the
`neuralese` command in `PREFIX/bin` and the compiler, standard library and runtime in `PREFIX/lib/neuralese`; the
default PREFIX is `/usr/local`. Without installing, `bin/neuralese` runs straight from the checkout and builds the
compiler into `build/` the first time and whenever its sources change. `pip install .` still works and gives the
same command through Python. `neuralese c` prints the generated C. Run `neuralese --help` for every command.

## The compiler

The compiler, `nlsc`, is the Neuralese program in [`compiler/`](compiler): about 12,400 lines covering the lexer,
parser, name resolution, type checker, `@derive`, the C emitter, the GPU kernel checker and the PTX emitter.
`neuralese c`, `neuralese build` and `neuralese run` compile with it.

It is built from its sources with only a C compiler ([decision 0034](docs/decisions/0034-c-seed-bootstrap.md)).
[`bootstrap/nlsc.c`](bootstrap) is the compiler as C, made by the compiler itself, and `bootstrap/build.sh` does the
rest:

1. The seed, built with `-O0`, compiles today's `compiler/*.nls` to C (stage 1).
2. When that C differs from the seed, stage 1 is built and compiles the sources again (stage 2), so the result was
   compiled by today's code generator.
3. The final C is built with `-O2`.

`make nlsc` does this into `build/nlsc`. The compiler built this way gives the same C for its own sources again,
byte for byte, and `make seed` only replaces the seed with C that does. The seed is refreshed only when the
compiler's sources start using something the old seed cannot compile.

The earlier compiler written in Python (`src/neuralese/compiler/`) is no longer needed to build the compiler. It is still
the reference for the comparison tests: every test that compiles a program with it also compiles it with `nlsc`, and
fails if the C or the error message differs (`tests/selfhost/samec.py`). It goes away once those tests have moved.

`nlsc` can be built as a file of its own and run without the `neuralese` command. It needs to know where the
standard library and the runtime headers are:

```
neuralese build compiler/main.nls -o nlsc
export NEURALESE_STD=$PWD/lib/std NEURALESE_RUNTIME=$PWD/src/neuralese/runtime
./nlsc build compiler/main.nls -o nlsc2     # the compiler building itself
./nlsc run examples/shapes.nls
```

`nlsc tokens`, `tree`, `resolved`, `checked`, `ptx` and `c` print each stage's output, for comparing and debugging.

### What still uses Python

Every command runs in Neuralese (`nlsc neuralese`, [`compiler/cli.nls`](compiler/cli.nls)). Python is left in:

- `pip install .`, which installs the same command as a small Python launcher (`make install` and `bin/neuralese`
  need no Python)
- every program, when `NEURALESE_COMPILER=python` is set
- the tests still written in Python, and the comparison tests that keep the Python compiler as a reference

What is left to port is listed in [`compiler/UPSTREAM.md`](compiler/UPSTREAM.md) and
[decision 0007](docs/decisions/0007-self-hosted-compiler.md).

## What the language has

- **Types**: int, float, bool, str, lists, maps, structs, enums with payloads and exhaustive `match`, generics,
  traits with bounds, `Option` and `Result` with `?`, closures and function types, `@derive(Eq, Ord)` and JSON
  encoding and decoding
- **Memory**: reference counting inserted by the compiler, overflow and bounds checks, tests run under sanitizers
- **Concurrency**: threads with `spawn` and `join`, `Channel`, `Mutex`, `Atomic`, and tasks with `.await`
- **Standard library**: strings, lists, files, paths, processes, time, sockets, an HTTP server and client, JSON,
  `std.data` (typed tables from CSV and a memory-mapped columnar format), and `std.tls`, a TLS 1.3 client with the
  post-quantum hybrid key exchange X25519MLKEM768 that falls back to X25519 for servers without it
- **Tensors**: `Tensor<D>` in programs, with low precision types
- **Packages**: `neuralese.toml`, git and path dependencies, a lock file with hashes
- **Front end**: components and markup, compiled to JavaScript and to React for the web
- **Interop**: `extern fn` to call C

## GPU

A function marked `@kernel` runs once per GPU thread. `nlsc` checks it and writes it as PTX into the program's C;
when the program runs, it opens the NVIDIA driver library and hands it the PTX. Building and running need no CUDA
toolkit, only the driver. `t.to("cuda")` and `t.to("cpu")` move tensors, and `std.gpu` lists the devices.
`a.matmul(b)` on two GPU tensors (f32 or f64, batched or not) runs through cuBLAS, which is opened when the program
runs; set `NLS_CUDA_LIBS` if it is not found in the usual places. Without cuBLAS (or with `NLS_CUBLAS=off`) the
product runs on matmul kernels written in Neuralese in `std.gpu`, which are correct for every size but slower than
cuBLAS on large matrices.

```
@kernel
fn saxpy(a: f32, x: Tensor<f32>, y: Tensor<f32>) {
    let i = global_id(0)
    if i < len(x) { y[i] = a * x[i] + y[i] }
}
```

The whole program is [`examples/gpu/saxpy.nls`](examples/gpu/saxpy.nls):

```
neuralese run examples/gpu/saxpy.nls
```

On an RTX 5060 Laptop GPU (compute 12.0, under WSL) it ran 1,000,000 elements and matched the CPU result exactly. On
a machine without an NVIDIA driver it says so and stops. `python3 -m pytest -q tests/gpu` runs the GPU tests; the ones
that need a real GPU are skipped where there is none. This is the first layer. The design and what comes after it (more GPU tensor operations, more of
NVIDIA's libraries, several GPUs) are in [decision 0012](docs/decisions/0012-gpu.md).

## Documentation

- [Language reference](docs/reference/language.md)
- [Standard library reference](docs/reference/stdlib.md)
- [Kernel language reference](docs/reference/kernels.md)
- [Status and next steps](docs/STATUS.md)
- [Projects and packages](docs/reference/packages.md)
- [Components](docs/reference/components.md), [the web target](docs/reference/web.md) and
  [the JavaScript target](docs/reference/js.md)
- [Compiler architecture](docs/ARCHITECTURE.md)
- [Performance](docs/performance.md) and [roadmap](docs/ROADMAP.md)
- [Decision records](docs/decisions/)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for building from source, running the tests and sending changes. Report
security issues as described in [SECURITY.md](SECURITY.md).

## License

Neuralese is distributed under the terms of both the MIT license and the Apache License (Version 2.0), at your
option. See [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).

Unless you state otherwise, any contribution you submit for inclusion in Neuralese, as defined in the Apache 2.0
license, is dual licensed as above, without any additional terms or conditions.
