# Compiler architecture

Last updated: 12 December 2026.

This document is for people working on the compiler. It describes how a program becomes an executable, where each
part lives, and the rules the generated code follows. Language behaviour is specified in
[reference/language.md](reference/language.md); the reasons behind the larger choices are in
[decisions/](decisions/).

## Repository layout

```
src/neuralese/
├── cli.py                  the neuralese command
├── compiler/               programs: source to C to an executable
│   ├── __init__.py         to_c() and build(): runs the passes, calls cc, caches the executable
│   ├── syntax/             source.py (positions, SyntaxErr), lexer.py, nodes.py (syntax tree), parser.py
│   ├── derive.py           @derive: impls written from a struct's fields or an enum's variants
│   ├── resolve.py          imports, modules, pub, name prefixes
│   ├── typecheck.py        types, inference, generics, closures, Option/Result, ?, components and markup
│   ├── codegen.py          C generation
│   ├── codegen_js.py       JavaScript generation (neuralese js), same results as the C
│   ├── codegen_web.py      components to React (neuralese web), on top of codegen_js
│   └── web.py              the web build: calls nlsc build-web (compiler/webbuild.nls), Python build kept as reference
├── kernels/                tensor kernels: calls nlsc (compiler/klang.nls, compiler/kc.nls) for NLZ and C
│   └── __init__.py, codegen_c.py   thin wrappers over `nlsc nlz` and `nlsc kc` (std.kernels runs the C)
└── runtime/
    ├── nls_core.h          inlined into every program: strings, lists, maps, closures, panics, printing
    ├── nls_core.js         the same for the JavaScript target: 64-bit integers, UTF-8 strings, bytes, printing
    ├── nls_web.js          the page side of the web target: component state, events, safe URLs, mounting
    ├── nls_node.js         the operating system for programs compiled for Node.js (nlsc node): files, programs
    ├── nls_sys.h           inlined when a program declares extern functions: files, processes, sockets, epoll
    ├── nls_gpu.h           inlined when a program uses the GPU: the NVIDIA driver opened at run time, copies, launches
    └── nls_gemm.c          matrix product kernel used by the kernel C back end
lib/std/                    the standard library, in Neuralese
tests/                      compiler/, std/, kernels/ (needs the NLZ reference interpreter), web/ (npm packages), gpu/ (a stand-in
                            driver; real-GPU tests skip without one)
examples/                   example programs; examples/kernels/ for tensor kernels
bench/                      programs/ (against C and Python), kernels/ (against NumPy and the NLZ interpreter)
```

## Compilation flow

```
 prog.nls ──► lexer ──► parser ──► resolve ──► typecheck ──► codegen ──► prog.c ──► cc -O2 ──► executable
               syntax/              imports     types,        C with the
                                    and names   generics      runtime inlined
                                                     │
                                                     ├──► codegen_js ──► prog.js (neuralese js)
                                                     └──► codegen_web ──► esbuild ──► dist/ (build --web)
```

**Syntax.** The lexer produces tokens with line and column; the parser builds the tree in `syntax/nodes.py`. Lines
of imported files are encoded as `10_000_000 * file_index + line`, so a single integer carries the file through
every pass and into the C, where `nls_panic` prints `panic at util.nls line 2: ...`. `syntax.FILES` holds the file
names for the current compilation.

**Resolve.** `resolve.load` reads the main file, finds each `import` next to the importing file, then next to the
main file, then in the standard library, and parses every module once. Before names are resolved, `derive.expand`
turns each `@derive(...)` into ordinary impls and helper functions (Neuralese source, parsed and tagged with the
lines of the fields they came from), so nothing after it knows derived code from written code. It rewrites every declared name to
`module.path.name` (main-file names stay plain, extern names keep their C names), checks `pub`, and merges all
modules into one program. After this pass the rest of the compiler sees one flat program with unique names.

**Typecheck.** The checker gives every expression a type (`node.ty`) and rejects ill-typed programs with the line.
Generic structs, enums, functions and methods are monomorphised: each use with new type arguments creates an
instance named like `Pair<int, str>`, checked on its own, and errors inside an instance name it and the line that
needed it. Closures record the variables they capture. `Option` and `Result` are ordinary generic enums declared in
a prelude.

**Codegen.** One C11 file: the file table, the runtime, then type definitions, prototypes and functions. Names
become C identifiers through an injective escape (`cid()`), so `shapes.geometry.Point` and `Pair<int, str>` cannot
collide. Each closure becomes a C function taking its environment plus a struct holding its captures; a closure
with no captures uses a static object. `match` becomes an if chain over the variant tag.

**Build.** `compiler.build` hashes the C source with the compiler flags and reuses a cached executable from
`$NEURALESE_CACHE` (default `/tmp/neuralese-cache`) when one exists. The runtime is part of the hashed source, so a
runtime change invalidates the cache.

**Which compiler.** The commands (`neuralese check`, `c`, `build`, `run`, `js`, `run --js`, `web` and `build --web`)
take the C or the JavaScript from the self-hosted compiler (`compiler/*.nls`, built once into the cache by
`compiler/selfhost.py`) for every program, and from the Python compiler when `NEURALESE_COMPILER=python`. Both give
the same C and the same JavaScript; the test suite checks it on every program it compiles. Styling (`theme` and `style` blocks,
`compiler/css.nls`) is in the self-hosted compiler only. The Python API (`to_c`,
`to_js`, `build`) stays on the Python compiler; `compile_js` and `compile_web` choose as the commands do.

## Generated code rules

These rules keep the generated code memory-safe. Every test program is run under AddressSanitizer,
UndefinedBehaviorSanitizer and LeakSanitizer to check them.

- Strings, lists, maps, closures and enum payloads are reference counted (`rc`). Literals and static objects have
  `rc = -1` and are never freed.
- Parameters are borrowed. Results are owned by the caller. A temporary is released at the end of the statement
  that made it. Leaving a block, a loop round or a function releases what was declared in it; `return` and `?`
  release everything the function holds on the way out.
- In an assignment the right-hand side is evaluated before the address of the target is taken, because evaluating
  it can grow and move the list or map being assigned into.
- Integer arithmetic is checked for overflow; indexing, `pop`, map reads, conversions and `unwrap` are checked.
  A failed check calls `nls_panic`, which prints the file and line and exits with code 101.

## Calling C

`extern fn` declares a C function. The C side borrows its arguments and returns owned results, and reports errors
by setting a message that `nls_sys_error()` returns (and clears). `lib/std/fs.nls`, `os.nls` and `http.nls` are
written this way over `runtime/nls_sys.h`.

## The HTTP server

`std.http` runs each connection as a task (`runtime/nls_task.h`): the connection reads, answers every complete
request in its buffer (pipelining) and writes the answers, in order, as straight-line code. A socket call that would
block (`nls_net_*` in `runtime/nls_sys.h`) registers the socket one-shot in the thread's epoll set with the waiting
task as the event's data, and the scheduler runs other tasks; when nothing is ready it sleeps in `epoll_wait` until
a socket, a timer or a wake-up from another thread. Timer entries record the wait they were set for, so a timeout
whose wait already ended is dropped. `serve_workers(port, n, ...)` forks `n - 1` children before any socket is
opened; the parent and each child then open their own listening socket with `SO_REUSEPORT`, so the kernel spreads
connections across them. `PR_SET_PDEATHSIG` stops the children when the parent exits.

## Testing

`make test` runs everything under nltest, the test runner written in Neuralese (`tests/runner`, decision 0026): the
cases in `tests/cases`, and the tests still in Python, each file as a pytest process of its own. A case is a program and what it must
print, exit with or fail to compile with; `tests/support.py` does the same for the pytest tests: it builds a program,
runs it optimised and sanitized, and compares the output. Error tests assert the exact message and
line. Kernel tests compare the C back end with the NLZ reference interpreter and are skipped when it is not
available (set `NLZ_PATH`).
