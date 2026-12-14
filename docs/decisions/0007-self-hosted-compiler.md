# 0007. The self-hosted compiler: layout, stages and the bootstrap check

Date: 2026-12-13. Status: in progress. The owner asked for the compiler to be rewritten in Neuralese once the bitwise
operators are in; this record is the plan the work follows.

## Context

[Decision 0003](0003-host-compiler-in-python.md) wrote the first compiler in Python and planned to rewrite it in
Neuralese once the language could carry it. Strings, lists, maps, enums, traits, generics, file I/O, `std.path` and
`bytes` are now in the language; the bitwise operators are the last piece the compiler itself needs (the C output
contains the hash of every string literal, worked out at compile time with xor, shifts and 64-bit wrapping
multiplication).

The Python compiler today (commit 580e044):

| Pass | File | Lines |
|---|---|---|
| Lexer | `syntax/lexer.py`, `syntax/source.py` | 160 |
| Syntax tree | `syntax/nodes.py` | 315 |
| Parser | `syntax/parser.py` | 673 |
| Modules | `resolve.py` | 447 |
| Type checker | `typecheck.py` | 1,840 |
| C emitter | `codegen.py` | 1,229 |
| Driver | `compiler/__init__.py`, the `c` and `build` commands of `cli.py` | about 100 |

The C runtime (`nls_core.h`, `nls_sys.h`) stays C; both compilers copy it into their output.

## Decision

The new compiler is written in Neuralese under `compiler/` at the root of the repository (the place
rust-lang/rust uses), one module per pass:

```
compiler/
├── main.nls        the driver: nlsc c FILE prints the C; nlsc build FILE -o OUT calls cc
├── source.nls      positions, the file table, diagnostics
├── lexer.nls
├── ast.nls         the syntax tree
├── parser.nls
├── resolve.nls     imports, pub, name prefixes, merging modules
├── types.nls       the type representation, show(), tag(), cid()
├── check.nls       the type checker
└── cgen.nls        the C emitter
```

It must produce byte for byte the same C as the Python compiler for every program, and the same error message for
every program that does not compile. That rule makes every stage checkable against a reference that already passes
the whole test suite, and it makes the bootstrap check exact.

### Order of work

Each stage is its own pull request and is checked before the next starts.

1. **Lexer.** Both compilers print the tokens of a file in one text format (kind, line, column, text, value). The
   Python side gets a small dump command next to the existing lexer.
2. **Parser.** Both print the syntax tree in one S-expression format.
3. **Modules.** Both print the merged program after names are prefixed, and the file table.
4. **Type checker.** Both print the checked program: every struct, enum and instance in the order the checker
   records them, the list and map types used, and every function body with the type of each expression. The
   checker's error messages are compared on every failing program.
5. **C emitter.** The C output is compared byte for byte. From here the dumps above are kept only as debugging aids.
6. **Driver.** `nlsc build` calls the C compiler with the flags and cache rules of `compiler.build`.
7. **Default.** `neuralese c`, `build` and `run` take their C from `nlsc` for every program (at first only those
   without project packages or a component; both were added later), and later `check`, `js`, `run --js`, `web` and `build --web` too;
   `NEURALESE_COMPILER=python` picks the Python compiler. `nlsc` is built from
   `compiler/*.nls` by the Python compiler the first time and kept in the cache as `nlsc_<hash of its sources, the
   standard library, the runtime and the Python compiler>` (`src/neuralese/compiler/selfhost.py`). Since decision
   0034 it is built from a checked-in C seed instead, without Python.

### How the two compilers are compared

The test corpus is every program the test suite already compiles. A recording hook around `neuralese.compiler.to_c`
writes each source, its path and the result (the C text, or the error message) to a corpus directory during one
`pytest` run; the examples, the benchmarks and every standard library module (through a one-line program that
imports it) are added to it. `tests/selfhost/` then runs the stage being checked over the whole corpus through both
compilers and requires identical output. The report for each stage gives the number of programs matched out of the
total and the compile time of both compilers.

Because the Python compiler keeps changing (threads, the JavaScript back end, cryptography), the corpus is recorded
from main each time. Beside the corpus, `tests/selfhost/samec.py` wraps `to_c`, `to_js` and `to_web` for the whole test suite:
every program a test compiles goes through `nlsc` too, and the test fails if the C, the JavaScript or the error
differs, so a change to one compiler that is not made in the other fails its own tests.

### The bootstrap path

```
stage 0   the Python compiler
stage 1   stage 0 compiles compiler/main.nls     -> C1 -> cc -> nlsc1
stage 2   nlsc1 compiles compiler/main.nls        -> C2 -> cc -> nlsc2
stage 3   nlsc2 compiles compiler/main.nls        -> C3
```

The bootstrap passes when C2 is identical to C1 and C3 is identical to C2. C1 = C2 holds only if the new compiler
reproduces the Python one exactly on its own source, which is a program of several thousand lines that uses most of
the language; C2 = C3 shows the compiled compiler behaves the same as the one built by Python. After the bootstrap
passes, `nlsc` can build releases without Python, and the Python compiler stays as the reference until the owner
decides to retire it.

### Design of the new compiler

- **Typed tree out of the checker.** The Python checker writes `.ty` onto nodes, replaces some nodes (`FuncRef`,
  `EnumLit`) and deep-copies a generic function for each instance. Neuralese structs are values and a recursive
  enum refers to itself through a list, so the new checker reads the untyped tree and returns a new typed tree, one
  per instance. The C emitter reads only the typed tree.
- **Errors as values.** The Python checker raises `TypeErr` and in a few places catches it to try a type and fall
  back (inferring generic arguments, closures whose parameter types come from other arguments). The new checker
  returns `Result<_, Diag>` and uses `?`, so those trial checks work the same way. A trial in Python can record new
  list types or instances before it fails, and those stay recorded; the new checker keeps the same side effects in
  the same order, because they decide the order of declarations in the C.
- **Types as an enum**, with a canonical text form (the same as `tag()` and `show()` in Python) used as the key of
  every map that Python keys by a tuple type.
- **Strings are built in lists and joined once** (`strings.join` is linear), never by `+=` in a loop.
- **Order.** Python dicts and Neuralese maps both keep insertion order; where Python sorts (`sorted(..., key=tag)`)
  the new compiler sorts by the same key with `lists.sorted`.
- **Python behaviour copied on purpose**: `repr()` of strings in error messages (quote choice and escapes), column
  numbers counted in characters rather than bytes, and float literals printed the shortest way that reads back
  (already the behaviour of `str(float)`; checked on 0.1, 1e16, 1.5e-05, 2.5e+300 and 3e-310).

### Gaps in the language found so far

Checked while reading the compiler. Each is either a small pull request of its own or reported, not worked around.

| Gap | Needed for | Plan |
|---|---|---|
| Bitwise operators, logical shift right, 64-bit wrapping multiplication | string literal hashes in the C | the bitwise operators pull request (in progress) |
| `str +=` in a loop copies the whole string each time | building the C text | not needed if the emitter joins lists; reported already by the bytes work |
| An integer literal past 64 bits: Python reads it and the C compiler rejects it later; `int(str)` in Neuralese stops with overflow | the lexer | the new compiler reports it as a syntax error; the Python lexer gets the same check in the lexer pull request |

## Options considered

- **Port the design, not the output.** Freer, but then nothing checks the new compiler except the test suite run
  through it, and the bootstrap check is only C2 = C3. Matching the Python output gives an exact reference for every
  stage.
- **Grow the new compiler inside `lib/`.** The compiler is a program, not a library others import; `compiler/` keeps
  it apart, as in other language repositories.
- **Write the C emitter first, behind the Python front end.** Saves nothing: the emitter depends on the checker's
  results, which only exist in Python objects.

## Consequences

Until the bootstrap passes, a change to the language is made in the Python compiler first and then in the new one;
the comparison check shows when they differ. The Python compiler's quirks become the new compiler's until the
owner decides to change them, after which both are changed together or the Python compiler is retired.
