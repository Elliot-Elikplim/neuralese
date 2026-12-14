# 0003. Write the first compiler in Python, then self-host

Date: 2026-12-12. Status: accepted.

## Context

The compiler has to exist before the language can compile anything, including itself. While the language design
is still changing, the compiler is rewritten often.

## Decision

The first compiler (the bootstrap compiler) is written in Python. It produces C and native executables; compiled
programs do not use Python at run time. Once the language has the features a compiler needs (traits, a growing
standard library, file and process I/O), the compiler will be rewritten in Neuralese and built by this bootstrap
compiler, as Rust (first compiler in OCaml) and Go (first compiler in C) did.

## Options considered

Writing the first compiler in C or Rust: faster compiles, but slower to change while the language is in flux.
Writing it in Neuralese from the start: impossible before a compiler exists.

## Consequences

Compile times are those of a Python program plus the C compiler (builds are cached by a hash of the C source).
Running programs is unaffected. Installing the compiler needs Python 3.10 or later and a C compiler until the
self-hosted compiler replaces it.
