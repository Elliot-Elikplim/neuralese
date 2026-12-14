# 0001. Compile programs to C11

Date: 2026-12-12. Status: accepted.

## Context

Neuralese programs must run as native executables at speeds close to C, on Linux first and on other platforms
later, without a virtual machine or garbage collector.

## Decision

The compiler emits one C11 file per program, with the runtime inlined, and builds it with the system C compiler
(`cc -O2`). Test builds also use AddressSanitizer and UndefinedBehaviorSanitizer.

## Options considered

LLVM IR directly: more control over code generation, but a large dependency and slower to iterate on while the
language is still changing. A bytecode virtual machine: simple, but an order of magnitude slower than native code.
Machine code from our own back end: the most work, with no benefit until the language is stable.

## Consequences

Every platform with a C11 compiler is a target, and the sanitizers check every test program for memory errors. The
generated C is readable, which helps debugging. Debug information maps to C lines, not Neuralese lines; a direct
LLVM or own back end can replace C later without changing the language.
