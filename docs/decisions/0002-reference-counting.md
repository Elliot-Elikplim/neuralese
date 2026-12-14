# 0002. Manage memory with compiler-inserted reference counting

Date: 2026-12-12. Status: accepted.

## Context

Programs need automatic memory management with predictable latency (servers, and later real-time and GPU work),
and the language must stay simple to write.

## Decision

Strings, lists, maps, closures and enum payloads carry a reference count. The compiler inserts every retain and
release: parameters are borrowed, results are owned, temporaries are released at the end of their statement, and
literals are immortal (count -1). Structs and enums are values, copied on assignment.

## Options considered

A tracing garbage collector: simpler code generation, but pauses and a runtime to tune. Ownership and borrowing as
in Rust: no counting cost, but a much harder language to learn and to check. Manual memory management: unsafe.

## Consequences

Memory is freed as soon as it is unused, with no pauses. Reference cycles leak; the language currently cannot
create them (closures copy their captures and values are copied), and weak references will be needed if shared
mutable graphs are added. Every copy of a counted value costs an increment and a decrement; the measured numbers in
docs/performance.md include that cost.
