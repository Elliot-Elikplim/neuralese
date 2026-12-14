# 0004. Repository layout

Date: 2026-12-12. Status: accepted.

## Context

The language moved out of the research repository into its own. Its layout should be the one contributors to
other language projects already know.

## Decision

Follow the layout of established language repositories (rust-lang/rust, golang/go, ziglang/zig, gleam-lang/gleam),
adapted to a Python package: the compiler, kernel compiler and C runtime under `src/neuralese/` (the PyPA src
layout), the standard library under `lib/std/` (as in Zig), tests split by area under `tests/`, documentation under
`docs/` split into reference, explanation and decision records, and a short root with README, CONTRIBUTING,
CHANGELOG and SECURITY.

## Options considered

A flat `neuralese/` package at the root: the old layout, which mixed the compiler, the kernels and the runtime.
Separate repositories for the standard library and the kernels: premature while they change together.

## Consequences

The standard library is shipped inside the wheel (`neuralese/lib/std`) and found from a source checkout too. Paths
in older notes (`neuralese/core/`, `std/`) no longer exist.
