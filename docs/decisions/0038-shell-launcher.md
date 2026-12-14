# 0038. The neuralese command without Python: a shell launcher and make install

## Context

Since decision 0034 the compiler builds from a C seed with only a C compiler, and every command already runs in
Neuralese (`nlsc neuralese`, `compiler/cli.nls`). The `neuralese` command itself was still the Python package's entry
point: `pip install .` put a Python launcher on the path that found `nlsc`, set `NEURALESE_STD`,
`NEURALESE_RUNTIME` and `NEURALESE_VERSION`, and ran `nlsc neuralese`. Using Neuralese still meant installing Python
and pip.

## Decision

- `bin/neuralese` is a POSIX shell script that does the launcher's job: it finds the compiler, the standard library
  and the runtime, sets those three variables (any already set win, as does `NEURALESE_NLSC` for the compiler) and
  runs `nlsc neuralese` with the arguments. It follows symbolic links to itself, so a link on the path works.
- It recognises two layouts. In an installation, it sits in `PREFIX/bin` next to `PREFIX/lib/neuralese`, which holds
  `nlsc`, `std`, `runtime` and `version`. In a checkout, it uses `lib/std`, `src/neuralese/runtime` and
  `build/nlsc`, and builds `build/nlsc` with `bootstrap/build.sh` when it is missing or older than any file of
  `compiler/`, `lib/std`, the runtime or `bootstrap/`; that check is one `find -newer`, so a launch with a current
  compiler costs a few milliseconds.
- `make install PREFIX=...` (default `/usr/local`) builds `build/nlsc` and runs `bootstrap/install.sh`, which copies
  the launcher, the compiler, the standard library, the runtime and the version into place. The compiler and the
  launcher are replaced whole (copied under a new name, then renamed); the standard library and the runtime are copied
  over what is there, so a file a newer version dropped stays until `PREFIX/lib/neuralese` is removed by hand. The
  script removes nothing itself.
- The version still comes from `src/neuralese/__init__.py`, the one place that holds it while the Python package
  exists; the installed copy keeps it in `lib/neuralese/version`.

`pip install .` keeps working and installs the Python launcher as before; both reach the same `nlsc neuralese`.

## Consequences

- Neuralese can be installed and used with a C compiler and `sh` alone. The README's getting-started steps use
  `make install`.
- `neuralese run --interp` (the NLZ reference interpreter) still needed Python and NumPy when this was written;
  decision 0039 moved it into Neuralese.
- `tests/cases/selfhost/launcher.nlt` runs the launcher from the checkout and from an installation reached through a
  link on the path, with none of the checkout's variables set. To let a case name the compiler it runs with, nltest
  now replaces `$NLSC` in a step's `--- args` and `--- env`.
