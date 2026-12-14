# 0034. Building nlsc without Python: a checked-in C seed

## Context

Until now the first `nlsc` was built by the Python compiler (`src/neuralese/compiler/`, decision 0007): `make nltest`
ran `tests/runner/nlsc_path.py`, and `selfhost.nlsc()` called the Python compiler to turn `compiler/*.nls` into C.
That made Python, and the 11,000 lines of the Python compiler, part of building the language, and the owner wants
nothing to depend on Python.

`nlsc` already compiles itself. On commit 12fad4a, `nlsc c compiler/main.nls` gives 9,284,470 bytes of C (172,293
lines, with the runtime written into it, so it is one file with no includes of ours). The compiler built from that C
gives the same C again, byte for byte, and so does the one built after it. The C holds no paths of the machine it
was made on. Built with `-O0` it compiles in 9 s; with `-O2`, in about 55 s.

## Decision

`bootstrap/nlsc.c` is a checked-in copy of that C: the seed. `bootstrap/build.sh OUT` builds the compiler from
`compiler/*.nls` with nothing but a C compiler and a POSIX shell:

1. Build the seed with `-O0` (9 s) and let it compile today's `compiler/main.nls` to C (stage 1).
2. If that C is the seed itself, the seed is current and the C is final. Otherwise build stage 1 with `-O0` and let
   it compile the sources again (stage 2), so the compiler that comes out was compiled by today's code generator, not
   the seed's.
3. Build the final C with `-O2` into OUT.

With a current seed that takes about 65 s; with an older one, about 75 s. It happens once per version of the
compiler's sources:

- `make nlsc` builds `build/nlsc`, again whenever `compiler/*.nls`, `lib/std`, the runtime or the seed change, and
  keeps the final C as `build/nlsc.c`. `make nltest` and `make test` build with it; no step of `make` runs Python
  to build a compiler any more.
- `selfhost.nlsc()`, which the `neuralese` command and the Python tests use, takes `NEURALESE_NLSC` when it is set
  (`make test` sets it to `build/nlsc`, so the tests build no second compiler) and otherwise runs
  `bootstrap/build.sh` and keeps the result in the build cache, keyed by the hash of the sources, the standard
  library, the runtime and `bootstrap/`. The installed package carries `bootstrap/` as `neuralese/bootstrap`.

### When the seed changes

The seed only has to compile today's sources; it does not have to be today's compiler. So it is not refreshed on
every change to the compiler: each new seed adds about a megabyte to the repository's history, and agents changing
the compiler in parallel would otherwise conflict on it. It is refreshed when:

- the compiler's own sources start using something the seed cannot compile (a new piece of syntax used inside
  `compiler/*.nls`). The feature is first added to the compiler without using it there; `make seed` then makes
  `bootstrap/nlsc.c` the C that `build/nlsc` gives for the sources, and only once a compiler built from that C gives
  the same C again; after that the sources may use it.
- a bug in the seed's code generator would make stage 1 wrong. Stage 2 is compiled by stage 1, so a seed bug only
  matters when it breaks stage 1 itself.

`bootstrap/nlsc.c` is marked as generated and without diffs in `.gitattributes`. It is never edited by hand.

### Trust

The seed is C that people do not read. Anyone can check that it is what the sources say: build `nlsc` from the
seed, let it compile `compiler/*.nls`, and compare with the seed (`make seed` refuses a seed that does not rebuild
itself the same). Reproducing it from outside, without trusting any earlier `nlsc`, still goes through the Python
compiler while that exists: the Python compiler and `nlsc` give the same C for `compiler/main.nls` (apart from the
final line break that `print` adds), which is how the first seed was checked.

## Consequences

- Building the language needs a C compiler and `sh`, not Python. The Python compiler is no longer part of the build.
  It is still used as a reference by the comparison tests (`tests/selfhost/samec.py`,
  `tests/selfhost/test_cases_samec.py`), by the pytest files that call it directly, by the tensor kernel language
  (`src/neuralese/kernels`) and when `NEURALESE_COMPILER=python` is set. Removing it is the next step, once those
  tests have moved to nltest cases.
- The first build on a new machine takes about 65 s instead of about 30 s, because the seed is compiled before the
  compiler. Later builds use the cache, as before.
- The repository is about 9 MB larger in a checkout (about 1.3 MB compressed in its history).
