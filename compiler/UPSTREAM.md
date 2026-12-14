# Python compiler changes to port

The self-hosted compiler is ported from the Python compiler as it stood when each stage was written. Changes that
land in `src/neuralese/compiler/` after that have to be ported too, so that the bootstrap (C1 == C2 == C3, see
docs/decisions/0007-self-hosted-compiler.md) covers everything on main. This list is kept by the self-hosted
compiler work; add a line when a pull request changes the Python compiler.

Stages done so far: lexer, parser, resolve and type checker, ported from main as of #37 (bitwise operators from #22 included), and the C emitter, ported from main as of #42 (with #31 and #42). The bootstrap passes: C1 = C2 = C3 for `compiler/main.nls`. Later merges to main changed only std and the runtime (#33, #39, #40, #44, #53, #57) or were ported in the same pull request (#62, a closing bracket on its own line) apart from the ones listed below.

## On main, not yet ported

| PR | Change | Python files | Self-hosted stage |
| --- | --- | --- | --- |
| #50 | CI speed-up: build cache and flags | `__init__.py` | driver (flags, cache key and cache-hit marking ported in compiler/driver.nls) |

## Ported from main

| PR | Change | Where |
| --- | --- | --- |
| #65 | Generic instances nest at most 32 deep | compiler/check.nls (#66) |
| #46, #52 | `@derive`: Eq, Ord, json.Encode, json.Decode | parser (#61), compiler/derive.nls, run from resolve.nls before names are resolved |
| #41, #48 | Tasks: `task(f)`, `Task<T>`, `.await`, `is_done`, waits on channels and threads | compiler/check.nls, compiler/cgen.nls |
| #43, #51 | `Tensor<D>` in programs, low precision types | compiler/tensors.nls, compiler/check.nls, compiler/cgen.nls |
| #55, #56 | std.data and data loaders (runtime order, tensors in `nls_` externs) | compiler/check.nls, compiler/cgen.nls |
| collectives | std.dist: `nls_dist_` externs add nls_dist.h after the tensor runtime | compiler/cgen.nls, in the same pull request |
| json in Neuralese | A field read from a parameter is borrowed, not counted | compiler/cgen.nls, in the same pull request |

## Only in the self-hosted compiler

GPU programs (docs/decisions/0012-gpu.md): `@kernel`, `.launch`, `Tensor.to` and `std.gpu` are in compiler/kcheck.nls,
compiler/ptx.nls, compiler/check.nls and compiler/cgen.nls, with no Python version. The Python compiler stops at
`@kernel` (attributes go before structs and enums there), and `tests/selfhost/samec.py` leaves GPU programs out of
its comparison. A program that uses the GPU gets `std.gpu` added when it did not import it (`resolve.load_with`,
called from `dumps.c` and `dumps.ptx_text`), for the matmul kernels the runtime launches.

The tensor kernel language (docs/reference/kernels.md) is in compiler/klang.nls (source to NLZ) and compiler/kc.nls
(NLZ to C), commands `nlsc nlz` and `nlsc kc`. Its `grad` builtin is worked out in compiler/kgrad.nls
(docs/decisions/0014-kernel-gradients.md), which has no Python version either. Its Python version was deleted after both gave the same NLZ, errors
and C on every example and test program; `src/neuralese/kernels` now only calls nlsc and runs the C.

Runtime code written in Neuralese (docs/decisions/0018-runtime-in-neuralese.md) is compiled by `nlsc rt`
(compiler/rtgen.nls) into the generated part of a runtime header. The Python compiler only reads the committed C.

## Kept the same by the tests

`tests/selfhost/samec.py` runs on every test run (it is installed by `tests/conftest.py`). Each time a test
compiles a program with the Python compiler, the self-hosted compiler compiles it too, and the test fails if the C,
or the error, differs, and the same for the JavaScript of every program run on Node. So a pull request that changes
the Python compiler without this port fails its own tests.
GPU programs are left out, since only the self-hosted compiler builds them. `NEURALESE_SAMEC=0` turns the check
off for a run.

## Other back ends

These are not needed for the bootstrap, which builds native executables through C, but the self-hosted compiler
needs them before the Python compiler can be retired.

| PR | Change | Python files |
| --- | --- | --- |
| #24 (merged) | JavaScript target: `neuralese js`, `run --js` | codegen_js.py |
| #38, #49 (merged) | Components, markup, React output, `build --web` | lexer.py, parser.py, nodes.py, resolve.py, typecheck.py, codegen_web.py, web.py |

For #38 and #49, the self-hosted compiler reads component declarations and markup, and `compiler/check.nls` checks
them as typecheck.py does (the `component` lines of `nlsc checked`, compared in `tests/selfhost/test_check.py`).
`nlsc c` gives to_c's error for a program with a component. The React output is ported (below), and so is web.py:
`compiler/webbuild.nls` bundles the module with esbuild and writes the hashed script and index.html (`nlsc
build-web`), and `build_web` in web.py calls it for every program the self-hosted compiler takes. The files match
web.py's byte for byte (`test_self_hosted_build_matches_python`); the gzipped size it reports comes from gzip(1) and
can differ from zlib's by a few bytes. Stage 3 styling has no Python counterpart: `compiler/css.nls` checks `theme` and `style` blocks and writes the
stylesheet, `compiler/jsgen.nls` renames the classes, and `nlsc build-web` writes `app.HASH.css` next to the script.

For #24, `compiler/jsgen.nls` is codegen_js.py and `nlsc js FILE PATH` its output. It writes the same JavaScript byte
for byte, temporary names included, and reports what the target cannot run (`unsupported`, a line and the
message) where codegen_js.py raises `Unsupported`. `tests/selfhost/samec.py` compares it on every program the tests
run on Node. The checker gives two things the JavaScript needs and C does not: the fields of a struct literal in
the order they were written (their values are evaluated in that order) and the first line that uses a tensor.

For codegen_web.py, the same file has the component output (a `comp` field on the generator in place of the Python
subclass) and `nlsc web FILE PATH` prints the module for the page, whose root is the `App` component. samec compares
it on every program the web tests compile.

## Package tools

`src/neuralese/pkg` (manifests, the lock file, git sources and the `neuralese new|add|remove|fetch|tree|vendor|test`
commands) is not part of the compiler, but the `neuralese` command cannot drop Python until it is ported. The port
is in progress: `compiler/toml.nls` is toml.py, `compiler/semver.nls` is semver.py, `compiler/manifest.nls` is
manifest.py, `compiler/lockfile.nls` is lock.py and `compiler/pkgsrc.nls` is source.py (`compiler/pkgutil.nls` has
the Python string and path functions they need), with `nlsc toml`, `semver`, `manifest`, `setdep`, `lock`, `relock`
and `pkgsrc` to run them. pkgsrc.nls runs git, find, rm, mkdir, mktemp and chmod through the shell, so the
standard library needs nothing new for it. `tests/selfhost/test_pkg.py` compares them with the
Python modules, errors included. They differ on purpose where Python stops with an exception of its own rather than
a message for the user: numbers past 64 bits, `[[a.b]]` after an `a` that is an array of tables, a manifest
whose dependency path or `c-sources` entry is not a string, and a lock file value of the wrong type are errors with a
message, and a symbolic link to a folder inside a package is refused like any other link (os.walk does not report
it).

`compiler/project.nls` is project.py: resolution by minimal version selection, fetching, the lock file, vendoring
and the tree, run as `nlsc project DIR packages [locked] [dev] | fetch [locked] | vendor | tree`. The commands use
nlsc for all of the package work whenever the self-hosted compiler is available: `Project` in project.py calls
`nlsc project` and `nlsc manifest`, and `neuralese add` and `remove` call `nlsc pkgsrc tags` and `nlsc setdep`.
The Python modules stay as the reference and run with `NEURALESE_COMPILER=python`. `tests/selfhost/test_project.py`
sets each case up twice and checks that both write the same lock file byte for byte, give the same packages and
tree, and fail with the same message; tests/pkg runs on nlsc.

## The neuralese command

`compiler/cli.nls` is cli.py: `nlsc neuralese ARGS...` reads the command line as `neuralese ARGS...` does and runs
every command (check, c, js, web, build, build --web, run, run --js, nlz, launch, new, add, remove, fetch, tree,
vendor, test), finding the project and writing the packages file the compiler reads (NEURALESE_PACKAGES, set with
`os.set_env`) itself. cli.py hands every run to it when the self-hosted compiler is in use, and every native run of
a tensor kernel (std.kernels runs the C, std.npy reads and writes the .npy files) with either compiler; it keeps
only `--interp`.
`tests/selfhost/test_cli.py` runs each case through both and checks that the exit code, the output and the errors
match. One difference on purpose: after the file, `run` passes everything to the program, options too, where
argparse in cli.py stops at an unknown option. What is still Python: `--interp` (the NLZ reference interpreter), the
Python compiler that builds the first `nlsc`, and the `neuralese` entry point that starts nlsc.
