# 0026. nltest: the test runner written in Neuralese

Date: 2026-12-14. Status: accepted.

## Context

The owner asked for the test suite to move off pytest, because Python is slow, and for a test framework comparable
to pytest and better: the same pass, fail and skip results, clearer failure reports, and faster runs.

Where the time goes (measured on the cloud workspace, 4 CPUs, before this change):

- `make test` ran pytest on one process. About 1,830 tests, most of them compiling a Neuralese program and running
  it: `ok()` in `tests/support.py` builds the program twice (optimised, and with AddressSanitizer,
  UndefinedBehaviorSanitizer and LeakSanitizer), runs both, then compiles it to JavaScript and runs that on node.
- Each program is compiled to C by the Python compiler and again by `nlsc` (`tests/selfhost/samec.py`), to JavaScript
  by both, and then by `cc`. For a small program: `nlsc c` 3 ms, the Python compiler about 80 ms per target, `cc -O2`
  0.19 s, `cc` with the sanitizers 0.63 s, node 0.03 s. The C compiler dominates a cold run; the Python compiler and
  pytest's own overhead dominate a warm one, where the executables come from the build cache.
- pytest-xdist is in the dev dependencies but `make test` did not use it, so a 4-CPU machine ran one test at a time.

## Decision

- **A runner written in Neuralese**: `tests/runner/nltest.nls` (with `cases.nls`, `check.nls`, `report.nls`), built
  by `nlsc` into `build/nltest`. It runs every case in its own worker process, as many at once as there are CPUs,
  longest first by the last run's times. `make test` builds `nlsc` (from the C seed since decision 0034; before, the
  Python compiler built it), builds `nltest` and runs it; nltest also runs the tests still in pytest (see the last section).
- **Tests as data**: a moved test is a case in `tests/cases/<area>/<file>.nlt`, plain text holding the program, its
  input and what it must print, exit with, panic with or fail to compile with (format in `tests/runner/README.md`).
  The case keeps the pytest test's name, parametrized ids included, so results can be compared name for name.
- **The same checks as `tests/support.py`**: a step of kind `ok`, `run`, `asan` or `tsan` does exactly what `ok()`,
  `run()`, `run(sanitize=True)` and `tsan()` do: the same C compiler flags, the same sanitizer options, the same
  program timeout (60 s), the JavaScript build compared the same way, the same newline handling as Python's text mode,
  and the same build cache (same folder, same keys), so the two runners share executables.
- **pytest's interface where it is good**: selection by file, by id and by `-k` expressions, `-x` and `--maxfail`,
  `--lf`, `-v` and `-q`, `--durations`, JUnit XML, and pytest's exit codes (0, 1, 2, 5). Collection errors (a mistake
  in a case file) stop the run with the file and line, as pytest does.
- **Better failure reports**: the case file and line and the step; a line diff of expected and actual output (with
  whitespace shown where only it differs); the exit code with its meaning (a panic, or the signal that killed the
  program); the end of standard error; a case that hangs is stopped at its timeout and reported as failed; a case the
  runner itself could not run is an error, kept apart from failures; and the command that reruns it.
- **The compiler cross-check stays**: nltest builds with `nlsc` only. `tests/selfhost/test_cases_samec.py` compiles
  every program in `tests/cases` with both compilers and fails when the C, the JavaScript or the error differs, as
  `samec.py` does for the programs pytest builds. It is Python because the Python compiler it compares with is
  Python; it goes when the owner retires that compiler.
- **Moving tests**: `tests/runner/convert.py` moves the tests of a pytest file whose bodies only build programs and
  call `ok()`. For each file it records what each test compiles, writes the cases, runs the tests under pytest and the
  cases under nltest and compares the outcome of every test, checks that nltest fails every case when its expected
  output is broken, and only then deletes the Python tests. The other tests are moved by hand in batches, one pull
  request per batch, each checked the same way (outcome per test under both runners). Both runners keep working until
  the move is done; convert.py is deleted with the last batch.

### What stays in Python for now, and why

- `tests/selfhost/test_cases_samec.py`, above, and the bootstrap that builds the first `nlsc`.
- Tests that compare with NumPy or PyTorch results computed at test time (`tests/kernels`, `tests/gpu/test_nn.py`,
  `tests/gpu/test_gemm.py`, `tests/collectives`): they move once their reference results are written to files next to
  the cases (generated once by a script that needs NumPy or PyTorch, checked in, and compared by nltest), which is a
  batch of its own.
- Tests of Python code itself (`tests/selfhost/test_samec.py`, the parts of `tests/pkg` that test the Python package
  tools) go when that code goes.

## Consequences

- New tests that compile and run a program are written as cases, not Python.
- A failing case is rerun with `build/nltest 'file::name' -v`; `build/nltest --lf` reruns all failures.
- The step kinds cover what `support.py` checks. Tests that need something else (files written by the program,
  servers, several processes) need a new section or kind in `check.nls` when they move; the format is meant to grow
  that way rather than through code in each test.

## Results of the first batch

Measured on the cloud workspace (4 CPUs), each run starting with an empty build cache:

- Before: `make test` (pytest alone) ran 1,903 tests in 38 min 53 s. The 447 tests moved in this batch took 440.5 s
  of that.
- After: `make test` ran the 448 cases (the 447 moved tests and nltest's own test) under nltest in 129 s, then the
  1,492 tests left in pytest in 28 min 17 s: 31 min 32 s in all.
- Every moved test gave the same outcome under both runners, and every one failed under nltest when its
  expectations were broken (convert.py's check). One moved test, `compiler/tasks::test_each_thread_runs_its_own_tasks`,
  depends on timing (a task that sleeps 20 ms): during the move it failed once under nltest while the machine was
  loaded, and passed under both runners when run again. It is moved as it was; making it independent of timing is a
  separate change.

## Second batch: the compiler comparison tests

The tests that compare a pass of nlsc with the Python compiler's (tokens, tree, resolved, checked) moved as steps of
kind `nlsc=CMD`: the case holds the program and the Python compiler's output, nltest checks that nlsc prints exactly
that, and `tests/selfhost/test_cases_samec.py` checks that the stored output is still the Python compiler's (with
`--refresh` to write it again after a deliberate change). 385 tests moved from the lexer, parser, checker and
resolver tests, each with the same outcome under both runners and failing under nltest with its expected output
broken. `test_derive.py` (one case expects 520 KB of output) and `test_cgen.py` (whole C files) stay in Python.

Moving them showed where those files spent their time: each test module built nlsc again from source with the
Python compiler (`compare.build_nlsc()`, about 65 s each, five modules). It now takes the compiler from the build
cache (`selfhost.nlsc()`, keyed by the hash of `compiler/*.nls`), which is the same compiler.

## nltest runs the Python tests too

`make test` now runs only nltest. Besides the cases, it collects the pytest tests (`pytest --collect-only`) and runs
them as jobs in the same pool, one pytest process per test file, longest first by the last run's times. The pytest
hook in `tests/conftest.py` writes each test's outcome, time and failure text to a file nltest names
(`NLTEST_PYRESULTS`), so a Python test is reported like a case: in the progress line, the failure section, the short
summary, `--lf`, `--durations` and the JUnit file. `build/nltest tests/std/test_http.py` runs one file.

Two rules keep results the same as one pytest process:

- A file is never split between processes. Some modules draw random inputs from a generator made at import
  (`tests/kernels/test_grad.py`), so a test's input depends on which tests of its file ran before it. Splitting by
  test made `test_grad_inside_a_loop_body_trains` fail once.
- The files in `tests/collectives` run one at a time, since they check that no shared memory segments are left in
  `/dev/shm`, which another collectives test running at the same time would break.

On the same workspace (4 CPUs, warm build cache), `make test` ran all 2,103 tests (1,977 passed, 126 skipped) in
150 s. The pytest part alone took 21 min 52 s before this change.

## Servers in cases

Some programs only show what they do while they run as servers (`neuralese dev`, and later the production
server). A case can start one with the `serve: CMD` header: nltest picks a free port, runs the command in the case's
folder in a session of its own, waits until the port takes connections, runs the steps with `NLTEST_PORT` set, and
stops the whole session afterwards (SIGTERM, then SIGKILL). The steps are ordinary Neuralese programs that talk to the
server with `std.http` and change files with `std.fs`, so the runner needs no HTTP checks of its own. The command
runs under `timeout` as well, so a server cannot outlive a case that nltest stops for taking too long. The first
user is `tests/cases/selfhost/dev.nlt`, which replaced `tests/selfhost/test_dev.py`.

## NumPy results as stored references

The tests of `tests/compiler/test_tensors.py` that compare a program's results with NumPy's (and ml_dtypes' for the
low precision types) moved as cases whose expected output is NumPy's result, written once by
`tests/runner/convert_numpy.py` and checked in, with the tolerance the test allowed: the section
`--- out-close RTOL [ATOL]` checks each number of the output within ATOL + RTOL * |expected| and the text between the
numbers exactly, as `assert_allclose` does. 32 tests moved; each gave the same outcome under both runners, failed with
its expectations broken, and failed again with only one number of each stored result changed. Each program runs as a
`run` and an `asan` step, both checked against the reference; the Python test also required the two builds to print
the same text, which the reference makes nearly the same check.

The matrix product test stays in Python: it makes its inputs in the program, and the products are too large to store
(over 75,000 numbers for one case). The file now has the line `# nltest: one process per test`, so nltest runs its
four parametrized tests side by side. That file and the tensor cases took 335 s and 164 s of one run before; they now
take 24 s together.

## Library results as stored references

The same tool (`tests/runner/convert_numpy.py`) moves tests whose expected output another implementation computes
at test time: hashlib for SHA-2, SHA-3, SHAKE and HMAC, OpenSSL (through the `cryptography` package) for X25519,
P-256 public keys, Ed25519, ECDSA and RSA, the Wycheproof and RFC vectors, and NumPy's generator for `std.random`.
The output those libraries gave is stored in the case. Tests whose inputs came from `os.urandom` now keep the inputs
drawn at the move, so they check fixed values instead of new ones each run. A test moves only when both runners give
it the same outcome and nltest fails it with its expectations broken; the rest stay in Python: the hedged signatures
(random by design), the signatures OpenSSL verifies (fresh keys each run), the AEAD tests (they set the environment
to pick the portable code), ML-KEM and the `std.random` errors.

## Tests of the C the compiler writes

Tests that called the Python compiler to look at the C it writes (no stack checks without tasks, no thread runtime
without threads, the names of specialised generics, appends instead of concatenation) and tests that expected a type
or syntax error from it are now cases that use nlsc: an `error` step for each error, and for the C, a program that
runs `nlsc c` on its own `--- file` sections and prints what it finds (the runner passes the compiler's path in
`NLSC`). 31 tests moved this way from eight files; each passes under nltest and fails with its expectations broken.
This is part of retiring the Python compiler. The component errors followed as `error` steps, and the step kind
`error-js` checks what the JavaScript back end refuses (`nlsc js`), for the modules that need the operating system and
for tensors: 33 more tests.
