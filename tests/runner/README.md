# nltest

The test runner for this repository, written in Neuralese (`tests/runner/*.nls`). It runs the cases in
`tests/cases/**/*.nlt` on several worker processes at once, and beside them the tests still in Python
(`tests/**/test_*.py`) until they are moved: pytest collects those, and nltest runs each test file as a pytest process
of its own and reports its tests with the cases. `make test` runs nltest. Why and how: [decision 0026](../../docs/decisions/0026-test-runner.md).

```
make test                                   # everything: the cases and the Python tests
build/nltest                                # every case (make test builds build/nltest)
build/nltest compiler/basics                # one file: tests/cases/compiler/basics.nlt
build/nltest 'compiler/basics::test_input'  # one case; a parametrized name without [..] picks all of them
build/nltest -k 'json and not error'        # cases whose id holds these words (and, or, not, brackets)
build/nltest --lf                           # what failed last time
build/nltest tests/std/test_http.py         # a Python test file (or tests/AREA, or FILE::TEST)
build/nltest --no-pytest                    # the cases only
build/nltest -x -v                          # stop at the first failure, one line per case
```

| Option | |
|---|---|
| `-j N` | worker processes (default: the number of CPUs) |
| `-k EXPR` | select by words in the id, as pytest's `-k` |
| `-x`, `--maxfail N` | stop after the first, or the Nth, failure |
| `--lf` | only the cases that failed in the last run (all of them when none did) |
| `-v`, `-q` | a line per case; or only failures and the summary |
| `--list` | print the ids that would run, run nothing |
| `--durations N` | the N slowest cases |
| `--junit FILE` | JUnit XML, as `pytest --junitxml` |
| `--timeout S` | seconds a case may take before it is stopped and failed (default 600) |
| `--run-timeout S` | seconds one program run may take (default 60, as `tests/support.py`) |
| `--python PY`, `--no-pytest` | the Python that runs the tests not moved yet (default `PYTHON` or `python3`); or none |
| `--nlsc PATH`, `--node PATH` | the compiler (or `NLSC`) and node (or `NEURALESE_NODE`; `0` turns JavaScript runs off) |
| `--root DIR` | the repository (default: the working directory) |

Exit codes are pytest's: 0 all passed, 1 a case failed, 2 a usage or case file error, 5 nothing selected. Each run
keeps the cases' times (to start the slow ones first) and what failed (for `--lf`) in `build/nltest-state`.

`-k` goes to pytest's collection too, as pytest's own `-k`. A Python test file is not split between processes,
because some files keep state between their tests (a random generator made once for the module), unless it has the
line `# nltest: one process per test`, which says its tests are independent. The files in `tests/collectives` run one
at a time, because each checks for shared-memory files the others leave while they run.

A failure names the case file and line, the step, what was expected and what came out: a line diff of the output,
the exit code with the signal or panic it stands for, and the end of standard error. A case that the runner itself
could not run (a missing file, a compiler that stopped) is an error, not a failure, as in pytest.

## Case files

```
# Comments start with # between cases.
=== test_string_methods
--- src
fn main() {
    print("a,b".split(","), " x ".trim())
}
--- out
["a", "b"] x
=== test_panics_on_a_bad_index
--- src run
fn main() { let xs = [1]; print(xs[3]) }
--- code
101
--- panic
panic at line 1: index 3 out of range for a list of 1
```

A case is `=== name`, then optional headers, then one or more steps. Each step starts with `--- src KIND` and
holds a program; the sections after it belong to that step.

| Kind | What the step checks (the same as `tests/support.py`) |
|---|---|
| `ok` (default) | `ok()`: the program built optimised and with AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer exits 0 and prints `out` exactly, with no sanitizer report; its JavaScript build on node prints the same |
| `run` | `run()`: the optimised build, checked against the sections given; its JavaScript build must exit, print and panic the same as the native one |
| `asan` | `run(sanitize=True)`: the sanitized build, checked against the sections given |
| `tsan` | `tsan()`: built with ThreadSanitizer, exits 0, prints `out`, no race reported |
| `error` | the program does not compile, and the message contains `error` |
| `error-js` | the JavaScript back end (`nlsc js`) refuses the program, and its message contains `error` |
| `web` | `neuralese build --web` on the program (saved as `app.nls` in the case's folder, next to its `--- file` sections, unless `at=` names a path) into `dist/` there, as a development build (React's warnings show), then `tests/web/dom.mjs` runs the built page in jsdom, starting from the HTML the build wrote, with the `--- dom` steps. Its output is what the build printed (`build: ` and each line, its notes included), then one line per snapshot (`html: ` and the markup, or `title: `) and per console line (`log: `), checked with `out-has` and `out-not`; the page's errors are its stderr, and any error fails the step unless `err-has` expects it. `--- built` checks the files it wrote, `--- js-has` the JavaScript module. With `--- error`, the build must fail with that text. `--- env` applies to the build. Skipped without node or the tests/web packages (`npm ci --prefix tests/web`) |
| `nlsc=CMD` | `nlsc CMD FILE [AT]` (tokens, tree, resolved, checked) run in the case's folder exits 0 and prints `out` exactly. `out` holds what the Python compiler gives (`tests/selfhost/dump.py`); with `at=`, the program is written at that path first |

| Section | |
|---|---|
| `--- src KIND [at=PATH]` | the program; `at` is the path it is compiled at (from the repository root), for imports and error messages |
| `--- stdin` | standard input |
| `--- out` | the exact standard output |
| `--- out-close RTOL [ATOL]` | standard output with a tolerance on its numbers (`run` and `asan` steps): the text between them is exact, and each number must be within ATOL + RTOL * \|expected\| (ATOL defaults to RTOL), as `numpy.testing.assert_allclose` checks; `nan` matches `nan` |
| `--- code` | the exit code (101 is a panic) |
| `--- panic` | the `panic at ...` line of standard error |
| `--- out-has`, `--- out-not`, `--- err-has`, `--- err-not` | lines that standard output or error must contain, or must not |
| `--- error [type\|syntax]` | text the compile error contains; `type` or `syntax` also checks which kind of error it is |
| `--- args`, `--- env` | command-line arguments, one a line; `NAME=value` lines |
| `--- dom` | a `web` step's steps for `tests/web/dom.mjs`, as JSON (`[{"html": true}]` when left out): clicks, typing, waits, faked `fetch`, WebGL and WebGPU |
| `--- built FILE`, `--- built-not FILE` | a `web` step: lines a file the build wrote (a path in `dist/`; a `*` in its last part matches) contains, or does not; `built-not` with no lines says the build wrote no such file |
| `--- js-has`, `--- js-not` | a `web` step: text the JavaScript module (`neuralese web`) contains, or does not |
| `--- file NAME`, `--- dir NAME` | a file or folder made in the case's own folder: before the first step when written before it, else just before the step it follows |

`$WORK` anywhere in a step (the program, its path, arguments, files, expected output) stands for the case's own
folder, which is new and empty for every run. `$NLSC` in a step's `--- args` and `--- env` stands for the compiler
nltest runs with. Programs run with the repository as their working directory.

| Header | |
|---|---|
| `skip: reason` | always skipped |
| `needs: node` | skipped when that tool is missing (`node`, `tsan`, or `web` for the tests/web packages) |
| `needs: gpu` | run on a GPU the NVIDIA driver finds; where there is none the programs are still compiled and built, and only running them is skipped |
| `fake: cuda cublas nccl` | run against the stand-in libraries in `tests/gpu` (`fake_cuda.c` and the others), built once per run, with none of the `NLS_*` and `FAKE_*` settings of the shell nltest runs in; cuBLAS and NCCL are there only for a case that names them |
| `timeout: S` | seconds for this case |
| `serve: CMD` | a server for the whole case, such as `$NLSC neuralese dev app.nls --port $PORT`: run in the case's folder (after its first `--- file` sections are written) with the repository's runtime, standard library and web packages, it must take connections on `$PORT`, a free port, within 60 s. The steps read the port as `NLTEST_PORT` and talk to it, with `std.http` for example. After the last step, or the first that fails, the server and all it started are stopped; a failure shows the end of its output |

The text of a section is its lines, each ending with a newline. `nonl` after a section name (`--- out nonl`) drops
the last one. A line starting with a backslash loses it, so a line of text that starts with `===`, `---` or `\` is
written `\===`, `\---` or `\\`.

## Moving tests

`python tests/runner/convert.py tests/AREA/test_NAME.py` moves the tests of one pytest file whose bodies only build
programs, write files in `tmp_path`, call `ok()`, `tsan()`, `run()` and `to_c()` under `pytest.raises`, and assert
on what `run()` gave in the forms nltest checks (`code == 3`, `out == "..."`, `"x" in err`, `"x" not in out`,
`panic_line(err) == "..."`). It runs them under pytest with every such call and assert recorded (each assert still
runs as written), writes the cases, runs them under nltest and compares the outcome of every test, checks that
nltest fails every case when its expectations are broken, and only then deletes the Python tests. A test it cannot
move that way stays in Python and is moved by hand, in batches, each checked the same way.
`python tests/runner/convert_dumps.py` did the same for the tests that compare a pass of nlsc with the Python
compiler's (`tests/selfhost`), and `python tests/runner/convert_numpy.py FILE --only NAMES` for tests that compare a
program's results with NumPy's: it stores NumPy's results as `out-close` references with the test's tolerance.

## Both compilers

nltest builds with nlsc only. `tests/selfhost/test_cases_samec.py` (pytest) compiles every program in `tests/cases`
with both compilers and fails when the C, the JavaScript or the error differs, as the pytest suite does for its own
programs, and checks that every `nlsc=` step still expects what the Python compiler gives. After a deliberate change
to the Python compiler's dumps, `python tests/selfhost/test_cases_samec.py --refresh` writes the new outputs into the
cases.
