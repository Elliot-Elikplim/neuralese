# Contributing to Neuralese

Thank you for helping. Anyone can report a bug, review a pull request, write a proposal or send a change. Everyone in
the project's spaces follows the [code of conduct](CODE_OF_CONDUCT.md). Who decides what is in
[GOVERNANCE.md](GOVERNANCE.md).

## Where to start

Issues labelled [`good first issue`](https://github.com/Elliot-Elikplim/neuralese/labels/good%20first%20issue)
are small and well described. `help wanted` marks work the maintainers would welcome a pull request for, and
`E-mentor` marks issues where someone has offered to guide you. Comment on the issue before you start, so two people
do not build the same thing. The `A-` labels say which part of the repository an issue is about; the full label set is
in [scripts/github-labels.sh](scripts/github-labels.sh).

If you are new to the code, read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the compiler and
[docs/STATUS.md](docs/STATUS.md) for where the work stands.

## Reporting bugs

Search the [issue tracker](https://github.com/Elliot-Elikplim/neuralese/issues) first. A good bug report has
the smallest program that shows the problem, the command you ran, what you expected and what happened, and the
output of `neuralese --version`, `cc --version` and `uname -a`. A compiler crash, a C compiler error on generated
code, or a sanitizer report is always a bug.

## Local development

You need Python 3.10 or later and gcc or clang with AddressSanitizer support.

```
git clone https://github.com/Elliot-Elikplim/neuralese
cd neuralese
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
make test
```

`make test` runs the whole suite under nltest, the test runner written in Neuralese (`build/nltest`, see
[tests/runner/README.md](tests/runner/README.md)), on every core: the cases in `tests/cases`, and the tests still
written in Python, each file as a pytest process of its own. Each program test builds the program twice, optimised and
with AddressSanitizer and UndefinedBehaviorSanitizer, so a test failure can be a wrong output or a memory error. Builds
are cached in `/tmp/neuralese-cache` (set `NEURALESE_CACHE` to move it); delete it to force a rebuild. Both runners
share that cache. `build/nltest 'compiler/basics::test_input' -v` reruns one case, `build/nltest --lf` the ones that
failed, and `build/nltest tests/std/test_http.py` one Python test file. `python -m pytest` still runs the Python tests
alone, on one process.

New tests that compile a program and check what it prints, how it exits or the error it gives are written as cases
in `tests/cases` ([decision 0026](docs/decisions/0026-test-runner.md)).

CI splits the tests over parallel jobs, keeps the build cache between runs and reruns a failed test once. A test that
passes on the rerun is reported as flaky in the job summary instead of failing the run; known ones are listed in
`tests/flaky.txt`. Sanitizer reports are never rerun.

Some tensor kernel tests also compare results with an outside NLZ reference interpreter, which is not public yet.
Without it (`NLZ_PATH`, or `nlz` next to this repository) those tests are skipped; the NLZ interpreter written in
Neuralese (decision 0039) covers the same programs in `tests/cases/kernels`.

`make lint` runs `nlsc lint` on the Neuralese sources (whitespace, unused imports, em dashes; decision 0040) and ruff (lint and format check) on the Python; `make fmt` formats the code. CI runs both and the tests on every pull
request.

## Making a change

1. Open or find an issue for anything larger than a small fix, so the approach can be agreed first. Changes to the
   language, new std modules and anything that breaks existing programs need a proposal first: see
   [docs/community/PROPOSALS.md](docs/community/PROPOSALS.md).
2. Create a branch from `main` named by type: `feat/traits`, `fix/map-growth`, `docs/stdlib-http`.
3. Add tests. A language feature needs an output test, the compile errors it adds and, if it can fail at run
   time, a panic test. The [architecture document](docs/ARCHITECTURE.md) explains where each part of the compiler
   lives.
4. Update the documentation in the same change: the reference for language or library changes, and
   `CHANGELOG.md` under "Unreleased".
5. Run `make test` and `make lint`, then open a pull request against `main` and fill in the template. An owner of
   each area the change touches ([GOVERNANCE.md](GOVERNANCE.md#areas)) reviews it. It is merged with a squash merge
   once CI passes and it is approved. Nobody pushes to `main` directly.

Reviews can take a few days. If a pull request has had no answer for a week, comment on it to ask.

Commit messages are short and in the imperative ("Add map iteration over values"), with a body that explains why
when it is not obvious.

## License and sign-off

Neuralese is dual licensed under MIT and Apache 2.0. Contributions are accepted under the same terms, as described in
the [README](README.md#license): unless you state otherwise, what you submit is licensed to everyone under both
licenses, with no extra terms. Apache 2.0 says the same in its section 5.

There is no contributor license agreement (CLA) to sign. Go asks contributors to sign one, which gives Google rights
to relicense the code; Rust, also MIT and Apache 2.0, asks for none and relies on the licenses alone. Neuralese follows
Rust here, because a CLA would only be needed to change the license later and it puts people off a first pull
request.

Instead, each commit carries a sign-off: a `Signed-off-by: Your Name <you@example.com>` line, which `git commit -s`
adds. It says you agree to the [Developer Certificate of Origin](https://developercertificate.org/), version 1.1: that
you wrote the change or have the right to submit it under the project's licenses, and that the contribution and your
sign-off are recorded in public. The name should be one you are known by; the address can be GitHub's no-reply
address. The [DCO GitHub app](https://github.com/apps/dco) checks every pull request for sign-offs; one without them is
asked to add them (`git rebase --signoff main`, then push again).

## Writing style

Documentation and error messages are plain and specific. An error says what is wrong and, where it can, what to do:
`cannot find module nothing.here (looked for nothing/here.nls)`. Do not use em dashes.
