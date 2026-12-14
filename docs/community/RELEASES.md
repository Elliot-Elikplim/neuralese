# Releases and versions

Neuralese has not had a release yet. The first will be 0.1.0, the version already in `src/neuralese/__init__.py`,
which `neuralese --version` prints. This note says how versions are numbered and how releases are made once they
start. The owner accepted it on 2026-12-14.

## Version numbers

Versions follow [Semantic Versioning](https://semver.org/): MAJOR.MINOR.PATCH. One number covers the language, the
compiler, the standard library and the runtime, which ship together.

Before 1.0, as Cargo reads semantic versions:

- a MINOR release (0.2.0, 0.3.0) may break programs. Every break is listed in `CHANGELOG.md` under "Changed" or
  "Removed", with what to change in your code.
- a PATCH release (0.2.1) only fixes bugs and security problems and never breaks a program that worked.

Version 1.0 comes when the language and the standard library are stable enough to promise that programs keep
compiling, the way Go 1 does. That promise, and what it leaves out (for example the GPU modules, if they are still
moving), will be its own proposal.

## When releases happen

Rust releases every six weeks and Go every six months, each from a schedule that does not wait for features. Neuralese
takes the same idea at a slower pace: a MINOR release about every two months from `main`, with whatever has been
merged. A feature that is not ready waits for the next one.

A week before a release, `main` is in a freeze: only fixes, tests and documentation are merged. The owner announces
the freeze and the release date in a pinned issue.

PATCH releases come when needed, for regressions and security fixes, from a `release/0.N` branch made at the MINOR
release. Fixes land on `main` first and are cherry-picked to the branch.

## Which versions are supported

Before 1.0, only the latest MINOR release gets PATCH releases. Go supports each release until two newer ones are out;
Neuralese may do the same after 1.0. Security reports follow [SECURITY.md](../../SECURITY.md).

## Making a release

The owner, or an area owner the owner asks, makes each release:

1. Check that `make test` and `make lint` pass on `main` and that CI is green.
2. In `CHANGELOG.md`, rename "Unreleased" to the version and the date, and start a new empty "Unreleased" section.
3. Set the version in `src/neuralese/__init__.py`.
4. Open a pull request with those two changes. After it is merged, tag the merge commit `vX.Y.Z` and push the tag.
5. Create the GitHub release from the tag, with the changelog section as its notes.
6. For a MINOR release, create the `release/0.N` branch from the tag.

Packages for other channels (an installer script, PyPI, system packages) are added to this list when they exist.
