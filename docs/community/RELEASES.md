# Releases and versions

The first release is 0.1.0. The version is in `src/neuralese/__init__.py`, which `neuralese --version` prints. This
note says how versions are numbered and how releases are made. The owner accepted it on 2026-12-14.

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
2. In `CHANGELOG.md`, rename "Unreleased" to `[X.Y.Z] - YYYY-MM-DD` and start a new empty "Unreleased" section.
3. Set the version in `src/neuralese/__init__.py` and `npm/neuralese/package.json`.
4. Open a pull request with those two changes. After it is merged, tag the merge commit `vX.Y.Z` and push the tag:
   `git tag -s vX.Y.Z <commit> && git push origin vX.Y.Z`.
5. The tag starts `.github/workflows/release.yml`, which does the rest:
   - builds the Linux download `neuralese-X.Y.Z-linux-x86_64.tar.gz` (the compiler, standard library and runtime;
     no Python needed) on Ubuntu 22.04, checks that it runs after being moved, and writes its SHA-256;
   - builds the Python source package and wheel and checks that the wheel installs and runs;
   - creates the GitHub release with the changelog section as its notes and those files attached;
   - publishes the Python package to PyPI;
   - packs the npm package, checks that it downloads this release and runs a program, and publishes it to npm.
6. For a MINOR release, create the `release/0.N` branch from the tag.

The workflow stops before publishing anything if the tag, `__version__` and the npm package's version differ or the
changelog has no section for the version.

## Where releases go

- **GitHub releases**: the Linux download and its checksum. `scripts/install.sh` installs the latest one (or
  `NEURALESE_VERSION`) into `~/.local`, checking the checksum first.
- **PyPI**: `pip install neuralese`. `pip install "neuralese[cuda]"` adds NVIDIA's cuBLAS and NCCL packages, which the
  runtime finds and loads; kernels written in Neuralese need only the NVIDIA driver.
- **npm**: `npx neuralese` or `npm install -g neuralese` (`npm/neuralese`). The package holds only a small launcher: on
  first run it downloads the GitHub release of its own version, checks the checksum and keeps it in
  `~/.cache/neuralese`.

PyPI accepts uploads from the workflow through a trusted publisher, so no token is stored in the repository or in
GitHub. Setting it up is done once by the owner on pypi.org, under "Your projects", then "Publishing", then "Add a new
pending publisher": project `neuralese`, owner `Elliot-Elikplim`, repository `neuralese`, workflow `release.yml`,
environment `pypi`. The `pypi` environment in the repository settings limits that job to tags.

npm works the same way once the package exists: on npmjs.com, the `neuralese` package's settings, "Trusted
publishing", GitHub Actions: owner `Elliot-Elikplim`, repository `neuralese`, workflow `release.yml`, environment
`npm`. npm only offers this for a package that is already published, so the first version is published once by
hand from `npm/neuralese` with `npm publish --access public`.
