# 0005. Packages: a manifest, minimal version selection and a lock file

Date: 2026-12-13. Status: accepted.

## Context

Programs can import modules next to them and from `std`, and nothing else. To share code between projects, a project
needs to name the packages it uses, get them, check that what it got is what it asked for, and get the same files on
every machine. The `neuralese` command is the only tool a user has installed, so this belongs in it.

## Decision

### The manifest: `neuralese.toml`

A project is a folder with a `neuralese.toml` at its root:

```toml
[package]
name = "webshop"
version = "0.3.1"
neuralese = "0.1"                 # the oldest compiler version the package works with

[dependencies]
jsonx = { git = "https://github.com/someone/jsonx", version = "1.2" }
geometry = { path = "../geometry" }
```

- A package name is lowercase letters, digits and `_`, starts with a letter, and is not `std`.
- Versions are semantic versions, `MAJOR.MINOR.PATCH`. A requirement `"1.2"` means 1.2.0 or later with the same
  major version (a caret requirement, as in Cargo); `"=1.2.3"` pins one version. For 0.x versions the minor
  number plays the major's role, so `"0.4"` accepts 0.4.x only.
- A `git` dependency is an https URL. Its versions are the repository's tags named `vMAJOR.MINOR.PATCH`. `rev`
  pins a commit instead of a version.
- A `path` dependency is a folder with its own `neuralese.toml`, used as it is on disk, for working on two packages
  at once. A package with path dependencies cannot be published.
- `[dev-dependencies]` are used only by `neuralese test`.

The file is a small subset of TOML (tables, strings, integers, booleans, inline tables and arrays of strings), read
by the compiler's own parser so the compiler keeps supporting Python 3.10, which has no `tomllib`.

### Imports

A package's modules live in its `src/` folder. `import jsonx` loads `src/jsonx.nls` of the `jsonx` package, and
`import jsonx.parse` loads `src/parse.nls`. A module of the project itself comes first, then a dependency, then
`std`; a project module with the same name as a dependency is an error at the import, so a name never silently
changes meaning. A package can import only its own dependencies, not its dependents' or its siblings'.

### Resolution: minimal version selection

Each package's requirements are minimums within a major version. The resolver picks, for every package, the highest
of the minimum versions that anything in the graph asks for, the approach Go modules use. It needs no search and no
backtracking, its answer depends only on the requirements written down (a new release upstream never changes a
build until someone raises a requirement), and the result is the same on every machine even without a lock file.
Two requirements on different major versions of one package are an error naming both requirers; a later version may
allow both, under different names, if real programs need it.

### The lock file: `neuralese.lock`

`neuralese fetch` writes, for every package in the graph, its name, version, source, the exact git commit, and a
SHA-256 hash over the package's files (paths and contents, sorted). The lock is committed. Every build checks the
packages on disk against these hashes; `--locked` (meant for CI) fails if the lock would change instead of updating
it.

### Where packages are kept

Fetched packages are stored read-only under `~/.cache/neuralese/packages/NAME/VERSION-HASH/`, shared by all
projects, and never changed once written. `neuralese vendor` copies the locked packages into `vendor/` for builds
with no network.

### Commands

| Command | What it does |
|---|---|
| `neuralese new NAME` | a project folder with a manifest, `src/main.nls` and `.gitignore` |
| `neuralese add NAME --git URL [--version V]` / `--path DIR` | add a dependency, fetch it, update the lock |
| `neuralese remove NAME` | remove a dependency and update the lock |
| `neuralese fetch [--locked]` | resolve, download what is missing, verify hashes, write the lock |
| `neuralese build` / `run` / `test` / `check` | with no file, use the project's `src/main.nls` and its packages |
| `neuralese tree` | the resolved dependency graph |
| `neuralese vendor` | copy the locked packages into `vendor/` |

### Safety

Fetching runs no code from a package: there are no build scripts. C code a package needs is listed in its
manifest (`c-sources = ["src/fast.c"]`) and compiled by the same C compiler with the same flags as the program, so
what runs is visible in the package's files. Only https git URLs are accepted. A hash mismatch stops the build and
names the package.

### Stages

1. Manifest, path and git dependencies, minimal version selection, lock file with hashes, the package cache,
   imports from packages, and the commands above.
2. A package index: a git repository listing each published package's versions, sources and hashes, so a
   dependency can be written as `jsonx = "1.2"`; `neuralese publish` opens a change against it.
3. Signed releases, a mirror for the index, and `neuralese audit` against a list of known-bad versions.

## Options considered

- A SAT-style resolver (Cargo, pip, PubGrub): picks the newest versions that fit, but its results change when
  packages are released upstream, and failures are hard to explain. Minimal version selection gives the same
  answer every time with a short explanation of why.
- A central registry from the start: needs hosting, accounts and moderation before there are packages to host. Git
  sources work now, and the index in stage 2 keeps git as the storage.
- Build scripts run at fetch time: flexible, and the main way packages have attacked machines in other ecosystems.
  Declared C sources cover the need without running package code during a fetch.
- JSON for the manifest: no new parser, but no comments and noisier to edit by hand.

## Consequences

Programs that use packages need git installed for git dependencies. Packages cannot yet be named by version alone
until the index exists. The compiler gains a TOML-subset reader, a resolver and a fetcher, all in `src/neuralese/pkg/`,
apart from the compiler proper.
