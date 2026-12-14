# Projects and packages

A project is a folder with a `neuralese.toml` file. Its code lives in `src/`, the program starts at `src/main.nls`,
and its tests are the programs in `tests/`. A package is a project other projects import from. The design and the
reasons behind it are in [decision 0005](../decisions/0005-package-manager.md).

```
neuralese new orders        # orders/neuralese.toml, orders/src/main.nls, orders/tests/
cd orders
neuralese run               # builds and runs src/main.nls with the project's packages
```

## The manifest

```toml
[package]
name = "orders"             # lowercase letters, digits and _, starting with a letter
version = "0.1.0"
c-sources = ["c/crc.c"]     # optional: C files compiled into every program that uses this package

[dependencies]
jsonx = { git = "https://github.com/someone/jsonx", version = "1.2" }
tables = { git = "https://github.com/someone/tables", rev = "4f2a9c1" }
util = { path = "../util" }

[dev-dependencies]          # only for neuralese test and programs in tests/
check = { path = "../check" }
```

A git dependency names an https URL and either a `version` or a `rev` (a commit hash). Versions are the
repository's tags written `vMAJOR.MINOR.PATCH`.

| Requirement | Accepts |
|---|---|
| `"1.2"` or `"1.2.0"` | 1.2.0 or later with major version 1 |
| `"0.4.1"` | 0.4.1 or later in 0.4 (for 0.x the minor version is the compatible line) |
| `"=1.2.3"` | 1.2.3 only |

A `path` dependency is a package folder on the same machine, relative to the manifest. Only the project and its path
dependencies may use paths; a package fetched from git cannot.

## Imports

A dependency's modules are in its `src/` folder. `import jsonx` loads `src/jsonx.nls` of the `jsonx` package and
`import jsonx.parse` loads its `src/parse.nls`. Inside a package, `import parse` finds `src/parse.nls` of the same
package. `pub` works across packages as it does across modules.

A package can import its own dependencies and nothing else. A module in the project with the same name as a
dependency, or as any package in the build, is an error at the import, so a name never changes meaning when a
package is added.

## Which versions are used

For each requirement, the lowest tagged version that meets it; then, for each package, the highest of those. A new
release upstream never changes a build until someone raises a requirement. A requirement on two major versions of
one package, or one package name from two different URLs, is an error that names who required what.

A path dependency of the project replaces that package everywhere in the build, which is how to try a local change
to a package another package uses.

## The lock file

`neuralese.lock` records, for each package, its version, source, commit and a SHA-256 hash over its files. Commit
it. When the manifests have not changed since the lock was written, builds use the lock as it is and need no network.
Every build checks the hash of each fetched package, and a tag that has moved since the lock was written is
refused.

Fetched packages are kept read-only in `~/.cache/neuralese/packages/` (or `$NEURALESE_HOME/packages/`) and shared
between projects. No package code runs during a fetch: there are no build scripts, and `c-sources` are compiled only
when a program is built.

## Commands

Run these inside a project (any folder below the manifest).

| Command | What it does |
|---|---|
| `neuralese new NAME` | a project folder with a manifest, `src/main.nls`, `tests/` and `.gitignore` |
| `neuralese add NAME --git URL [--version V \| --rev C] [--dev]` | add a git dependency (with no `--version`, the newest tag), fetch it, update the lock |
| `neuralese add NAME --path DIR [--dev]` | add a path dependency |
| `neuralese remove NAME` | remove a dependency and update the lock |
| `neuralese fetch [--locked]` | resolve, download what is missing, check hashes, write the lock |
| `neuralese tree` | the resolved dependency graph |
| `neuralese vendor` | copy the locked git packages into `vendor/`, which builds then use with no cache or network |
| `neuralese test [--locked]` | build and run every `tests/*.nls` with the dev dependencies; a test passes when it exits with 0 |
| `neuralese check \| build \| run \| c` | with no file, the project's `src/main.nls`; `build` writes an executable named after the project |

`--locked` fails instead of changing the lock, for CI. `add` and `remove` put the manifest back as it was if the
fetch fails. A program given by file inside a project (`neuralese run src/tool.nls`) also uses the project's
packages; programs in `tests/` also get the dev dependencies.

## Not yet

A package index, so a dependency can be written `jsonx = "1.2"`, and `neuralese publish`; then signed releases and
`neuralese audit`. Until the index exists, a dependency given as a bare version string is an error that shows the
git form to use.
