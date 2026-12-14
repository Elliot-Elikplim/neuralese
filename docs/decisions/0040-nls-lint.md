# 0040. A linter for Neuralese sources: nlsc lint

## Context

`make lint` ran ruff, which checks only Python. The Neuralese sources (the compiler, the standard library, the
runtime modules, the test runner, the examples, the site) had no checks of that kind, and the owner wants the tools
around the language to be Neuralese too, keeping ruff only for the Python that remains.

## Decision

`nlsc lint PATH...` (also `neuralese lint`, and the first step of `make lint`) checks every `.nls` file under the
paths for the parts of ruff's checks that apply to them, and for one rule of this repository. The repository's ruff
settings select pycodestyle (E, W), pyflakes (F), isort, bugbear and pyupgrade, and leave out the line length (E501),
since the formatter wraps Python. Of those, these carry over:

| Code | Finding |
|---|---|
| W191 | a tab in the indentation |
| W291 | whitespace at the end of a line |
| W292 | no line break at the end of the file |
| W391 | blank lines at the end of the file |
| F401 | an import that nothing in the file uses (a name, or `<module.Component />` in markup) |
| F811 | the same name imported twice |
| NL01 | an em dash, which the repository writes nowhere |

The codes are ruff's where the finding is the same, so they read the same in both. Long lines are not checked, as in
the Python: about 650 lines of today's sources are longer than 120 characters, most of them generated text or tables
that read better whole, and there is no formatter for Neuralese yet to wrap the rest. Bugbear, isort and pyupgrade
have no counterpart in this language yet. A line opts out of a check with `# lint: ok CODE` at its end.

Findings print as `path:line:col: CODE message`; the exit code is 0 with none, 1 with any and 2 for a path that cannot
be read. `make lint` builds `build/nlsc` first if it is out of date.

## Consequences

- The first run found four unused imports in the compiler (`compiler/cgen.nls`, `compiler/fuse.nls`,
  `compiler/nlzi.nls`), now removed; every `.nls` file in the repository passes.
- `tests/cases/selfhost/lint.nlt` covers each finding, the opt-out and the exit codes.
- `.nlt` case files are not checked: their programs are data for the tests, and some are wrong on purpose.
- Unused local variables (pyflakes' F841) need the type checker's scopes and are left for a later pass in the
  checker itself.
