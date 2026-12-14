# Decisions

Each file here records one decision: its context, what was decided and what follows from it. A file is named
`NNNN-short-name.md` and starts with `# NNNN. Title`. Code, tests and other documents refer to a decision by its number
(`decision 0026`) or its path.

A new record starts from [0000-template.md](0000-template.md). Records that change the language, the standard
library or the project's rules are proposals and go through the steps in
[docs/community/PROPOSALS.md](../community/PROPOSALS.md); their `Status:` line says where they are.

## Numbering

Several people and agents write decisions at once, so a number picked when the work starts is often taken by the
time it lands. Take the next free number only at merge time, right after merging main into your branch: look at
the highest number in `docs/decisions` on main, use the next one, and rename the file and every reference to it in
the same push.

Two pairs from before this rule still share a number and keep it, as much refers to them: 0008 (`0008-tensors.md`
and `0008-derive.md`) and 0014 (`0014-kernel-features.md` and `0014-kernel-gradients.md`). Refer to those four by
their paths. The other duplicates were renumbered by merge order on Dec 14: the kernel narrow types to 0035, the
kernel plan speedups to 0036 and the PostgreSQL client to 0037.
