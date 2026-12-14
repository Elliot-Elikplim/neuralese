# Proposals

A proposal is how a larger change to Neuralese is agreed before it is built. It is the project's version of a Rust
RFC or a Go proposal, kept small: the written form is a decision record in [docs/decisions](../decisions/), the same
kind of file the project has used since decision 0001, and the owner makes the final call.

## When a change needs a proposal

Write a proposal for:

- a change to the language's syntax or meaning, including new keywords, new rules in the type checker and new
  warnings or errors that reject programs that compile today
- a new module in `lib/std`, or a change to an existing module's public functions that breaks programs using them
- removing or deprecating a language feature, a library function or a command
- a change to how the compiler is built or bootstrapped, its intermediate forms, or the C it generates, when other
  parts depend on it
- a new back end, target or GPU route, or a new kind of kernel plan
- a new dependency, including a library loaded at run time
- a change to the package format, the lock file or the command line that breaks existing projects or scripts
- a change to the release, stability or governance rules

No proposal is needed for bug fixes, faster code with the same behaviour, tests, documentation, error message
wording, or small additions inside one module that break nothing. If you are not sure, open an issue and ask; an area
owner will say.

## Steps

1. **Issue.** Open an issue with the "Proposal" template. Say what problem it solves, show a short example, and list
   the alternatives. It gets the `C-proposal` and `S-needs-decision` labels. Small ideas may be settled here.
2. **Triage.** An area owner or the owner answers within about two weeks with one of: go ahead and write the record,
   no proposal needed (send a pull request), or declined with the reason. Triage can also ask for a prototype first.
3. **Record.** Copy [docs/decisions/0000-template.md](../decisions/0000-template.md) to
   `docs/decisions/0000-short-name.md` and open a pull request that adds it, linked to the issue. Keep the number
   0000 until merge; the real number is picked then, as [docs/decisions/README.md](../decisions/README.md) says.
   Discussion happens in the pull request, and the record is updated as it goes.
4. **Final comment period.** When the discussion has settled, the owner posts a comment saying what they intend to
   do (accept, decline or postpone) and labels the pull request `S-fcp`. Anyone may still raise a new argument for
   seven days. A new argument that changes the picture ends the period.
5. **Decision.** After the seven days the owner decides:
   - **Accepted:** the record gets its number and `Status: Accepted`, and is merged. The issue becomes the tracking
     issue (`C-tracking-issue`) for the work.
   - **Declined:** the pull request is closed with the reason. A record worth keeping, for example one that explains
     why a common request was turned down, may be merged with `Status: Declined`.
   - **Postponed:** the pull request is closed with the `S-postponed` label and can be reopened when things change.
6. **Implementation.** Anyone may build an accepted proposal, not only its author. The code arrives in ordinary pull
   requests that refer to the record by number. If building it shows the record was wrong, update the record in the
   same pull request and say so in the description.

An accepted record is not changed later to describe a different decision. A new record replaces it, and the old one
gets `Status: Replaced by NNNN`.

## States

| State | Where it shows |
|---|---|
| Needs decision | issue labelled `C-proposal` and `S-needs-decision` |
| Draft | open pull request adding a `0000-` record |
| Final comment | pull request labelled `S-fcp` |
| Accepted | merged record with `Status: Accepted` |
| Declined | closed pull request labelled `S-declined`, or a merged record with `Status: Declined` |
| Postponed | closed pull request labelled `S-postponed` |
| Replaced | merged record with `Status: Replaced by NNNN` |

Records merged before this process started have no status line and count as accepted.

## Who decides

The owner decides every proposal. Area owners give their view first and may decline proposals in their area at the
triage step; the author can ask the owner to look again. A proposal by the owner goes through the same steps, so others
can see and comment on it.
