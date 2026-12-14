# Governance

Neuralese is an open source project with one owner, Elliot Elikplim, who started it and has the final say on every
question. Contributors shape the language through issues, pull requests and proposals. This file says who decides
what, and how.

The model is a small version of how Rust and Go run: areas with their own owners, as Rust has teams and Go has
package owners, and written proposals for large changes, as Rust has RFCs and Go has design documents. Where those
projects decide by team consensus or a review committee, Neuralese has the owner.

## Roles

**Contributor.** Anyone who opens an issue, reviews a pull request, writes a proposal or sends a change. No
permission is needed.

**Triager.** A contributor the owner has given the GitHub triage role. Triagers label and close issues, ask for
missing information and mark duplicates. They do not merge.

**Area owner.** A contributor trusted with one area of the repository (see below). An area owner reviews and approves
pull requests in that area, keeps its issues labelled and moving, and gives the first opinion on proposals that touch
it. Merges need an approval from an owner of every area the change touches.

**Owner.** Elliot Elikplim. Approves new area owners, decides on proposals, can overrule any decision and merges
anything. The owner also handles security reports and code of conduct reports.

## Areas

Each area matches an `A-` label (see [scripts/github-labels.sh](scripts/github-labels.sh)).

| Area | Label | Paths | Owners |
|---|---|---|---|
| Compiler | `A-compiler` | `compiler/`, `bootstrap/`, `src/neuralese/compiler/` | Elliot Elikplim |
| Standard library | `A-std` | `lib/std/` except the GPU modules | Elliot Elikplim |
| GPU | `A-gpu` | `lib/std/gpu.nls`, `kernels.nls`, `kplan.nls`, `nn.nls`, `dist.nls`, the GPU runtime | Elliot Elikplim |
| Runtime | `A-runtime` | `src/neuralese/runtime/` | Elliot Elikplim |
| Tools | `A-tools` | `bin/`, the package manager, `tests/runner/` (nltest), `nlsc lint` | Elliot Elikplim |
| Web | `A-web` | the web and JavaScript targets, `site/` | Elliot Elikplim |
| Documentation | `A-docs` | `docs/`, the READMEs | Elliot Elikplim |

The table is the source of truth until the repository has a `.github/CODEOWNERS` file that matches it.

## Becoming a triager or area owner

There is no application form. After a contributor has had several pull requests merged in an area and has reviewed
others' work there, an area owner or the owner may suggest them. The owner decides and adds them to the table above in
a pull request. Area owners who step back or stay inactive for six months move to an "alumni" list in this file, and
can come back by asking.

## How decisions are made

**Small changes** (bug fixes, tests, documentation, small additions inside one area) are decided in the pull request:
an area owner approves and it is merged.

**Larger changes** need a proposal first: a decision record in `docs/decisions`, discussed in a pull request. The
process, and what counts as larger, is in [docs/community/PROPOSALS.md](docs/community/PROPOSALS.md). The owner
accepts or declines each proposal.

**Disagreements** are argued in the issue or pull request, with examples and numbers where they help. When the people
involved cannot agree, the area owner decides. Anyone can ask the owner to review that decision, and the owner's answer
is final.

Decisions and their reasons are written down: in the pull request for small ones, in the decision record for larger
ones. A decision made in a chat or a call is not final until it is written in one of those places.

## Releases

How versions are numbered and when releases happen is in
[docs/community/RELEASES.md](docs/community/RELEASES.md). The owner tags releases.

## Conduct

Everyone in the project's spaces follows the [code of conduct](CODE_OF_CONDUCT.md). The owner and the area owners
enforce it.

## Changing this document

This document changes through a pull request that the owner approves.
