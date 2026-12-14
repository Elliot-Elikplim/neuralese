#!/bin/sh
# The issue and pull request labels for Neuralese, modelled on rust-lang/rust's prefixes (A- area, C- kind, I- issue
# detail, S- status, P- priority, E- experience, O- platform) and Go's NeedsInfo style status labels.
#
#   scripts/github-labels.sh [REPO]           print the gh commands, change nothing
#   scripts/github-labels.sh --apply [REPO]   run them (needs gh, signed in with write access to REPO)
#
# REPO defaults to Elliot-Elikplim/neuralese. Labels that exist are updated in place (gh label create --force).
# GitHub's default labels "bug" and "enhancement" are renamed to C-bug and C-feature so issues keep them. No label is
# deleted. Only the owner runs this, once the label set is approved.
set -eu

apply=0
if [ "${1:-}" = "--apply" ]; then
    apply=1
    shift
fi
repo=${1:-Elliot-Elikplim/neuralese}

run() {
    if [ "$apply" = 1 ]; then
        "$@"
    else
        printf '%s' "$1"
        shift
        for a in "$@"; do printf " '%s'" "$a"; done
        printf '\n'
    fi
}

label() { # name colour description
    run gh label create "$1" --repo "$repo" --color "$2" --description "$3" --force
}

rename() { # old new: only when old exists and new does not
    if [ "$apply" = 1 ]; then
        names=$(gh label list --repo "$repo" --limit 500 --json name --jq '.[].name')
        if printf '%s\n' "$names" | grep -qx "$1" && ! printf '%s\n' "$names" | grep -qx "$2"; then
            gh label edit "$1" --repo "$repo" --name "$2"
        fi
    else
        echo "# if '$1' exists and '$2' does not:"
        run gh label edit "$1" --repo "$repo" --name "$2"
    fi
}

rename bug C-bug
rename enhancement C-feature

# Areas: which part of the repository. Owners per area are in GOVERNANCE.md.
label A-compiler 1d76db "The compiler: compiler/, bootstrap/, src/neuralese/compiler"
label A-std 1d76db "The standard library in lib/std"
label A-gpu 1d76db "GPU modules, kernels, kernel plans and collectives"
label A-runtime 1d76db "The C runtime in src/neuralese/runtime"
label A-tools 1d76db "The neuralese command, packages, nltest and nlsc lint"
label A-web 1d76db "The web and JavaScript targets and the site"
label A-docs 1d76db "Documentation"
label A-ci 1d76db "CI workflows and the build"

# Kinds: what sort of issue or change.
label C-bug d73a4a "Something does not work as documented"
label C-feature a2eeef "A request for something new"
label C-proposal 5319e7 "A change that needs a decision record (docs/community/PROPOSALS.md)"
label C-tracking-issue 5319e7 "Tracks the work for an accepted proposal"
label C-cleanup c5def5 "Refactoring, removing dead code, tidying"
label C-performance c5def5 "Correct but too slow or too large"

# Issue details, for bugs that need attention first.
label I-crash b60205 "The compiler crashes or the C compiler rejects generated code"
label I-wrong-code b60205 "A program compiles but does the wrong thing"
label I-unsound b60205 "Memory errors, sanitizer reports or other unsoundness"
label I-regression b60205 "Worked in an earlier version or commit"

# Status: what the issue or pull request is waiting for.
label S-needs-triage ededed "Not looked at yet"
label S-needs-info ededed "Waiting for the reporter to answer a question"
label S-needs-repro ededed "Needs a program that shows the problem"
label S-needs-decision ededed "Waiting for an area owner or the owner to decide"
label S-blocked ededed "Waiting on another issue or change"
label S-waiting-on-review ededed "Pull request ready for review"
label S-waiting-on-author ededed "Pull request waiting for changes from its author"
label S-fcp fbca04 "Proposal in its final comment period"
label S-accepted 0e8a16 "Proposal accepted"
label S-declined ededed "Proposal or request declined"
label S-postponed ededed "Proposal postponed"

# Priority, set at triage.
label P-high e99695 "Fix before the next release"
label P-medium f9d0c4 "Fix when someone can"
label P-low fef2c0 "Nice to have"

# Experience: help for new contributors.
label "good first issue" 7057ff "Small, well described and a good start"
label "help wanted" 008672 "The maintainers would welcome a pull request"
label E-easy c2e0c6 "Little context needed"
label E-medium c2e0c6 "Needs some knowledge of the area"
label E-hard c2e0c6 "Needs deep knowledge of the area"
label E-mentor c2e0c6 "Someone has offered to guide whoever takes it"

# Platforms.
label O-linux bfdadc "Only on Linux"
label O-macos bfdadc "Only on macOS"
label O-windows bfdadc "Only on Windows or WSL"
label O-cuda bfdadc "Only with an NVIDIA GPU, CUDA or its libraries"
