#!/bin/sh
# Builds the Neuralese compiler, nlsc, from compiler/*.nls with nothing but a C compiler (decision 0034).
#
#   bootstrap/build.sh OUT
#
# bootstrap/nlsc.c is nlsc as C, made by nlsc itself from an earlier compiler/*.nls. Built without optimisation,
# it turns today's compiler/*.nls into C (stage 1). When that C is the seed itself, the seed is current and the C
# is final; otherwise stage 1 is built and turns compiler/*.nls into C again (stage 2), so the compiler that comes
# out was compiled by today's code generator. The final C is built with -O2 into OUT.
#
# Where things are: NEURALESE_SELFHOST_SRC (default compiler/), NEURALESE_STD (lib/std), NEURALESE_RUNTIME
# (src/neuralese/runtime) and CC (cc). BOOTSTRAP_KEEP=FILE also writes the final C to FILE.
set -eu

if [ $# -ne 1 ]; then
    echo "usage: bootstrap/build.sh OUT" >&2
    exit 2
fi
out=$1
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")
src=${NEURALESE_SELFHOST_SRC:-$root/compiler}
NEURALESE_STD=${NEURALESE_STD:-$root/lib/std}
NEURALESE_RUNTIME=${NEURALESE_RUNTIME:-$root/src/neuralese/runtime}
NEURALESE_PACKAGES=
export NEURALESE_STD NEURALESE_RUNTIME NEURALESE_PACKAGES
cc=${CC:-cc}

# Scratch files go in a new folder of their own, removed at the end.
tmp=$(mktemp -d "${TMPDIR:-/tmp}/nlsc-bootstrap.XXXXXX")
trap 'rm -rf "$tmp"' EXIT INT TERM

# stage EXE C: EXE compiles compiler/main.nls into the file C, stopping with nlsc's message when the sources do not
# compile.
stage() {
    "$1" c "$src/main.nls" "$src/main.nls" > "$2"
    if head -c 6 "$2" | grep -q '^error'; then
        echo "bootstrap: the compiler's sources do not compile:" >&2
        cat "$2" >&2
        exit 1
    fi
}

$cc -O0 -std=c11 -w -pthread "$here/nlsc.c" -o "$tmp/seed" -lm
stage "$tmp/seed" "$tmp/stage1.c"
final="$tmp/stage1.c"
if ! cmp -s "$tmp/stage1.c" "$here/nlsc.c"; then
    $cc -O0 -std=c11 -w -pthread "$tmp/stage1.c" -o "$tmp/stage1" -lm
    stage "$tmp/stage1" "$tmp/stage2.c"
    final="$tmp/stage2.c"
fi
$cc -O2 -std=c11 -w -pthread "$final" -o "$tmp/nlsc" -lm
if [ -n "${BOOTSTRAP_KEEP:-}" ]; then cp "$final" "$BOOTSTRAP_KEEP"; fi
cp "$tmp/nlsc" "$out.tmp.$$"
mv -f "$out.tmp.$$" "$out"
