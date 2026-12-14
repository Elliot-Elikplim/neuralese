#!/bin/sh
# Puts the compiler's JavaScript version into the npm package (decision 0045):
#
#   npm/neuralese/build.sh NLSC
#
# NLSC is a compiler already built (make npm passes build/nlsc). It writes
#   npm/neuralese/lib/nlsc.js     the compiler, compiled by NLSC for Node.js (nlsc node compiler/main.nls)
#   npm/neuralese/lib/std         the standard library (lib/std)
#   npm/neuralese/lib/runtime     the runtime headers and JavaScript (src/neuralese/runtime)
# and checks that the JavaScript compiler compiles itself to the same file. bin/neuralese.js runs it where there is
# no native download (Windows, macOS) and for the web commands.
set -eu

if [ $# -ne 1 ]; then
    echo "usage: npm/neuralese/build.sh NLSC" >&2
    exit 2
fi
nlsc=$1
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
lib=$here/lib
node=${NEURALESE_NODE:-node}

rm -rf "$lib"
mkdir -p "$lib/std" "$lib/runtime"
cp -R "$root/lib/std/." "$lib/std/"
cp -R "$root/src/neuralese/runtime/." "$lib/runtime/"
rm -rf "$lib/runtime/nls" "$lib/runtime/__pycache__"

export NEURALESE_STD="$lib/std" NEURALESE_RUNTIME="$lib/runtime" NEURALESE_PACKAGES=
"$nlsc" node "$root/compiler/main.nls" "$root/compiler/main.nls" > "$lib/nlsc.js.new"
if ! head -c 16 "$lib/nlsc.js.new" | grep -q '^"use strict"'; then
    echo "npm: the compiler does not compile to JavaScript:" >&2
    head -c 2000 "$lib/nlsc.js.new" >&2
    exit 1
fi
mv -f "$lib/nlsc.js.new" "$lib/nlsc.js"

# The JavaScript compiler gives itself back unchanged.
"$node" --stack-size=4000 "$lib/nlsc.js" node "$root/compiler/main.nls" "$root/compiler/main.nls" > "$lib/self.js"
if ! cmp -s "$lib/self.js" "$lib/nlsc.js"; then
    echo "npm: the JavaScript compiler does not compile itself to the same file" >&2
    exit 1
fi
rm -f "$lib/self.js"
echo "npm/neuralese/lib: nlsc.js ($(wc -c < "$lib/nlsc.js") bytes), std and runtime"
