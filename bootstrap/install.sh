#!/bin/sh
# Installs Neuralese without Python or pip (decision 0038):
#
#   bootstrap/install.sh PREFIX NLSC
#
# NLSC is a compiler already built (make install passes build/nlsc). The installation is
#   PREFIX/bin/neuralese          the command (bin/neuralese)
#   PREFIX/lib/neuralese/nlsc     the compiler
#   PREFIX/lib/neuralese/std      the standard library (lib/std)
#   PREFIX/lib/neuralese/runtime  the runtime headers and JavaScript (src/neuralese/runtime)
#   PREFIX/lib/neuralese/version  the version it reports
# An earlier installation in the same place is updated: the compiler and the command are replaced whole.
set -eu

if [ $# -ne 2 ]; then
    echo "usage: bootstrap/install.sh PREFIX NLSC" >&2
    exit 2
fi
prefix=$1
nlsc=$2
if [ -z "$prefix" ]; then
    echo "install: PREFIX is empty" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")
if [ ! -x "$nlsc" ]; then
    echo "install: $nlsc is not a compiler that can run (make nlsc builds one)" >&2
    exit 1
fi

home=$prefix/lib/neuralese
mkdir -p "$prefix/bin" "$home"
version=$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' "$root/src/neuralese/__init__.py")

# The standard library and the runtime are copied over what is there. A file that a newer version no longer has stays
# behind; remove PREFIX/lib/neuralese first for a clean installation.
mkdir -p "$home/std" "$home/runtime"
cp -R "$root/lib/std/." "$home/std/"
cp -R "$root/src/neuralese/runtime/." "$home/runtime/"
cp "$nlsc" "$home/nlsc.new" && chmod 755 "$home/nlsc.new" && mv -f "$home/nlsc.new" "$home/nlsc"
printf '%s\n' "${version:-unknown}" > "$home/version"
cp "$root/bin/neuralese" "$prefix/bin/neuralese.new" && chmod 755 "$prefix/bin/neuralese.new"
mv -f "$prefix/bin/neuralese.new" "$prefix/bin/neuralese"
echo "installed neuralese ${version:-unknown} in $prefix (run $prefix/bin/neuralese --help)"
