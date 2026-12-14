#!/bin/sh
# Installs a Neuralese release for Linux x86_64:
#
#   curl -fsSL https://raw.githubusercontent.com/Elliot-Elikplim/neuralese/main/scripts/install.sh | sh
#
# PREFIX (default ~/.local) is where it goes: PREFIX/bin/neuralese and PREFIX/lib/neuralese. NEURALESE_VERSION picks a
# version (such as 0.1.0); without it the latest release. The download is checked against its published SHA-256 before
# anything is installed. An earlier PREFIX/lib/neuralese is replaced.
set -eu

repo=Elliot-Elikplim/neuralese
prefix=${PREFIX:-$HOME/.local}

fail() {
    echo "install: $*" >&2
    exit 1
}

case "$(uname -s)-$(uname -m)" in
Linux-x86_64) ;;
*) fail "the downloads are for Linux on x86_64; here it is $(uname -s) on $(uname -m). Build from source instead: see https://github.com/$repo#getting-started" ;;
esac
command -v curl > /dev/null || fail "curl is needed"
command -v sha256sum > /dev/null || fail "sha256sum is needed"

version=${NEURALESE_VERSION:-}
if [ -z "$version" ]; then
    version=$(curl -fsSL "https://api.github.com/repos/$repo/releases/latest" |
        sed -n 's/.*"tag_name": *"v\([^"]*\)".*/\1/p' | head -n 1)
    [ -n "$version" ] || fail "could not find the latest release of $repo"
fi
case "$version" in
*[!0-9A-Za-z.+-]*) fail "NEURALESE_VERSION is $version, which is not a version" ;;
esac

name=neuralese-$version-linux-x86_64
url=https://github.com/$repo/releases/download/v$version/$name.tar.gz
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

echo "downloading Neuralese $version"
curl -fsSL "$url" -o "$tmp/$name.tar.gz" || fail "could not download $url"
curl -fsSL "$url.sha256" -o "$tmp/$name.tar.gz.sha256" || fail "could not download $url.sha256"
(cd "$tmp" && sha256sum -c --quiet "$name.tar.gz.sha256") || fail "the download does not match its checksum"
tar -xzf "$tmp/$name.tar.gz" -C "$tmp"

mkdir -p "$prefix/bin" "$prefix/lib"
rm -rf "$prefix/lib/neuralese.new"
cp -R "$tmp/$name/lib/neuralese" "$prefix/lib/neuralese.new"
rm -rf "$prefix/lib/neuralese"
mv "$prefix/lib/neuralese.new" "$prefix/lib/neuralese"
cp "$tmp/$name/bin/neuralese" "$prefix/bin/neuralese.new"
chmod 755 "$prefix/bin/neuralese.new"
mv -f "$prefix/bin/neuralese.new" "$prefix/bin/neuralese"

echo "installed Neuralese $version in $prefix"
if ! command -v cc > /dev/null && ! command -v gcc > /dev/null && ! command -v clang > /dev/null; then
    echo "Neuralese compiles through C: install a C compiler too (for example: sudo apt install gcc)"
fi
case ":$PATH:" in
*":$prefix/bin:"*) ;;
*) echo "add $prefix/bin to PATH, for example: echo 'export PATH=\"$prefix/bin:\$PATH\"' >> ~/.bashrc" ;;
esac
echo "then: neuralese --help"
