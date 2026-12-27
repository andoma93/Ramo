#!/bin/sh
# Fetch a pinned upstream binary distribution, including the release tools.
set -eu
cd "$(dirname "$0")/.."
version=2.11.1
digest=d1ab0b72bb04127d1bc3c530a65521a69399149c772d18937e4b5a18a73ade98
cache=dist/dependencies
archive="Sparkle-$version.tar.xz"
mkdir -p "$cache"
cd "$cache"
if [ ! -f "$archive" ]; then
    temp=$(mktemp ./sparkle-download.XXXXXX)
    trap 'rm -f "$temp"' EXIT
    curl -fsSL --proto '=https' --proto-redir '=https' --retry 2 \
        "https://github.com/sparkle-project/Sparkle/releases/download/$version/$archive" -o "$temp"
    printf '%s  %s\n' "$digest" "$temp" | shasum -a 256 -c -
    mv "$temp" "$archive"
fi
printf '%s  %s\n' "$digest" "$archive" | shasum -a 256 -c -
unpack=$(mktemp -d ./unpack.XXXXXX)
trap 'rm -rf "$unpack"' EXIT
tar -xf "$archive" -C "$unpack"
codesign --verify --deep --strict "$unpack/Sparkle.framework"
if [ -e Sparkle ]; then mv Sparkle "$unpack/previous"; fi
mv "$unpack" Sparkle
# The previous extraction is always generated from the same pinned package.
if [ -d Sparkle/previous ]; then rm -rf Sparkle/previous; fi
