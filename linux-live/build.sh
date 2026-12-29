#!/bin/sh
# Build from the official Debian Live image and a published Linux desktop.
set -eu
[ "$#" = 2 ] || { echo 'Usage: sh linux-live/build.sh INPUT_DIRECTORY OUTPUT_DIRECTORY' >&2; exit 2; }
input=$(cd "$1" && pwd -P)
mkdir -p "$2"
out=$(cd "$2" && pwd -P)
[ "$input" != "$out" ] || { echo 'Choose a separate output directory.' >&2; exit 2; }
cd "$(dirname "$0")/.."
version=$(sed -n 's/^version = "\([0-9.]*\)"/\1/p' sdk/pyproject.toml)
archive="Ramo-$version-linux-x64.tar.gz"
for item in debian-live-13.8.0-amd64-xfce.iso SHA512SUMS SHA512SUMS.sign SHA256SUMS "$archive"; do
    test -s "$input/$item" || { echo "Missing $item" >&2; exit 1; }
done
hash=$(awk -v file="$archive" '$2==file {print $1}' "$input/SHA256SUMS")
test -n "$hash" || { echo 'Missing desktop checksum.' >&2; exit 1; }
name="Ramo-$version-Debian-13.8-Xfce-amd64.iso"
test ! -e "$out/$name" && test ! -e "$out/$name.sha256" || { echo 'Choose an empty output location.' >&2; exit 1; }
docker build --tag ramo-image-builder:local linux-live
# The container needs no raw device, privileged flag, host credentials or network.
docker run --rm --network none \
    --mount "type=bind,src=$input,dst=/input,readonly" \
    --mount "type=bind,src=$out,dst=/output" \
    --mount "type=bind,src=$PWD/linux-live,dst=/recipe,readonly" \
    --mount "type=bind,src=$PWD/brand/Mark.png,dst=/mark.png,readonly" \
    --mount type=volume,dst=/work \
    -e "BUNDLE_SHA256=$hash" ramo-image-builder:local "$version"
