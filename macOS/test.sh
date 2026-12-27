#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ "$1" != "--wifi" ]; }; then
    echo "Usage: sh macOS/test.sh [--wifi]" >&2
    exit 2
fi
mkdir -p dist
stage=$(mktemp -d dist/ramo-tests.XXXXXX)
trap 'rm -rf "$stage"' EXIT
build_test() {
    xcrun swiftc -parse-as-library -swift-version 5 -target "$(uname -m)-apple-macosx14.0" \
        -warnings-as-errors "$@" -o "$stage/test"
}
build_test macOS/Sources/Directory.swift macOS/Tests/DirectoryTests.swift
"$stage/test"
build_test macOS/Sources/LocalLink.swift macOS/Tests/LocalLinkTests.swift
"$stage/test"
if [ "$#" -eq 1 ]; then
    build_test macOS/Sources/Directory.swift macOS/Sources/LocalLink.swift \
        macOS/Sources/DiscoveryModel.swift macOS/Tests/WiFiSmoke.swift
    "$stage/test" --wifi
fi
