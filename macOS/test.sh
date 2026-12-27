#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if [ "$#" -ne 0 ]; then
    echo "Usage: sh macOS/test.sh" >&2
    exit 2
fi
mkdir -p dist
stage=$(mktemp -d dist/ramo-tests.XXXXXX)
trap 'rm -rf "$stage"' EXIT
xcrun swiftc -parse-as-library -swift-version 5 -target "$(uname -m)-apple-macosx14.0" \
    -warnings-as-errors macOS/Sources/AgentBridge.swift macOS/Sources/MacSafety.swift \
    macOS/Sources/DiscoveryModel.swift macOS/Sources/NearbyView.swift macOS/Sources/ClusterDashboard.swift \
    macOS/Sources/LocalModel.swift macOS/Sources/Sessions.swift \
    macOS/Tests/ModelTests.swift macOS/Tests/DashboardTests.swift -o "$stage/test"
# Only this temporary sibling can be launched by the bridge test.
cp "$stage/test" "$stage/ramo-agent"
"$stage/test"
