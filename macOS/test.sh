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
bin="$stage/Ramo.app/Contents/MacOS"
mkdir -p "$bin"
xcrun swiftc -parse-as-library -swift-version 5 -target "$(uname -m)-apple-macosx14.0" \
    -warnings-as-errors macOS/Sources/AgentBridge.swift macOS/Sources/MacSafety.swift \
    macOS/Sources/DiscoveryModel.swift macOS/Sources/RemoteUpdate.swift macOS/Sources/NearbyView.swift macOS/Sources/ClusterDashboard.swift \
    macOS/Sources/LocalModel.swift macOS/Sources/Sessions.swift macOS/Sources/WholeBenchmark.swift \
    macOS/Tests/ModelTests.swift macOS/Tests/LocalAutoTests.swift macOS/Tests/RemoteUpdateTests.swift macOS/Tests/DashboardTests.swift macOS/Tests/WholeBenchmarkTests.swift -o "$bin/test"
# Only this temporary sibling can be launched by the bridge test.
cp "$bin/test" "$bin/ramo-agent"
"$bin/test"
