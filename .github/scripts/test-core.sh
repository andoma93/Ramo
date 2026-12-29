#!/usr/bin/env bash
# Shared by the hosted desktop matrix and a reviewed, one-commit Mac check.
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${1:-}" in
    Linux|Windows|macOS) platform=$1 ;;
    *) echo 'Expected Linux, Windows or macOS' >&2; exit 2 ;;
esac
exe=
case "$platform" in
    Windows) exe=.exe ;;
    macOS)
        [[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]]
        # CI must only create temporary, ad hoc signed helpers.
        unset RAMO_DEVELOPER_ID RAMO_TEAM_ID RAMO_NOTARY_PROFILE RAMO_SIGN_ONLY
        ;;
esac
py=${PYTHON:-python}
"$py" -c 'import sys; assert sys.version_info[:2] == (3, 13)'
rustc --version
go version
cargo test --locked --offline
cargo build --release --locked --offline --bin ramo-worker
mkdir -p dist
cp "target/release/ramo-worker$exe" dist/
"$py" -B -m unittest discover -s sdk/tests -v
"$py" -B -m unittest discover -s examples -v
export RAMO_WORKER="$PWD/dist/ramo-worker$exe"
if [[ "$platform" == Windows ]]; then
    RAMO_WORKER=$(cygpath -w "$RAMO_WORKER")
fi
(
    cd agent
    go mod download
    go mod verify
    go test -count=1 -timeout 120s ./...
    go build -trimpath -buildvcs=false -ldflags='-s -w' -o "../dist/ramo-agent$exe" .
)
if [[ "$platform" == macOS ]]; then
    for script in macOS/*.sh; do sh -n "$script"; done
    sh macOS/test.sh
    sh macOS/expert.sh dist/Ramo.app
fi
cd sdk
printf 'yes\nyes\n' | "$py" -B -m ramo --agent "../dist/ramo-agent$exe" local 1 2 3 | grep -F 'Predictions [26, 30, 15]'
"$py" -B - "../dist/ramo-agent$exe" <<'PY'
import sys
from ramo import Client
with Client(agent=sys.argv[1]) as client:
    assert client.hardware["threads"] > 0
    result = client.schedule([[1, 2, 3], [1]], [], model=True, cpu=True, goal="throughput")
    assert [job["tokens"] for job in result["jobs"]] == [[26, 30, 15], [26]]
    assert result["workers"][0]["provider"] == -1
    print("Local scheduling passed.")
PY
