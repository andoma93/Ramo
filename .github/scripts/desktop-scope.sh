#!/usr/bin/env bash
# Only an already tested tag or a signed feed on a tested parent can reuse CI.
set -euo pipefail

source_sha=
if [[ "$GITHUB_EVENT_NAME" == push ]]; then
    if [[ "$GITHUB_REF_TYPE" == tag ]]; then
        source_sha=$(git rev-parse HEAD)
    elif git rev-parse --verify --quiet HEAD^ >/dev/null &&
         [[ "$(git diff --name-only HEAD^ HEAD)" == updates/appcast.xml ]]; then
        python3 .github/scripts/verify-appcast.py
        source_sha=$(git rev-parse HEAD^)
    fi
fi

if [[ -n "$source_sha" ]]; then
    # An unavailable API, an in-progress run or a failed test requires a build.
    api="repos/$GITHUB_REPOSITORY/actions"
    query="event=push&head_sha=$source_sha&status=success&per_page=1"
    if run=$(gh api "$api/workflows/desktop.yml/runs?$query" --jq '.workflow_runs[0].id // empty') &&
       [[ "$run" =~ ^[0-9]+$ ]] &&
       gh api "$api/runs/$run/jobs" | jq -e '
         [.jobs[] | select(.conclusion == "success") | .name] as $passed |
         ["Linux x64 tests and desktop", "Windows x64 tests and desktop", "macOS arm64 tests"]
         - $passed == []' >/dev/null; then
        echo "All three desktop jobs passed for $source_sha in run $run."
        echo "build=false" >> "$GITHUB_OUTPUT"
        exit 0
    fi
fi
echo "build=true" >> "$GITHUB_OUTPUT"
