#!/usr/bin/env bash
# Decide whether this event needs a fresh desktop build. Uncertain inputs build.
set -euo pipefail

decision() {
    printf 'build=%s\nreason=%s\n' "$1" "$2" >> "$GITHUB_OUTPUT"
    echo "Desktop build=$1 ($2)"
    exit 0
}

docs_only() {
    local path
    [[ -n "$1" ]] || return 1
    while IFS= read -r path; do
        case "$path" in
            *.md|examples/results/*.csv|brand/DeepSeek.svg|brand/Cluster-*.png|brand/Nearby-*.png|brand/Trusted.png) ;;
            *) return 1 ;;
        esac
    done <<< "$1"
}

head=$(git rev-parse --verify HEAD)
case "$GITHUB_EVENT_NAME:$GITHUB_REF_TYPE" in
    push:tag) source_sha=$head ;;
    push:branch|pull_request:branch)
        # Compare the entire push or the synthetic PR merge against its base.
        # A first push, force push without the old commit or shallow checkout
        # can lack the base. Never approximate such a diff with the last commit.
        base=$(jq -r 'if .pull_request then .pull_request.base.sha else .before end // empty' "$GITHUB_EVENT_PATH")
        [[ "$base" =~ ^[0-9a-f]{40}$ ]] && git cat-file -e "$base^{commit}" 2>/dev/null ||
            decision true unknown-base
        changes=$(git diff --no-renames --name-only "$base" "$head" --)
        if docs_only "$changes"; then
            decision false documentation
        fi
        if [[ "$changes" == updates/appcast.xml ]]; then
            python3 .github/scripts/verify-appcast.py
            [[ "$GITHUB_EVENT_NAME" == push && "$(git rev-parse HEAD^)" == "$base" ]] ||
                decision true full-check
            source_sha=$base
        else
            decision true full-check
        fi
        ;;
    *) decision true full-check ;;
esac

# A tag or signed feed can arrive just before the source jobs finish. Only
# consider the latest default-branch push of this exact source, never a tag
# run, a pull request or an older passing run superseded by a failure.
branch=$(jq -r '.repository.default_branch // empty' "$GITHUB_EVENT_PATH")
[[ -n "$branch" ]] || decision true unknown-branch
api="repos/$GITHUB_REPOSITORY/actions"
query="event=push&head_sha=$source_sha&per_page=100"
for ((attempt=0; ; attempt++)); do
    candidate=$(gh api "$api/workflows/desktop.yml/runs?$query" |
        jq -er --arg sha "$source_sha" --arg branch "$branch" --arg repo "$GITHUB_REPOSITORY" '
            [.workflow_runs[] | select(.event == "push" and .head_sha == $sha and
                .head_branch == $branch and .head_repository.full_name == $repo)] |
            max_by(.run_number) | select(.id != null) |
            [.id, .status, (.conclusion // "pending")] | @tsv') ||
        decision true no-source-run
    read -r run status conclusion <<< "$candidate"
    [[ "$run" =~ ^[0-9]+$ ]] || decision true no-source-run
    if [[ "$status" == completed ]]; then
        [[ "$conclusion" == success ]] || decision true source-not-green
        break
    fi
    ((attempt < 14)) || decision true source-pending
    echo "Waiting for source run $run to finish."
    sleep 15
done

# Re-running only failed jobs can leave earlier successes out of the default
# jobs response. For each job name take its most recent attempt.
gh api --paginate "$api/runs/$run/jobs?filter=all&per_page=100" |
    jq -se '
        [.[] | .jobs[]] | group_by(.name) |
        map(max_by([.run_attempt, .id]) | select(.conclusion == "success") | .name) |
        (index("Linux x64 tests and desktop") != null) and
        (index("Windows x64 tests and desktop") != null) and
        (index("macOS arm64 tests") != null or index("macOS arm64 tests (local)") != null)' >/dev/null ||
    decision true missing-tests

# A previously successful run without its release archives cannot be reused.
gh api --paginate "$api/runs/$run/artifacts?per_page=100" |
    jq -se --arg sha "$source_sha" --argjson run "$run" '
        [.[] | .artifacts[] | select(.expired == false and .size_in_bytes > 0 and
            .workflow_run.id == $run and .workflow_run.head_sha == $sha) | .name] |
        (index("Ramo-linux-x64.tar.gz") != null) and (index("Ramo-windows-x64.zip") != null)' >/dev/null ||
    decision true missing-archives

echo "All three desktop jobs passed for $source_sha in run $run. Both release archives are available."
echo "reused_run_id=$run" >> "$GITHUB_OUTPUT"
decision false tested-source
