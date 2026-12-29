"""Owner-authored results for a single Desktop push. No public self-hosted runner."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

NAME = "macOS arm64 tests"


def api(repo, path, *args):
    out = subprocess.check_output(
        ["gh", "api", "--hostname", "github.com", f"repos/{repo}/{path}", *args],
        timeout=30, text=True,
    )
    return json.loads(out)


def capacity_failure(job, annotations):
    return (
        job["name"] == NAME and job["conclusion"] == "cancelled"
        and job["runner_id"] == 0 and job["steps"] == []
        and job["labels"] in (["macos-26"], ["macos-15"])
        and any(a.get("annotation_level") == "failure"
                and "not acquired by Runner of type hosted" in a.get("message", "")
                for a in annotations)
    )


def context(run_id):
    return f"ramo/mac-arm64/{int(run_id)}"


def result(statuses, owner, run_id):
    # The statuses endpoint is newest first. An older success must never win.
    for s in statuses:
        if s["context"] == context(run_id):
            if (s.get("creator") or {}).get("id") != int(owner):
                return None
            return s["state"]
    return None


def read_status(repo, sha, owner, run_id):
    return result(api(repo, f"commits/{sha}/statuses?per_page=100"), owner, run_id)


def eligible(event, ref, actor, owner):
    return event == "push" and ref == "refs/heads/main" and actor == owner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["route", "verify"])
    args = parser.parse_args()
    env = os.environ
    route = args.mode == "route"
    data = json.loads(Path(env["GITHUB_EVENT_PATH"]).read_text())
    repo = env["GITHUB_REPOSITORY"]
    owner = data["repository"]["owner"]
    allowed = (owner.get("type", "User") == "User" and owner.get("id") and eligible(
        env["GITHUB_EVENT_NAME"], env["GITHUB_REF"], env["GITHUB_ACTOR"], owner.get("login")))
    state = None
    if allowed:
        # Give a locally approved check time to observe the new push. No
        # response means normal hosted CI. Verification always fails closed.
        deadline = time.monotonic() + (25 if route else 720)
        while True:
            try:
                state = read_status(repo, env["GITHUB_SHA"], owner["id"], env["GITHUB_RUN_ID"])
            except (subprocess.SubprocessError, ValueError, KeyError):
                if not route:
                    raise
                print("Local result unavailable. Using a hosted Mac.")
                break
            if (route and state) or state in ("success", "failure", "error"):
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(5 if route else 12)
    if route:
        with open(env["GITHUB_OUTPUT"], "a") as out:
            print("local=" + ("true" if state else "false"), file=out)
    elif state != "success":
        sys.exit("No successful owner Mac check for this exact push.")
    else:
        print("Verified the owner's macOS arm64 result for this commit and Desktop run.")


if __name__ == "__main__":
    main()
