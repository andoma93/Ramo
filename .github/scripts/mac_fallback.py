"""One reviewed commit per invocation. Never accept jobs or source code from the network."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mac_status import NAME, api, capacity_failure, context, read_status


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args], text=True).strip()


def approved(sha):
    if not re.fullmatch("[0-9a-f]{40}", sha) or git("rev-parse", "refs/heads/main") != sha:
        raise SystemExit("Pass the full, locally reviewed main commit ID.")
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("Requires an Apple silicon Mac.")
    url = git("remote", "get-url", "--push", "origin")
    match = re.fullmatch(r"(?:https://github\.com/|git@github\.com:)([\w-]+/[\w.-]+?)(?:\.git)?", url)
    if not match:
        raise SystemExit("Expected a GitHub origin.")
    repo = match[1]
    user = json.loads(subprocess.check_output(["gh", "api", "--hostname", "github.com", "user"], timeout=30))
    if repo.split("/")[0] != user["login"]:
        raise SystemExit("Use the repository owner's GitHub CLI account.")
    return repo, user


def run_matches(run, repo, owner, sha):
    return (run["event"] == "push" and run["head_branch"] == "main" and run["head_sha"] == sha
            and (run.get("head_repository") or {}).get("full_name") == repo
            and (run.get("actor") or {}).get("id") == owner
            and run["path"] == ".github/workflows/desktop.yml")


def age(stamp):
    return (datetime.now(timezone.utc) - datetime.fromisoformat(stamp.replace("Z", "+00:00"))).total_seconds()


def unavailable(repo, job):
    return job["conclusion"] == "cancelled" and capacity_failure(
        job, api(repo, f"check-runs/{job['id']}/annotations"))


def recent_outage(repo, owner, runs, sha):
    # Re-check GitHub after one hour. Ignore docs and local-only checks.
    for run in runs:
        if run["head_sha"] == sha or run["status"] != "completed":
            continue
        if age(run["updated_at"]) > 3600:
            continue
        if not run_matches(run, repo, owner, run["head_sha"]):
            continue
        jobs = api(repo, f"actions/runs/{run['id']}/jobs")["jobs"]
        mac = next((j for j in jobs if j["name"] == NAME), None)
        if mac:
            return unavailable(repo, mac)
    return False


def watch(repo, sha, owner):
    endpoint = "actions/workflows/desktop.yml/runs?event=push&branch=main&per_page=10"
    runs = api(repo, endpoint)["workflow_runs"]
    outage = recent_outage(repo, owner, runs, sha)
    print("Approved", sha, "Prior hosted capacity failure:", outage, flush=True)
    for _ in range(90):
        run = next((r for r in runs if run_matches(r, repo, owner, sha)), None)
        if run:
            break
        time.sleep(4)
        runs = api(repo, endpoint)["workflow_runs"]
    else:
        raise SystemExit("Approval expired before a matching push.")
    rid = run["id"]
    if age(run["created_at"]) > 3600 or api(repo, "commits/main")["sha"] != sha:
        raise SystemExit("The approved push is stale.")
    if read_status(repo, sha, owner, rid):
        raise SystemExit("An owner result already exists for this run.")
    for _ in range(75):
        jobs = api(repo, f"actions/runs/{rid}/jobs")["jobs"]
        mac = next((j for j in jobs if j["name"] == NAME), None)
        if mac:
            if mac["runner_id"] or mac["steps"]:
                print("GitHub acquired a Mac. No local work.")
                return None
            if mac["status"] == "completed":
                return rid if unavailable(repo, mac) else None
            if mac["status"] == "queued" and age(mac["created_at"]) >= 180:
                return rid
        elif run["status"] == "completed":
            return None
        elif outage and any(s["name"] == "Check for an approved Mac fallback" and
                            s["status"] == "in_progress" for j in jobs for s in j["steps"]):
            return rid
        time.sleep(2 if outage and not mac else 15)
        run = api(repo, f"actions/runs/{rid}")
    raise SystemExit("No hosted capacity decision before approval expired.")


def test(sha):
    # This is trusted source, not a sandbox. Only export the approved Git tree.
    with tempfile.TemporaryDirectory(prefix="ramo-mac-") as directory:
        root = Path(directory)
        tar = root / "tree.tar"
        subprocess.run(["git", "--no-replace-objects", "archive", "--format=tar",
                        f"--output={tar}", sha], check=True)
        source = root / "source"
        source.mkdir()
        subprocess.run(["/usr/bin/tar", "-xf", tar, "-C", source], check=True)
        keep = ("PATH", "TMPDIR", "RUSTUP_HOME", "CARGO_HOME", "GOPATH", "GOCACHE")
        env = {k: os.environ[k] for k in keep if k in os.environ}
        home = root / "home"
        home.mkdir()
        env.update(HOME=str(home), RUSTUP_TOOLCHAIN="stable", GOTOOLCHAIN="local",
                   PYTHON="python3.13", LC_ALL="en_US.UTF-8")
        with subprocess.Popen(["/bin/bash", ".github/scripts/test-core.sh", "macOS"],
                              cwd=source, stdin=subprocess.DEVNULL, env=env, start_new_session=True) as proc:
            try:
                return proc.wait(timeout=600) == 0
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                raise


def post(repo, sha, rid, state):
    message = {"pending": "Running", "success": "Passed", "failure": "Failed"}[state]
    api(repo, f"statuses/{sha}", "-f", f"state={state}", "-f", f"context={context(rid)}",
        "-f", f"description={message} the reviewed macOS arm64 suite on a local Mac",
        "-f", f"target_url=https://github.com/{repo}/actions/runs/{rid}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approve", metavar="FULL_COMMIT", required=True)
    parser.add_argument("--background", action="store_true")
    args = parser.parse_args()
    sha = args.approve
    repo, user = approved(sha)
    os.umask(0o077)
    logs = Path.home() / "Library" / "Logs" / "Ramo-CI"
    logs.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.background:
        log = logs / f"{sha}.log"
        with log.open("a") as out:
            subprocess.Popen([sys.executable, "-IBu", str(Path(__file__).resolve()), "--approve", sha],
                             start_new_session=True, stdin=subprocess.DEVNULL, stdout=out,
                             stderr=subprocess.STDOUT)
        print(f"Watching this commit only. Local log: {log}")
        return
    with (logs / f"{sha}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rid = watch(repo, sha, user["id"])
        if rid is None:
            return
        if git("rev-parse", "refs/heads/main") != sha or api(repo, "commits/main")["sha"] != sha:
            raise SystemExit("Main moved before testing.")
        post(repo, sha, rid, "pending")
        ok = False
        try:
            ok = test(sha)
        finally:
            post(repo, sha, rid, "success" if ok else "failure")
        if not ok:
            raise SystemExit("Mac tests failed. Inspect the local log.")
        print("Mac tests passed for", sha, "Desktop run", rid)


if __name__ == "__main__":
    main()
