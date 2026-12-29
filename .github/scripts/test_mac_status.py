"""Offline Mac routing, approval and retry checks. No external API or build calls."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import mac_fallback as local
import mac_status as status


OWNER = 17
REPO = "example/project"
SHA = "a" * 40
RID = 71
RUN = dict(id=RID, event="push", head_branch="main", head_sha=SHA, head_repository={"full_name": REPO},
           actor={"id": OWNER}, path=".github/workflows/desktop.yml", status="in_progress", created_at="new")
MAC = dict(name=status.NAME, status="completed", conclusion="cancelled", id=55, runner_id=0,
           steps=[], labels=["macos-26"], created_at="queued")
OUTAGE = dict(annotation_level="failure",
              message="The job was not acquired by Runner of type hosted even after multiple attempts")
PASS = dict(creator={"id": OWNER}, context=status.context(RID), state="success")


class StatusTests(unittest.TestCase):
    def test_owner_only_and_newest_result_wins(self):
        other_run = dict(PASS, context=status.context(RID + 1))
        self.assertEqual(status.result([other_run, PASS], OWNER, RID), "success")
        self.assertIsNone(status.result([other_run], OWNER, RID))
        for creator in (None, {}, {"id": OWNER + 1}):
            self.assertIsNone(status.result([dict(PASS, creator=creator), PASS], OWNER, RID))
        for state in ("failure", "error", "pending"):
            self.assertEqual(status.result([dict(PASS, state=state), PASS], OWNER, RID), state)

    def invoke(self, mode, responses, owner_type="User", **overrides):
        with tempfile.TemporaryDirectory() as tmp:
            event, output = Path(tmp) / "event", Path(tmp) / "output"
            event.write_text(json.dumps({"repository": {"owner": dict(type=owner_type, id=OWNER, login="example")}}))
            env = dict(GITHUB_REPOSITORY=REPO, GITHUB_RUN_ID=str(RID), GITHUB_SHA=SHA, GITHUB_ACTOR="example",
                       GITHUB_EVENT_NAME="push", GITHUB_REF="refs/heads/main", GITHUB_EVENT_PATH=str(event),
                       GITHUB_OUTPUT=str(output))
            env.update(overrides)
            with patch.dict(os.environ, env, clear=True), patch.object(sys, "argv", ["mac_status", mode]), \
                    patch.object(status, "api", side_effect=responses) as api, \
                    patch.object(status.time, "sleep"), patch.object(status.time, "monotonic", side_effect=[0, 0, 900]), \
                    redirect_stdout(io.StringIO()):
                status.main()
            for request in api.call_args_list:
                self.assertEqual(request.args, (REPO, f"commits/{SHA}/statuses?per_page=100"))
            return output.read_text().strip() if output.exists() else None

    def test_route_and_verify_pending(self):
        pending = [dict(PASS, state="pending")]
        self.assertEqual(self.invoke("route", [pending]), "local=true")
        self.invoke("verify", [pending, [PASS]])
        self.assertEqual(self.invoke("route", [[], []]), "local=false")
        with self.assertRaises(SystemExit):
            self.invoke("verify", [pending, pending])
        with self.assertRaises(SystemExit):
            self.invoke("verify", [[dict(PASS, state="failure"), PASS]])

    def test_unavailable_api_falls_back_only_before_routing(self):
        error = subprocess.TimeoutExpired("gh", 30)
        self.assertEqual(self.invoke("route", [error]), "local=false")
        with self.assertRaises(subprocess.TimeoutExpired):
            self.invoke("verify", [error])

    def test_untrusted_events_never_read_or_verify_status(self):
        for changes in (dict(GITHUB_ACTOR="guest"), dict(GITHUB_EVENT_NAME="pull_request"),
                        dict(GITHUB_REF="refs/tags/v1"), dict(GITHUB_REF="refs/heads/feature"),
                        dict(owner_type="Organization")):
            with self.subTest(changes=changes):
                self.assertEqual(self.invoke("route", [], **changes), "local=false")
                with self.assertRaises(SystemExit):
                    self.invoke("verify", [], **changes)


class FallbackTests(unittest.TestCase):
    def test_capacity_requires_positive_evidence_and_no_work(self):
        for image in ("macos-26", "macos-15"):
            self.assertTrue(status.capacity_failure(dict(MAC, labels=[image]), [OUTAGE]))
        for changes in (dict(name="Windows"), dict(conclusion="failure"), dict(runner_id=23),
                        dict(steps=[{"name": "Build"}]), dict(labels=["self-hosted"])):
            self.assertFalse(status.capacity_failure(dict(MAC, **changes), [OUTAGE]))
        for annotations in ([], [dict(OUTAGE, annotation_level="notice")], [dict(OUTAGE, message="test failed")]):
            self.assertFalse(status.capacity_failure(MAC, annotations))

    def test_approval_is_bound_to_main_and_owner(self):
        with patch.object(local, "git", side_effect=[SHA]), self.assertRaises(SystemExit):
            local.approved("b" * 40)
        with patch.object(local.platform, "system", return_value="Darwin"), \
                patch.object(local.platform, "machine", return_value="arm64"), \
                patch.object(local, "git", side_effect=[SHA, f"https://github.com/{REPO}.git"]), \
                patch.object(local.subprocess, "check_output", return_value=b'{"login":"guest"}'), \
                self.assertRaises(SystemExit):
            local.approved(SHA)

    def test_only_exact_push_qualifies(self):
        self.assertTrue(local.run_matches(RUN, REPO, OWNER, SHA))
        for changes in (dict(head_sha="b" * 40), dict(head_branch="feature"), dict(actor={"id": OWNER + 1}),
                        dict(event="pull_request"), dict(head_repository={"full_name": "other/project"}),
                        dict(path=".github/workflows/other.yml")):
            self.assertFalse(local.run_matches(dict(RUN, **changes), REPO, OWNER, SHA))

    def watch(self, jobs, runs=None, tip=SHA, existing=None, annotations=(OUTAGE,), age=0, queue=0):
        runs = [RUN] if runs is None else runs

        def api(repo, path):
            self.assertEqual(repo, REPO)
            if path.startswith("actions/workflows/desktop.yml/runs?"):
                return {"workflow_runs": runs}
            if path == "commits/main":
                return {"sha": tip}
            if path == f"actions/runs/{RID}":
                return RUN
            if path == f"actions/runs/{RID}/jobs":
                return {"jobs": jobs}
            if path == f"actions/runs/{RID - 1}/jobs":
                return {"jobs": [MAC]}
            if path == "check-runs/55/annotations":
                return annotations
            self.fail(f"Unexpected API path {path}")

        def elapsed(stamp):
            return {"new": age, "queued": queue, "old": 3601, "recent": 60}[stamp]

        with patch.object(local, "api", side_effect=api), patch.object(local, "age", side_effect=elapsed), \
                patch.object(local, "read_status", return_value=existing), patch.object(local.time, "sleep"), \
                redirect_stdout(io.StringIO()):
            return local.watch(REPO, SHA, OWNER)

    def test_hosted_acquisition_and_failures_preclude_local_execution(self):
        for changes in (dict(runner_id=12), dict(steps=[{"name": "Rust"}]), dict(conclusion="failure"),
                        dict(status="in_progress", runner_id=45)):
            self.assertIsNone(self.watch([dict(MAC, **changes)]))
        self.assertIsNone(self.watch([MAC], annotations=[]))
        self.assertEqual(self.watch([MAC]), RID)
        self.assertEqual(self.watch([dict(MAC, status="queued", conclusion=None)], queue=180), RID)

    def test_only_recent_confirmed_outage_shortcuts_queue(self):
        prior = dict(RUN, id=RID - 1, status="completed", updated_at="recent", head_sha="b" * 40)
        step = dict(name="Check for an approved Mac fallback", status="in_progress")
        plan = dict(name="Check release inputs", steps=[step])
        self.assertEqual(self.watch([plan], runs=[RUN, prior]), RID)
        docs = dict(RUN, status="completed")
        self.assertIsNone(self.watch([], runs=[docs, prior]))
        for changes in (dict(updated_at="old"), dict(actor={"id": OWNER + 1}), dict(event="pull_request")):
            with self.assertRaises(SystemExit):
                self.watch([plan], runs=[RUN, dict(prior, **changes)])

    def test_timeouts_stale_push_and_existing_status(self):
        for changes in (dict(runs=[]), dict(runs=[dict(RUN, event="pull_request")]), dict(age=3601),
                        dict(tip="b" * 40), dict(existing="pending"), dict(existing="success")):
            with self.assertRaises(SystemExit):
                self.watch([MAC], **changes)
        with self.assertRaises(SystemExit):
            self.watch([dict(MAC, status="queued", conclusion=None)], queue=179)


if __name__ == "__main__":
    unittest.main()
