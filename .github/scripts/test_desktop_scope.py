"""Offline desktop scope checks. Uses a disposable Git repository and a stub Actions API."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("desktop-scope.sh").resolve()
REPO = "example/project"
MAC = "macOS arm64 tests"


class Scope(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.git("init", "-q")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.invalid")
        self.commit("main.go", "source")
        self.base = self.git("rev-parse", "HEAD")
        # No credentials or network. A second page checks pagination, and a
        # marker replaces real waiting for a source build in progress.
        self.file("bin/gh", """#!/bin/bash
set -eu
case "$*" in
    "api "*"/workflows/desktop.yml/runs?"*)
        if [[ -f pending && ! -f waited ]]; then cat pending; else cat runs; fi ;;
    "api --paginate "*"/runs/42/jobs?filter=all"*) cat jobs ;;
    "api --paginate "*"/runs/42/artifacts?"*) cat artifacts ;;
    *) exit 1 ;;
esac
""").chmod(0o755)
        self.file("bin/sleep", "#!/bin/bash\ntouch waited\n").chmod(0o755)
        self.file(".github/scripts/verify-appcast.py",
                  "from pathlib import Path\nassert Path('updates/appcast.xml').read_text() == 'verified'\n")
        self.source = dict(id=42, head_sha=self.base, event="push", status="completed",
                           head_branch="main", head_repository={"full_name": REPO},
                           conclusion="success", run_number=1)
        self.jobs = [dict(name=name, conclusion="success", run_attempt=1) for name in
                     ("Linux x64 tests and desktop", "Windows x64 tests and desktop", MAC)]
        self.archives = [dict(name=name, size_in_bytes=10, expired=False,
                              workflow_run=dict(id=42, head_sha=self.base))
                         for name in ("Ramo-linux-x64.tar.gz", "Ramo-windows-x64.zip")]

    def file(self, name, contents):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
        return path

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True).strip()

    def commit(self, name, contents):
        self.file(name, contents)
        self.git("add", name)
        self.git("-c", "commit.gpgsign=false", "commit", "-qm", "test")

    def decide(self, event="push", ref="tag", before=None):
        metadata = dict(repository=dict(default_branch="main"), before=before or self.base)
        if event == "pull_request":
            metadata["pull_request"] = dict(base=dict(sha=metadata.pop("before")))
        self.file("event.json", json.dumps(metadata))
        self.file("output", "")
        self.file("runs", json.dumps(dict(workflow_runs=[self.source])))
        self.file("jobs", "\n".join(json.dumps(dict(jobs=page)) for page in [self.jobs[:1], self.jobs[1:]]))
        self.file("artifacts", json.dumps(dict(artifacts=self.archives)))
        env = dict(PATH=str(self.root / "bin") + os.pathsep + os.environ["PATH"],
                   GITHUB_EVENT_NAME=event, GITHUB_REF_TYPE=ref, GITHUB_REPOSITORY=REPO,
                   GITHUB_EVENT_PATH="event.json", GITHUB_OUTPUT="output")
        subprocess.run(["bash", SCRIPT], cwd=self.root, env=env, check=True, capture_output=True)
        return dict(line.split("=", 1) for line in (self.root / "output").read_text().splitlines())

    def test_docs_push_and_pr(self):
        for name in ["README.md", "examples/results/benchmark.csv", "brand/DeepSeek.svg"]:
            self.commit(name, "docs")
        for event in ["pull_request", "push"]:
            self.assertEqual(self.decide(event, "branch"), dict(build="false", reason="documentation"))
        self.assertEqual(self.decide("workflow_dispatch", "branch")["build"], "true")

    def test_full_range_and_missing_base(self):
        self.commit("main.go", "change")
        self.commit("README.md", "docs")
        for event in ["pull_request", "push"]:
            self.assertEqual(self.decide(event, "branch")["build"], "true")
            for base in ["0" * 40, "a" * 40]:
                self.assertEqual(self.decide(event, "branch", base)["build"], "true")

    def test_renamed_code_is_not_docs(self):
        self.git("mv", "main.go", "README.md")
        self.git("-c", "commit.gpgsign=false", "commit", "-qm", "rename")
        self.assertEqual(self.decide(ref="branch")["build"], "true")

    def test_feed_and_tag(self):
        self.assertEqual(self.decide()["reused_run_id"], "42")
        self.commit("updates/appcast.xml", "verified")
        self.assertEqual(self.decide(ref="branch")["reused_run_id"], "42")
        self.commit("updates/appcast.xml", "invalid")
        with self.assertRaises(subprocess.CalledProcessError):
            self.decide(ref="branch")

    def test_source_can_finish_after_tag(self):
        self.file("pending", json.dumps(dict(workflow_runs=[dict(self.source, status="in_progress",
                                                                  conclusion=None)])))
        self.assertEqual(self.decide()["reused_run_id"], "42")
        self.assertTrue((self.root / "waited").exists())

    def test_wrong_source_or_failed_build(self):
        for field in [dict(head_sha="0" * 40), dict(head_branch="tag"), dict(event="pull_request"),
                      dict(conclusion="failure"), dict(id=99)]:
            old = self.source
            self.source = dict(old, **field)
            self.assertEqual(self.decide()["build"], "true")
            self.source = old

    def test_latest_attempt_per_platform(self):
        self.jobs[2]["conclusion"] = "cancelled"
        self.assertEqual(self.decide()["build"], "true")
        self.jobs.append(dict(name=MAC, conclusion="success", run_attempt=2))
        self.assertEqual(self.decide()["build"], "false")
        self.jobs[-1]["name"] = MAC + " (local)"
        self.assertEqual(self.decide()["build"], "false")
        self.jobs.append(dict(self.jobs[0], conclusion="failure", run_attempt=3))
        self.assertEqual(self.decide()["build"], "true")

    def test_missing_release_archives(self):
        self.archives[0]["expired"] = True
        self.assertEqual(self.decide()["build"], "true")
        self.archives[0]["expired"] = False
        self.archives[1]["workflow_run"]["head_sha"] = "0" * 40
        self.assertEqual(self.decide()["build"], "true")
        self.archives.clear()
        self.assertEqual(self.decide()["build"], "true")


if __name__ == "__main__":
    unittest.main()
