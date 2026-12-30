"""Offline tests for the loopback agent client."""

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import agents


def answer(job):
    return dict(id=job["id"], model=job["model"], worker="Test", text="Done", prompt_tokens=4,
                completion_tokens=1, attempts=1, run_ms=25, wait_ms=0)


class ClientTests(unittest.TestCase):
    def invoke(self, *args):
        requests = []

        def fake_submit(jobs):
            requests.extend(jobs)
            return {"results": [answer(job) for job in jobs]}

        with patch.object(agents, "submit", side_effect=fake_submit), contextlib.redirect_stdout(io.StringIO()) as out:
            agents.main(args)
        return requests, out.getvalue()

    def test_isolated_prompts(self):
        with patch.object(agents, "read_context") as read:
            jobs, output = self.invoke("--json", "What is 1+1?", "What is 2+3?")
            read.assert_not_called()
        self.assertEqual([j["prompt"] for j in jobs], ["What is 1+1?", "What is 2+3?"])
        self.assertEqual([j["id"] for j in jobs], ["task-1", "task-2"])
        self.assertEqual(json.loads(output)["results"], [answer(j) for j in jobs])
        self.assertTrue(all(j["model"] == agents.MODELS[0] and j["max_tokens"] == 64 for j in jobs))

    def test_invalid_cli_never_connects(self):
        for args in [[], [" "], ["--review"], ["--review", "one", "two"], ["a"] * 9, ["é" * 2049],
                     ["one", "--max-tokens", "0"], ["one", "--max-tokens", "65"],
                     ["one", "--q4", "--max-tokens", "513"], ["one", "--q4", "--max-tokens", "0"],
                     ["one", "--model", agents.MIXED_MODEL, "--max-tokens", "128"],
                     ["one", "--model", agents.MODELS[1], "--max-tokens", "128"],
                     ["one", "--model", agents.MIXED_MODEL, "--q4"],
                     ["one", "--model", "unknown"], ["one", "--share", "file.txt"]]:
            with self.subTest(args=args[:1]), patch.object(agents, "submit") as submit, \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as failure:
                    agents.main(args)
                submit.assert_not_called()
                self.assertEqual(failure.exception.code, 2)

    def test_review(self):
        jobs, output = self.invoke("--review", "--model", agents.MODELS[1], "--max-tokens", "12", "Focus here")
        self.assertEqual([j["id"] for j in jobs], ["risks", "tests"])
        self.assertTrue(all(j["model"] == agents.MODELS[1] and j["max_tokens"] == 12 for j in jobs))
        self.assertTrue(all(j["prompt"].endswith("Focus here") for j in jobs))
        self.assertNotEqual(jobs[0]["prompt"], jobs[1]["prompt"])
        self.assertIn("[risks] Test", output)

    def test_loopback_only(self):
        jobs, _ = self.invoke("One", "Two")
        expected = {"results": [answer(j) for j in jobs]}
        with patch.object(agents.http.client, "HTTPConnection") as ctor:
            conn = ctor.return_value
            response = conn.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps(expected).encode()
            self.assertEqual(agents.submit(jobs), expected)
            self.assertEqual(ctor.call_args.args, ("127.0.0.1", 19427))
            method, path, body, headers = conn.request.call_args.args
            self.assertEqual((method, path), ("POST", "/v1/agents"))
            self.assertEqual(json.loads(body), {"tasks": jobs})
            self.assertEqual(headers, {"Content-Type": "application/json"})
            conn.close.assert_called_once()

    def test_q4_receipt_and_read_metrics(self):
        jobs, _ = self.invoke("--model", agents.MIXED_MODEL, "Test")
        receipt = dict(answer(jobs[0]), routed_q4=True, weight_read_bytes=1 << 20, weight_wait_ms=300)
        with patch.object(agents.http.client, "HTTPConnection") as ctor, contextlib.redirect_stdout(io.StringIO()) as out:
            response = ctor.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps({"results": [receipt]}).encode()
            agents.main(["--model", agents.MIXED_MODEL, "Test"])
            self.assertIn("Q4 experts", out.getvalue())
            self.assertIn("1.0 MiB requested", out.getvalue())
            for invalid in [dict(routed_q4=1), dict(weight_read_bytes=-1), dict(weight_wait_ms=True)]:
                response.read.return_value = json.dumps({"results": [dict(receipt, **invalid)]}).encode()
                with self.assertRaises(ValueError):
                    agents.submit(jobs)
            receipt["model"] = jobs[0]["model"] = agents.MODELS[0]
            response.read.return_value = json.dumps({"results": [receipt]}).encode()
            with self.assertRaises(ValueError):
                agents.submit(jobs)

    def test_require_compressed_experts_for_long_replies(self):
        jobs, _ = self.invoke("--q4", "One")
        self.assertEqual(jobs, [dict(id="task-1", model="deepseek-v2-lite-chat-q4", max_tokens=128, prompt="One")])
        for cap in (1, 128, 256, 512):
            with self.subTest(cap=cap):
                jobs, _ = self.invoke("--q4", "--max-tokens", str(cap), "One")
                explicit, _ = self.invoke("--model", agents.Q4_MODEL, "--max-tokens", str(cap), "One")
                self.assertEqual(jobs, explicit)
                self.assertEqual(jobs[0]["max_tokens"], cap)
                expected = dict(answer(jobs[0]), routed_q4=True, prompt_tokens=448, completion_tokens=cap)
                with patch.object(agents.http.client, "HTTPConnection") as ctor:
                    response = ctor.return_value.getresponse.return_value
                    response.status = 200
                    response.read.return_value = json.dumps({"results": [expected]}).encode()
                    self.assertEqual(agents.submit(jobs)["results"], [expected])
                    for invalid in [answer(jobs[0]), dict(expected, routed_q4=False), dict(expected, prompt_tokens=449),
                                    dict(expected, completion_tokens=cap + 1), dict(expected, completion_tokens=0)]:
                        response.read.return_value = json.dumps({"results": [invalid]}).encode()
                        with self.assertRaises(ValueError):
                            agents.submit(jobs)

    def test_parallel_indicator_uses_observed_overlap(self):
        jobs, _ = self.invoke("One", "Two")
        rows = [dict(answer(j), slots=2, parallel=i == 0) for i, j in enumerate(jobs)]
        rows[1].update(slots=1, calibration=True)
        rows[0]["reused"] = True
        with patch.object(agents.http.client, "HTTPConnection") as ctor, contextlib.redirect_stdout(io.StringIO()) as out:
            response = ctor.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps({"results": rows}).encode()
            agents.main(["One", "Two"])
            self.assertEqual(out.getvalue().count("Parallel on this worker"), 1)
            self.assertEqual(out.getvalue().count("Measuring solo speed"), 1)
            self.assertEqual(out.getvalue().count("Warm model"), 1)
            rows[0]["reused"] = 1
            response.read.return_value = json.dumps({"results": rows}).encode()
            with self.assertRaises(ValueError):
                agents.submit(jobs)
            del rows[0]["reused"]
            for slots, overlap in [(True, False), (0, False), (3, True), (2, "yes"), (1, True)]:
                rows[0].update(slots=slots, parallel=overlap)
                response.read.return_value = json.dumps({"results": rows}).encode()
                with self.assertRaises(ValueError):
                    agents.submit(jobs)

    def test_no_redirects_retries_or_untrusted_reordering(self):
        jobs, _ = self.invoke("One", "Two")
        for status, data in [(307, b""), (409, b""), (200, b""), (200, b"x" * (agents.MAX_REPLY + 1)),
                             (200, b'{"results":[]}'),
                             (200, json.dumps({"results": [answer(j) for j in reversed(jobs)]}).encode())]:
            with self.subTest(status=status), patch.object(agents.http.client, "HTTPConnection") as ctor:
                conn = ctor.return_value
                response = conn.getresponse.return_value
                response.status = status
                response.read.return_value = data
                with self.assertRaises(ValueError):
                    agents.submit(jobs)
                conn.request.assert_called_once()
                conn.close.assert_called_once()

    def test_escape_sequences_are_not_rendered(self):
        self.assertEqual(agents.readable("ok\x1b[31m\n\u202e"), "ok?[31m\n?")


@unittest.skipUnless(os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW"), "POSIX file sharing")
class FileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(temp.name)
        Path("src").mkdir()
        Path("src/code.py").write_text("print(1)", encoding="utf-8")

    def test_just_the_selected_file(self):
        with patch.object(agents, "submit", return_value={"results": []}) as submit:
            agents.main(["--review", "--share-file", "src/code.py"])
            jobs, = submit.call_args.args
            self.assertEqual(len(jobs), 2)
            for job in jobs:
                self.assertTrue(job["prompt"].endswith("print(1)"))
                self.assertNotIn("src/code.py", job["prompt"])

    def test_rejects_unsafe_paths_and_nontext(self):
        Path("alias.py").symlink_to("src/code.py")
        Path("link").symlink_to("src", target_is_directory=True)
        Path("dir.txt").mkdir()
        os.mkfifo("fifo.txt")
        Path("text.md").write_bytes(b"bad\0")
        Path("data.txt").write_bytes(b"\xff")
        Path("long.md").write_bytes(b"x" * 4097)
        Path("secret.txt").write_text("example")
        Path("data.md").write_text("password = example")
        Path("base.py").write_text("print(2)")
        os.link("base.py", "other.py")
        for path in ["alias.py", "link/code.py", "other.py", "dir.txt", "fifo.txt",
                     "text.md", "data.txt", "long.md", "secret.txt", "data.md", "src/../other.py",
                     ".hidden/other.py", str(Path("src/code.py").resolve()), "C:/example.txt"]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                agents.read_context(path)

    def test_limit_applies_to_the_combined_prompt(self):
        Path("note.md").write_bytes(b"x" * 4090)
        with patch.object(agents, "submit") as submit, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                agents.main(["Look", "--share-file", "note.md"])
            submit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
