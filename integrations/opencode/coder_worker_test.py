"""Offline tests for the disposable llama.cpp benchmark worker."""

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from unittest.mock import Mock, patch

import coder_worker as worker


WORKLOADS = json.loads(worker.WORKLOADS.read_bytes())
LOG = "load_tensors: offloaded 29/29 layers to GPU\nMetal_Mapped model buffer size = 4401 MiB"


def frame(**changes):
    job = dict(id=1, suite=256, cap=256, index=0)
    job.update(changes)
    return json.dumps(job).encode() + b"\n"


def completion():
    return dict(model=worker.MODEL, usage=dict(prompt_tokens=103, completion_tokens=7),
                choices=[dict(message=dict(role="assistant", content="answer"), finish_reason="stop")])


class CoderWorkerTests(unittest.TestCase):
    def test_only_canonical_requests(self):
        for suite, cap in ((128, 128), (256, 256), (256, 512), (512, 512)):
            for i, prompt in enumerate(WORKLOADS[str(suite)]):
                request = frame(suite=suite, cap=cap, index=i)
                self.assertEqual(worker._parse(request, WORKLOADS), (1, prompt, cap))
                self.assertNotEqual(prompt, worker.WARMUP)
        for bad in (frame(index=-1), frame(index=4), frame(index=False), frame(suite=128),
                    frame(suite=256.0), frame(suite=512), frame(cap=128), frame(id="1"),
                    frame(prompt="extra"), frame(concise=True), frame(concise=2), frame(concise="yes"),
                    b'{"id":2,' + frame()[1:], b"[]", b"\xff"):
            with self.assertRaises(ValueError):
                worker._parse(bad, WORKLOADS)

    def test_device_evidence(self):
        self.assertEqual(worker._backend(LOG), "Metal")
        self.assertEqual(worker._backend(LOG.replace("Metal_Mapped", "MTL0_Mapped")), "Metal")
        self.assertEqual(worker._backend(LOG.replace("Metal_Mapped", "Vulkan0")), "Vulkan")
        for bad in (LOG.replace("29/", "28/"), LOG.replace("Metal", "CPU"), LOG + "\nllvmpipe",
                    LOG.splitlines()[1], LOG.replace("29/29", "0/0")):
            with self.assertRaisesRegex(worker.WorkerError, "full_gpu_offload_required"):
                worker._backend(bad)

    def test_private_post_and_receipt(self):
        with patch.object(worker.http.client, "HTTPConnection") as connect:
            conn = connect.return_value
            response = conn.getresponse.return_value
            response.status = 200
            doc = completion()
            doc["choices"][0]["finish_reason"] = "length"
            doc["usage"]["completion_tokens"] = 512
            response.read.return_value = json.dumps(doc).encode()
            answer = worker._complete(1234, "placeholder", WORKLOADS["256"][0], 512)
            self.assertEqual(connect.call_args.args, ("127.0.0.1", 1234))
            method, path, body, headers = conn.request.call_args.args
            self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
            self.assertEqual(headers["Authorization"], "Bearer placeholder")
            self.assertEqual(json.loads(body), dict(
                model="worker-qwen2.5-coder-7b-instruct-q4-k-m", seed=42, temperature=0,
                cache_prompt=False, stream=False, max_tokens=512,
                messages=[dict(role="system", content="Complete the task in full."),
                          dict(role="user", content=WORKLOADS["256"][0])]))
            self.assertGreaterEqual(answer.pop("elapsed_ms"), 0)
            self.assertEqual(answer, dict(prompt_tokens=103, completion_tokens=512,
                                          text="answer", finish="length"))
            for status, data in ((302, b""), (200, b"x" * 65537)):
                response.status = status
                response.read.return_value = data
                with self.assertRaises(worker.WorkerError):
                    worker._complete(1234, "placeholder", "test", 512)
            self.assertEqual(conn.close.call_count, 3)

    def test_invalid_completions_are_never_echoed(self):
        for changes in (dict(model="unknown"), dict(usage=dict(prompt_tokens=True, completion_tokens=7)),
                        dict(usage=dict(prompt_tokens=12, completion_tokens=257)),
                        dict(usage=dict(prompt_tokens=449, completion_tokens=73)), dict(choices=[]),
                        dict(choices=[dict(message=dict(role="assistant", content="bad"),
                                          finish_reason="tool_calls")])):
            out = io.StringIO()
            with patch.object(worker, "_request", return_value={**completion(), **changes}), \
                    contextlib.redirect_stdout(out):
                worker._serve(io.BytesIO(frame()), WORKLOADS, 1234, "placeholder")
            self.assertEqual(json.loads(out.getvalue()), dict(id=1, error="completion_failed"))

    def test_two_slots_bounded_queue_and_serialized_replies(self):
        barrier = threading.Barrier(2, timeout=5)
        release = threading.Event()

        def finish(*args):
            barrier.wait()
            if not release.wait(5):
                raise TimeoutError
            return dict(text="answer\n" * 50)

        class Stream(io.BytesIO):
            def readline(self, size):
                line = super().readline(size)
                if not line:
                    release.set()
                return line

        stream = Stream(b"".join(frame(id=i) for i in [1, 2, 1, 3, 4, 5]))
        out = io.StringIO()
        with patch.object(worker, "_complete", side_effect=finish), contextlib.redirect_stdout(out):
            worker._serve(stream, WORKLOADS, 1234, "placeholder")
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(sorted(r["id"] for r in rows if "text" in r), [1, 2, 3, 4])
        self.assertEqual([r["id"] for r in rows if r.get("error") == "duplicate_or_busy"], [1, 5])

    def test_rejects_unverified_model_before_launch(self):
        with patch.object(subprocess, "run") as version, patch.object(subprocess, "Popen") as start:
            with self.assertRaisesRegex(worker.WorkerError, "model_digest_mismatch"):
                with worker._server("server", worker.WORKLOADS):
                    self.fail("unexpected launch")
            version.assert_not_called()
            start.assert_not_called()

    def test_startup_warmup_and_shutdown(self):
        for valid in (True, False):
            out = io.StringIO()
            proc = Mock()
            proc.poll.return_value = None
            if not valid:
                proc.wait.side_effect = [subprocess.TimeoutExpired("server", 5), 0]
            digest = hashlib.sha256(worker.WORKLOADS.read_bytes()).hexdigest()

            def start(args, **kw):
                key_file = Path(args[args.index("--api-key-file") + 1])
                self.assertFalse(key_file.stat().st_mode & 0o077)
                self.assertNotIn(key_file.read_text().strip(), args)
                self.assertNotIn("LLAMA_ARG_HOST", kw["env"])
                kw["stdout"].write((LOG if valid else LOG.replace("29/", "7/")).encode())
                kw["stdout"].flush()
                return proc

            argv = ["worker", "--server", "server", "--model", str(worker.WORKLOADS)]
            with patch.dict(os.environ, LLAMA_ARG_HOST="bad"), patch.object(worker, "SHA256", digest), \
                    patch.object(sys, "argv", argv), patch.object(sys, "stdin", buffer=io.BytesIO(frame())), \
                    patch.object(subprocess, "run", return_value=Mock(
                        stdout=b"version: 0.0.0 (build 13837, commit test)")), \
                    patch.object(subprocess, "Popen", side_effect=start) as launch, \
                    patch.object(worker, "_request", return_value={"status": "ok"}), \
                    patch.object(worker, "_complete", return_value=dict(text="answer")) as chat, \
                    contextlib.redirect_stdout(out):
                self.assertEqual(worker.main(), 0 if valid else 1)
            proc.terminate.assert_called_once()
            self.assertEqual(proc.kill.called, not valid)
            args, = launch.call_args.args
            self.assertFalse(Path(args[args.index("--api-key-file") + 1]).exists())
            for k, v in (("--parallel", "2"), ("--ctx-size", "2048"), ("--host", "127.0.0.1"),
                         ("--verbosity", "4"), ("--log-colors", "off"),
                         ("--cache-ram", "0"), ("--fit", "off"), ("--n-gpu-layers", "99")):
                self.assertEqual(args[args.index(k) + 1], v)
            self.assertIn("--no-webui", args)
            self.assertIn("--no-cache-prompt", args)
            rows = [json.loads(line) for line in out.getvalue().splitlines()]
            if valid:
                self.assertEqual(rows, [dict(ready=True, slots=2, backend="Metal", version="b13837",
                                             model_sha256=digest, workloads_sha256=digest),
                                        dict(id=1, text="answer")])
                self.assertEqual([c.args[2] for c in chat.call_args_list],
                                 [worker.WARMUP, WORKLOADS["256"][0]])
            else:
                self.assertEqual(rows, [dict(ready=False, error="full_gpu_offload_required")])
                chat.assert_not_called()


if __name__ == "__main__":
    unittest.main()
