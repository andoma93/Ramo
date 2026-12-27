"""Offline local model protocol tests with in-memory pipes and expert records."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import (
    MIB, Block, Generation, Lease, LeaseEnded, LocalModel, ProtocolError, RamoError, Terms, Unavailable,
)


def frame(**fields):
    return json.dumps(fields).encode() + b"\n"


OK = frame(done=True)
UPLOAD = frame(upload=[2, 4]) + b"ABCDabcd"
RESULT = frame(done=dict(text="sample", token_ids=[2, 3], prompt_tokens=1,
                         ttft_ms=1.5, decode_tps=5.0, elapsed_ms=201.5, peak_bytes=1024))


class LocalModelTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.file = self.directory / "fixture.gguf"
        self.file.touch()

        process = patch("ramo.model.subprocess.Popen")
        self.launch = process.start()
        self.addCleanup(process.stop)
        self.lease = Mock(spec=Lease, terms=Terms(1))
        self.lease.status.return_value = {"used": 0}
        self.block = Mock(spec=Block)
        self.lease.allocate.return_value = self.block

    def mlx(self, **options):
        return LocalModel("mlx", self.directory, cpu=True, gpu=True, **options)

    def script(self, replies):
        child = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(replies))
        self.launch.return_value = child
        return child

    def assert_closed(self, child):
        child.kill.assert_called()
        child.wait.assert_called_once_with()
        self.assertTrue(child.stdout.closed and child.stdin.closed)

    def test_explicit_cpu_and_gpu_consent(self):
        for backend, path, kwargs in (
            ("other", self.file, dict(cpu=True)),
            ("llama", self.file, {}), ("llama", self.file, dict(cpu=1)),
            ("llama", self.file, dict(cpu=True, gpu=True)),
            ("llama", self.file, dict(cpu=True, stream=True)),
            ("mlx", self.directory, dict(cpu=True)),
            ("mlx", self.directory, dict(gpu=True)),
            ("mlx", self.directory, dict(cpu=True, gpu=1)),
            ("mlx", self.directory, dict(cpu=True, gpu=True, stream=1)),
        ):
            with self.subTest(backend=backend, options=kwargs), self.assertRaises(ValueError):
                LocalModel(backend, path, **kwargs)
        self.launch.assert_not_called()

    def test_checkpoint_and_runtime_bounds(self):
        for bad in ("", self.file, self.directory / "missing"):
            with self.assertRaises(ValueError):
                LocalModel("mlx", bad, cpu=True, gpu=True)
        with self.assertRaises(ValueError):
            LocalModel("llama", self.directory, cpu=True)
        for kwargs in (dict(context=31), dict(context=8193), dict(context=True),
                       dict(timeout=0), dict(timeout=601), dict(timeout=1.5)):
            with self.assertRaises(ValueError):
                self.mlx(**kwargs)
        self.launch.assert_not_called()

    def test_isolated_load_typed_generation_and_close(self):
        child = self.script(OK + RESULT + RESULT)
        with self.mlx(stream=True) as model:
            argv = self.launch.call_args.args[0]
            self.assertEqual(argv[:3], [sys.executable, "-I", "-B"])
            options = self.launch.call_args.kwargs
            self.assertTrue(options["close_fds"])
            for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
                self.assertEqual(options["env"][key], "1")
            with self.assertRaises(RamoError):
                model.__enter__()
            self.assertIsInstance(model.generate("sample", max_tokens=2), Generation)
            result = model.generate((8,), max_tokens=2)
            self.assertEqual(result.token_ids, (2, 3))
            self.assertEqual(result.peak_bytes, 1024)
            load, first, second = map(json.loads, child.stdin.getvalue().splitlines())
            self.assertEqual(load, dict(op="load", backend="mlx", path=str(self.directory.resolve()),
                                        context=2048, stream=True))
            self.assertEqual(first, dict(op="generate", prompt="sample", limit=2))
            self.assertEqual(second, dict(op="generate", prompt=[8], limit=2))
        model.close()
        self.assert_closed(child)
        with self.assertRaises(Unavailable):
            model.generate([8])

    def test_context_limit_and_deltas_preserve_the_worker(self):
        child = self.script(OK + frame(context_limit=True) + frame(delta="sam") + frame(delta="ple") + RESULT)
        parts = []
        with self.mlx() as model:
            with self.assertRaises(ValueError):
                model.generate("too long", max_tokens=2)
            result = model.generate("hello", max_tokens=2, on_text=parts.append)
            self.assertEqual(parts, ["sam", "ple"])
            self.assertEqual("".join(parts), result.text)
            self.assertTrue(json.loads(child.stdin.getvalue().splitlines()[-1])["deltas"])
        self.assert_closed(child)

    def test_unrequested_deltas_stop_inference(self):
        child = self.script(OK + frame(delta="unexpected"))
        with self.mlx() as model, self.assertRaises(ProtocolError):
            model.generate("hello")
        self.assert_closed(child)

    def test_invalid_prompts_do_not_reach_worker(self):
        child = self.script(OK)
        with self.mlx(context=32) as model:
            before = child.stdin.getvalue()
            for prompt in ("", "é" * 16385, [], [-1], [True], [2**31], [1.5],
                           [1] * 31, b"text", None):
                with self.assertRaises(ValueError):
                    model.generate(prompt, max_tokens=2)
            for limit in (True, 0, -1, 32, 1.5):
                with self.assertRaises(ValueError):
                    model.generate([1], max_tokens=limit)
            self.assertEqual(child.stdin.getvalue(), before)

    def test_experts_require_storage_lease_and_separate_consent(self):
        compute = Mock(spec=Lease, terms=Terms(16, 60, "moe", model=True, cpu=True))
        child = self.script(OK)
        with self.mlx() as model:
            before = child.stdin.getvalue()
            for lease, consent in ((self.lease, False), (self.lease, 1), (object(), True), (compute, True)):
                with self.assertRaises(RamoError), model.experts(lease, layer=0, share_weights=consent):
                    self.fail("unapproved attachment")
            for layer in (-1, 256, True):
                with self.assertRaises(ValueError), model.experts(self.lease, layer=layer, share_weights=True):
                    self.fail("invalid layer")
            self.assertEqual(child.stdin.getvalue(), before)
        self.script(OK)
        with LocalModel("llama", self.file, cpu=True) as model:
            with self.assertRaises(RamoError), model.experts(self.lease, layer=0, share_weights=True):
                self.fail("CPU-only backend accepted expert storage")
        self.lease.allocate.assert_not_called()
        compute.allocate.assert_not_called()

    def test_expert_integrity_and_release(self):
        child = self.script(OK + UPLOAD + OK + frame(read=1) + RESULT)
        self.block.read.return_value = b"abcd"
        with self.mlx() as model:
            with model.experts(self.lease, layer=0, share_weights=True) as storage:
                self.lease.allocate.assert_called_once_with(8)
                self.assertEqual(self.block.write.call_args_list, [call(b"ABCD"), call(b"abcd")])
                self.assertEqual(storage.bytes_written, 8)
                with self.assertRaises(RamoError), model.experts(self.lease, layer=1, share_weights=True):
                    self.fail("nested attachment")
                self.assertEqual(model.generate([8], max_tokens=2).token_ids, (2, 3))
                self.block.read.assert_called_once_with(4, 4)
                self.assertEqual(storage.bytes_read, 4)
                self.assertTrue(child.stdin.getvalue().endswith(b"abcd"))
                self.block.release.assert_not_called()
            self.block.release.assert_called_once_with()
            self.assert_closed(child)
            with self.assertRaises(Unavailable):
                model.generate([8])

    def test_remaining_quota_checked_before_allocation(self):
        child = self.script(OK + UPLOAD)
        self.lease.status.return_value = {"used": MIB - 7}
        with self.mlx() as model:
            with self.assertRaisesRegex(RamoError, "available"), model.experts(
                    self.lease, layer=0, share_weights=True):
                self.fail("attachment over quota")
        self.lease.allocate.assert_not_called()
        self.assert_closed(child)

    def test_attachment_requires_a_real_upload(self):
        child = self.script(OK + OK)
        with self.mlx() as model:
            with self.assertRaises(ProtocolError), model.experts(
                    self.lease, layer=0, share_weights=True):
                self.fail("worker acknowledged attachment without transferring experts")
        self.lease.allocate.assert_not_called()
        self.assert_closed(child)

    def test_bank_bounds_rejected_before_allocation(self):
        for count, size in ((0, 4), (257, 4), (True, 4), (2, 0), (1, 16 * MIB + 1)):
            with self.subTest(count=count, size=size):
                child = self.script(OK + frame(upload=[count, size]))
                with self.mlx() as model:
                    with self.assertRaises(ValueError), model.experts(
                            self.lease, layer=0, share_weights=True):
                        self.fail("invalid expert dimensions")
                self.lease.allocate.assert_not_called()
                self.assert_closed(child)

    def test_revocation_during_upload_drops_partial_bank(self):
        child = self.script(OK + UPLOAD + OK)
        self.block.write.side_effect = [None, LeaseEnded("revoked")]
        with self.mlx() as model:
            with self.assertRaises(LeaseEnded), model.experts(self.lease, layer=0, share_weights=True):
                self.fail("revoked upload was published")
        self.block.release.assert_called_once_with()
        self.assert_closed(child)

    def test_attachment_aborts_and_releases_partial_bank(self):
        for reply, error in (
            (frame(upload=[2, 4]) + b"ABCDef", ProtocolError),
            (UPLOAD + frame(error="backend could not attach"), RamoError),
            (UPLOAD + UPLOAD, ProtocolError),
            (UPLOAD, Unavailable),
        ):
            with self.subTest(error=error):
                child = self.script(OK + reply)
                self.block.reset_mock()
                with self.mlx() as model:
                    with self.assertRaises(error), model.experts(self.lease, layer=0, share_weights=True):
                        self.fail("partial bank published")
                self.assert_closed(child)
                self.block.release.assert_called_once_with()

    def test_failed_or_revoked_read_stops_worker_and_drops_storage(self):
        # Even a complete record from a different index must be rejected.
        for value, error in ((b"ABCD", ProtocolError), (b"abc", ProtocolError),
                             (LeaseEnded("revoked"), LeaseEnded), (RamoError("read failed"), RamoError)):
            with self.subTest(error=error):
                child = self.script(OK + UPLOAD + OK + frame(read=1) + RESULT)
                self.block.reset_mock()
                self.block.read.side_effect = [value]
                with self.mlx() as model:
                    with self.assertRaises(error), model.experts(self.lease, layer=0, share_weights=True) as storage:
                        model.generate([8], max_tokens=2)
                self.assertEqual(storage.bytes_read, 0)
                self.block.release.assert_called_once_with()
                self.assert_closed(child)

    def test_unexpected_or_oversized_worker_reply_terminates_process(self):
        for reply, error in ((b"", Unavailable), (b"invalid\n", Unavailable),
                             (b"{}" * MIB, ProtocolError), (frame(read=1), ProtocolError)):
            with self.subTest(error=error):
                child = self.script(reply)
                with self.assertRaises(error), self.mlx():
                    self.fail("invalid load response accepted")
                self.assert_closed(child)

    def expire(self, seconds, callback):
        # Fire the deadline synchronously, independent of OS scheduling.
        self.assertEqual(seconds, 3)
        self.timer = Mock()
        self.timer.start.side_effect = callback
        return self.timer

    def test_generation_timeout_kills_worker_and_releases_bank(self):
        child = self.script(OK + UPLOAD + OK)
        with self.mlx(timeout=3) as model:
            with self.assertRaisesRegex(Unavailable, "timed out"), model.experts(
                    self.lease, layer=0, share_weights=True):
                with patch("ramo.model.threading.Timer", side_effect=self.expire):
                    model.generate([8], max_tokens=2)
        self.timer.cancel.assert_called_with()
        self.timer.join.assert_called_with()
        self.assert_closed(child)
        self.block.release.assert_called_once_with()

    def test_buffered_result_cannot_override_timeout(self):
        child = self.script(OK + RESULT)
        with self.mlx(timeout=3) as model:
            with patch("ramo.model.threading.Timer", side_effect=self.expire):
                with self.assertRaisesRegex(Unavailable, "timed out"):
                    model.generate([8], max_tokens=2)
            self.assert_closed(child)


if __name__ == "__main__":
    unittest.main()
