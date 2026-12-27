"""Requester tests on in-memory pipes, without a network or Metal."""

import base64
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import Lease, LeaseEnded, LocalModel, ProtocolError, RamoError, Terms
from ramo._expert_wire import LAYOUTS
from ramo._remote import RemoteExperts


def frame(**fields):
    return json.dumps(fields).encode() + b"\n"


OK = frame(done=True)
DONE = frame(done=dict(text="sample", token_ids=[2, 3], prompt_tokens=1,
                       ttft_ms=1.5, decode_tps=5.0, elapsed_ms=201.5, peak_bytes=1024))
TINY = LAYOUTS[1]
UPLOAD = frame(layout=1) + bytes(TINY.bank_bytes) + OK
EVAL = frame(evaluate=1) + bytes(TINY.request_bytes(1))
GRANT = Terms(384, 600, "qwen", model=True, cpu=True, gpu=True)
SHARE = dict(layer=0, share_weights=True, share_activations=True)


class TestRemote(unittest.TestCase):
    def setUp(self):
        self.lease = Mock(spec=Lease, terms=GRANT)
        self.live = 0
        self.commands = []

        def exchange(op, data):
            self.assertEqual(op, "expert")
            body = base64.b64decode(data, validate=True)
            self.commands.append(body[0])
            if body[0] == 1:
                self.live = TINY.bank_bytes
            if body[0] == 4:
                self.live = 0
            raw = b"\x01" + (bytes(256) if body[0] == 3 else b"")
            return dict(data=base64.b64encode(raw).decode())

        self.lease._call.side_effect = exchange
        self.lease.status.side_effect = lambda: dict(used=self.live)

    def script(self, replies):
        child = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(OK + replies))
        launch = patch("ramo.model.subprocess.Popen", return_value=child)
        launch.start()
        self.addCleanup(launch.stop)
        return LocalModel("mlx", Path.cwd(), cpu=True, gpu=True)

    def test_explicit_terms(self):
        self.assertTrue(GRANT._fields()["gpu"])
        self.assertNotIn("gpu", Terms()._fields())
        self.assertNotIn("gpu", Terms(16, 60, "moe", model=True, cpu=True)._fields())
        for options in (dict(mib=383), dict(gpu=1), dict(model=False), dict(cpu=False),
                        dict(gpu=False), dict(workload="moe"), dict(adaptive=True)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                Terms(**{**vars(GRANT), **options})

    def test_no_interchangeable_consent(self):
        with self.script(b"") as model:
            for overrides in (dict(share_weights=False), dict(share_activations=1),
                              dict(lease=Mock(spec=Lease, terms=Terms()))):
                with self.assertRaises(RamoError), model.remote_experts(
                        **dict(dict(lease=self.lease, **SHARE), **overrides)):
                    self.fail("unapproved data transfer")
            with self.assertRaises(RamoError), model.experts(self.lease, layer=0, share_weights=True):
                self.fail("compute grant used as storage")
        self.assertFalse(self.commands)

    def test_remote_lifecycle(self):
        self.assertEqual(TINY.bank_bytes, 221184)
        self.assertEqual(LAYOUTS[2].bank_bytes, 324 * 1024**2)
        with self.script(UPLOAD + EVAL + DONE) as model:
            with model.remote_experts(self.lease, **SHARE) as remote:
                with self.assertRaises(RamoError), model.remote_experts(self.lease, **SHARE):
                    self.fail("nested remote attachment")
                self.assertEqual(model.generate("sample").token_ids, (2, 3))
                self.assertEqual((remote.calls, remote.sent_bytes, remote.received_bytes), (1, 262, 256))
                self.assertEqual(remote.bytes_written, TINY.bank_bytes)
            self.assertEqual(self.commands, [1, 2, 3, 4])
            self.assertEqual(self.live, 0)
            self.lease.close.assert_not_called()

    def test_bad_layout_and_truncation(self):
        for data in (frame(layout=True), frame(layout=3), frame(layout=1) + b"bad", OK):
            with self.subTest(data=data), self.script(data) as model:
                with self.assertRaises(ProtocolError), model.remote_experts(self.lease, **SHARE):
                    self.fail("invalid upload")
        self.lease.close.assert_called_once()
        self.assertEqual(self.commands, [1])

    def test_invalid_result_or_loss_closes_grant(self):
        for value in (None, "bad!", "AA==", "AQ==", base64.b64encode(b"\x01" + b"\x80\x7f" * 128).decode(),
                      LeaseEnded("revoked")):
            with self.subTest(value=value), self.script(UPLOAD + EVAL + DONE) as model:
                self.live = 0
                self.setUp()
                with self.assertRaises(RamoError), model.remote_experts(self.lease, **SHARE):
                    self.lease._call.side_effect = [value if isinstance(value, Exception) else dict(data=value)]
                    model.generate("sample")
                self.lease.close.assert_called_once()
                self.assertEqual(self.commands, [1, 2])

    def test_eval_requires_complete_upload(self):
        with self.assertRaises(ProtocolError):
            RemoteExperts(self.lease)._evaluate(io.BytesIO(), 1)
        self.assertFalse(self.commands)

    def test_cache_hit_and_reset(self):
        read = frame(read=1) + frame(observe=[1])
        block = Mock()
        block.read.return_value = b"abcd"
        self.lease.terms = Terms(1)
        self.lease.allocate.return_value = block
        with self.script(frame(upload=[2, 4]) + b"ABCDabcd" + OK + (read + DONE) * 3) as model:
            with model.experts(self.lease, layer=0, share_weights=True, cache_mib=1, prefetch=1) as storage:
                for _ in range(2):
                    model.generate("sample")
                self.assertEqual(storage.stats()["hits"], 1)
                self.assertEqual(storage.stats()["steps"], 2)
                block.read.assert_called_once_with(4, 4)
                storage.configure(cache_mib=1)
                self.assertEqual(storage.stats()["hits"], 0)
                model.generate("sample")
                self.assertEqual(storage.bytes_read, 8)
            self.assertEqual(storage.stats()["resident_bytes"], 0)
            block.release.assert_called_once()

    def test_cached_hit_respects_revocation(self):
        self.lease.terms = Terms(1)
        self.lease.allocate.return_value.read.return_value = b"abcd"
        with self.script(frame(upload=[2, 4]) + b"ABCDabcd" + OK + (frame(read=1) + DONE) * 2) as model:
            with self.assertRaises(LeaseEnded), model.experts(
                    self.lease, layer=0, share_weights=True, cache_mib=1) as storage:
                model.generate("sample")
                self.lease.status.side_effect = LeaseEnded("revoked")
                model.generate("sample")
            self.assertEqual(storage.stats()["resident_bytes"], 0)
            self.assertEqual(storage.stats()["hits"], 0)

    def test_resident_layer_bounds(self):
        for stream, count in ((False, 1), (True, 0), (True, 256), (True, True)):
            with self.assertRaises(ValueError):
                LocalModel("mlx", Path.cwd(), cpu=True, gpu=True, stream=stream, resident_layers=count)
