"""Offline stage tests. No network, model weights or GPU are required."""

import base64
import contextlib
import io
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ramo import Lease, LocalModel, ProtocolError, RamoError, RemoteStage, Terms
from ramo._expert_wire import STAGE_GRANTS, StageLayout, stage_tensors
from ramo.expert_trial import _terms, main


class StageTests(unittest.TestCase):
    def setUp(self):
        self.lease = Mock(spec=Lease, terms=_terms(2))
        self.stage = RemoteStage(self.lease, 2)

    def test_exact_weight_layout_and_quota(self):
        tensors = list(stage_tensors())
        self.assertEqual(len(tensors), 28)
        size = sum(math.prod(shape) * (4 if dtype == "uint32" else 2) for _, _, shape, dtype in tensors)
        self.assertEqual(size, 350_511_616)
        for n, mib in enumerate(STAGE_GRANTS, 1):
            self.assertEqual(StageLayout(n).bank_bytes, size * n)
            self.assertEqual(_terms(n), Terms(mib, 600, "stage", model=True, cpu=True, gpu=True))
            self.assertGreaterEqual(mib * 2**20 - size * n, 96 * 2**20)
            if n > 1:
                lease = Mock(spec=Lease, terms=Terms(mib - 1, 600, "stage", model=True, cpu=True, gpu=True))
                with self.assertRaises(RamoError):
                    RemoteStage(lease, n)
        for n in (False, 0, 5, 1.0):
            with self.assertRaises(ValueError):
                _terms(n)
        for change in (dict(mib=447), dict(gpu=False), dict(model=False), dict(cpu=False), dict(adaptive=True)):
            with self.assertRaises(ValueError):
                Terms(**{**vars(_terms(1)), **change})

    def test_consent_does_not_cross_workloads(self):
        model = LocalModel("mlx", Path.cwd(), cpu=True, gpu=True, stream=True, resident_layers=2)
        bank = Mock(spec=Lease, terms=_terms(None))
        args = dict(lease=self.lease, layer=0, layers=2, share_weights=True, share_activations=True)
        with patch.object(model, "_check"):
            for change in (dict(lease=bank), dict(layer=1), dict(layers=True),
                           dict(share_weights=False), dict(share_activations=1), dict(compare=1)):
                with self.assertRaises((ValueError, RamoError)), model.remote_stage(**{**args, **change}):
                    self.fail("unexpected transfer")
            with self.assertRaises(RamoError), model.remote_experts(
                    self.lease, layer=0, share_weights=True, share_activations=True):
                self.fail("stage used as an expert bank")
        self.lease._call.assert_not_called()
        bank._call.assert_not_called()

    def test_default_streaming_residency_is_half_the_layers(self):
        model = LocalModel("mlx", Path.cwd(), cpu=True, gpu=True, stream=True)
        with patch.object(model, "_check"), patch.object(model, "_delegate") as delegate:
            with self.assertRaisesRegex(ValueError, "resident layers"), model.remote_stage(
                    self.lease, layer=23, layers=2, share_weights=True, share_activations=True):
                self.fail("unexpected transfer")
            delegate.assert_not_called()
            with model.remote_stage(self.lease, layer=22, layers=2, share_weights=True, share_activations=True):
                delegate.assert_called_once()

    def test_only_declared_layout_and_complete_upload(self):
        for value in (1, 3, 2.0, True):
            with self.assertRaises(ProtocolError):
                self.stage._upload(io.BytesIO(), value)
        self.lease._call.assert_not_called()
        self.lease.status.return_value = {"used": 0}
        self.lease._call.return_value = {"data": "AQ=="}
        with self.assertRaises(ProtocolError):
            self.stage._upload(io.BytesIO(b"short"), 2)
        self.lease._call.assert_called_once_with("expert", data=base64.b64encode(b"\x05\x02").decode())
        with self.assertRaises(ProtocolError):
            self.stage._evaluate(io.BytesIO(), [1, 0])

    def test_kv_positions_reset_and_bounds(self):
        self.stage._layout = StageLayout(2)
        self.stage.bytes_written = self.stage._layout.bank_bytes
        self.stage._exchange = Mock(side_effect=lambda body, size: body[4:])
        for rows, pos in [(32, 0), (1, 32), (1, 33), (1, 0)]:
            data = bytes(rows * 4096)
            self.assertEqual(self.stage._evaluate(io.BytesIO(data), [rows, pos]), data)
            self.stage._exchange.assert_called_with(bytes((6, rows, 0, pos)) + data, len(data))
        self.assertEqual(self.stage.calls, 4)
        self.assertEqual(self.stage.sent_bytes, 35 * 4096)
        self.assertEqual(self.stage.received_bytes, self.stage.sent_bytes)
        for shape in (None, 1, [1], [1, 2], [1, -1], [True, 1], [1, False], [0, 1], [33, 1]):
            with self.assertRaises(ProtocolError):
                self.stage._evaluate(io.BytesIO(), shape)
        self.stage._offset = 4095
        with self.assertRaises(ProtocolError):
            self.stage._evaluate(io.BytesIO(), [2, 4095])
        self.assertEqual(self.stage._exchange.call_count, 4)

    def test_context_and_release_through_local_worker(self):
        # A tiny transfer stands in for the two complete layers on private pipes.
        def frame(**data):
            return json.dumps(data).encode() + b"\n"
        ok = frame(done=True)
        child = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(
            ok + frame(layout=2) + b"abcd" + ok + frame(evaluate=[1, 0]) + bytes(4096)
            + frame(done=dict(text="sample", token_ids=[1, 2], prompt_tokens=1, elapsed_ms=2,
                              ttft_ms=1, decode_tps=1000, peak_bytes=16))))
        self.lease.status.side_effect = [dict(used=n) for n in (0, 4, 0)]
        calls = []

        def exchange(op, data):
            body = base64.b64decode(data, validate=True)
            calls.append(body)
            raw = b"\x01" + (bytes(4096) if body[0] == 6 else b"")
            return dict(data=base64.b64encode(raw).decode())

        self.lease._call.side_effect = exchange
        with patch("ramo.model.subprocess.Popen", return_value=child), patch.object(StageLayout, "bank_bytes", 4):
            with LocalModel("mlx", Path.cwd(), cpu=True, gpu=True) as model:
                with model.remote_stage(self.lease, layer=1, layers=2, share_weights=True,
                                        share_activations=True) as remote:
                    self.assertEqual(model.generate("sample").token_ids, (1, 2))
                    self.assertEqual(remote.calls, 1)
        self.assertEqual(calls, [b"\x05\x02", b"\x02abcd", b"\x06\x01\0\0" + bytes(4096), b"\x04"])

    @patch("ramo.expert_trial.trial")
    def test_cli_rejects_nonresident_or_invalid_stages(self, run):
        common = ["--model", "test", "--link", "test", "--cpu", "--gpu", "--share-weights", "--share-activations"]
        for options in (["--stage-layers", "5"], ["--stage-layers", "2", "--layer", "9"],
                        ["--stage-layers", "2", "--repetitions", "3"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(common + options)
        run.assert_not_called()
