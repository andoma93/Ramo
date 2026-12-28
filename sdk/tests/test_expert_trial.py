"""Offline checks for the paired MLX experiment. No checkpoint or link needed."""

import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import Generation, RamoError
from ramo.expert_trial import PROMPT, UNSEEN, compare, main


class PairTests(unittest.TestCase):
    def setUp(self):
        self.bank = SimpleNamespace(used=12, calls=0, sent_bytes=0, received_bytes=0,
                                    compute_ms=0, upload_ms=30, bytes_written=12)
        self.model = SimpleNamespace(load_ms=10, _run=self.place, generate=self.generate)
        self.placements = []
        self.inputs = []
        self.fault = ""

    def place(self, op, *, mode):
        self.assertEqual(op, "placement")
        self.placements.append(mode)

    def generate(self, prompt, *, max_tokens):
        mode = self.placements[-1]
        self.inputs.append(prompt)
        self.assertIn(prompt, (PROMPT, UNSEEN))
        ids = (2, 4) if prompt == PROMPT else (9, 8)
        if mode != "local" and self.fault == prompt:
            ids = (1, 0)
        if self.fault == "revoked":
            raise RamoError("Revoked")
        if (mode != "local" and self.fault != "missing") or self.fault == "leak":
            self.bank.calls += 1
            self.bank.sent_bytes += 10
            self.bank.received_bytes += 6
            self.bank.compute_ms += 1
        peak = 100 if mode == "release_control" else 112
        return Generation("private output", ids, 1, 8, 4, 20, peak)

    def run_pair(self, n=2):
        return compare(self.model, self.bank, (2, 4), limit=2, repetitions=n)

    def test_orders_release_input_and_sanitized_report(self):
        result = self.run_pair()
        self.assertEqual(self.placements, ["remote", "local", "remote", "remote", "local",
                                           "local", "remote", "release_control"])
        self.assertEqual(self.inputs[-3:], [UNSEEN, UNSEEN, PROMPT])
        self.assertEqual(result["mlx_peak_reduction_bytes"], 12)
        self.assertEqual(result["payload_per_output_token"], 8)
        self.assertEqual(result["local"]["calls"], 0)
        self.assertEqual(result["remote"]["calls"], 1)
        self.assertAlmostEqual(result["remote_start_ms"], 40 + result["first_remote"]["wall_ms"])
        for sensitive in (PROMPT, UNSEEN, "private output", "token_ids"):
            self.assertNotIn(sensitive, json.dumps(result, allow_nan=False))

    def test_invalid_routing_or_tokens_stop_comparison(self):
        for fault in ("missing", "leak", PROMPT, UNSEEN):
            with self.subTest(fault=fault):
                self.setUp()
                self.fault = fault
                with self.assertRaises(RamoError):
                    self.run_pair()
                self.assertNotIn("release_control", self.placements)

    def test_mismatch_reports_only_prefix_and_lengths(self):
        self.fault = PROMPT
        with self.assertRaisesRegex(RamoError, "after 0 matching tokens") as error:
            self.run_pair()
        self.assertNotIn(PROMPT, str(error.exception))
        self.assertNotIn("private output", str(error.exception))
        self.fault = ""
        with self.assertRaisesRegex(RamoError, "after 2 matching tokens .*expected 3, got 2"):
            compare(self.model, self.bank, (2, 4, 9), limit=3, repetitions=2)

    def test_no_retry_after_loss(self):
        self.fault = "revoked"
        with self.assertRaisesRegex(RamoError, "Revoked"):
            self.run_pair()
        self.assertEqual(self.placements, ["remote"])

    def test_balanced_pairs(self):
        for count in (1, 3, 21, True):
            with self.assertRaises(ValueError):
                self.run_pair(count)
        self.assertFalse(self.placements)

    @patch("ramo.expert_trial.trial")
    def test_benchmark_reuses_identity_and_prefers_trusted_duration(self, run):
        run.return_value = {}
        flags = ["--link", "test", "--model", "test", "--cpu", "--gpu", "--share-weights", "--share-activations"]
        for extra, expected in (([], True), (["--temporary", "--timed"], False)):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(flags + extra), 0)
            args = run.call_args.args[0]
            self.assertIs(args.persistent, expected)
            self.assertIs(args.unlimited, expected)

    @patch("ramo.expert_trial.LocalModel")
    @patch("ramo.expert_trial.Client", side_effect=RamoError("No matching agent"))
    def test_trial_uses_computer_identity_without_silent_retry(self, client, model):
        flags = ["--link", "test", "--model", "test", "--cpu", "--gpu", "--share-weights", "--share-activations"]
        for extra, stable in (([], True), (["--temporary"], False)):
            client.reset_mock()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(flags + extra), 1)
            client.assert_called_once_with(None, persistent=stable, reconnect=stable)
        model.assert_not_called()

    @patch("ramo.expert_trial.trial")
    def test_permissions_required_before_trial(self, run):
        flags = ["--cpu", "--gpu", "--share-weights", "--share-activations"]
        for missing in flags:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--link", "test", "--model", "test", *(f for f in flags if f != missing)])
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
