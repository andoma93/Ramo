"""Use the real SDK over a simulated local agent. No sockets or identity store."""

import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ramo import CHUNK, MIB
from ramo import peer_trial
from test_sdk import Fake, LOCAL, PINS


class Terminal(io.StringIO):
    def isatty(self):
        return True


class SimulatedAgent(Fake):
    def __init__(self):
        super().__init__(stable=True)
        self.main_grants = self.reads = 0
        self.restart = None
        self.final_reason = "The other peer declined or stopped sharing."
        self.interrupt = True

    def exchange(self, q):
        op, key = q["op"], q.get("id")
        if op == "confirm" and self.rows[key]["fingerprint"] == PINS[0]:
            self.main_grants += 1
            if self.main_grants == 3:
                self.restart = key
            if self.main_grants == 4 and self.final_reason:
                self.denied.add(PINS[0])
        elif op == "read" and key == self.restart:
            self.reads += 1
            if self.interrupt and self.reads == peer_trial.SIZE // CHUNK + 4:
                self.fail_read = key
        reply = super().exchange(q)
        screen = reply["screen"]
        for k, why in screen["ended"].items():
            if why == "Declined by owner.":
                screen["ended"][k] = self.final_reason
        return reply


class PeerTrialTests(unittest.TestCase):
    def setUp(self):
        self.fake = SimulatedAgent()
        self.input, self.output, self.errors = Terminal(), Terminal(), Terminal()
        self.agent = self.enter_patch(patch("ramo.client.Pipe", return_value=self.fake))
        self.enter_patch(patch("ramo.client.time.sleep"))
        for stream, terminal in (("stdin", self.input), ("stdout", self.output), ("stderr", self.errors)):
            self.enter_patch(patch.object(sys, stream, terminal))
        self.enter_patch(patch.object(peer_trial, "SIZE", 2 * CHUNK))
        self.enter_patch(patch.object(Path, "exists", return_value=False))
        self.report = io.StringIO()
        self.report.close = lambda: None
        self.open_file = self.enter_patch(patch.object(Path, "open", return_value=self.report))
        self.answers = [1, 1, 1, 1]
        self.deny = ""
        self.checked = 0
        self.enter_patch(patch("builtins.input", side_effect=self.answer))

    def enter_patch(self, mock):
        value = mock.start()
        self.addCleanup(mock.stop)
        return value

    def answer(self, question):
        if self.deny and self.deny in question:
            return "no"
        if question.startswith("Choose a number"):
            return str(self.answers.pop(0))
        if question.startswith("Current numeric"):
            return "192.0.2." + str(self.answers.pop(0))
        if question.startswith("Current provider port"):
            return "1234"
        if "all 64" in question:
            self.checked += 1
        self.assertIn("[yes/no]", question)
        return "yes"

    def trial(self, *args):
        return peer_trial.main(["--link", "test", "--report", "trial.json", *args])

    def test_complete_discovery_trial_and_redacted_report(self):
        with patch.object(peer_trial, "SIZE", 4 * MIB):
            self.assertEqual(self.trial(), 0, self.errors.getvalue())
        self.agent.assert_called_once_with(None, persistent=True)
        self.assertEqual(self.checked, 4)
        self.assertTrue(self.fake.closed)
        self.assertFalse(self.fake.rows)
        self.assertFalse(any(q["op"] in ("allow", "revokeAccess", "accept") for q in self.fake.log))
        self.open_file.assert_called_once_with("x", encoding="utf-8")
        raw = self.report.getvalue()
        report = json.loads(raw)
        for secret in (LOCAL, PINS[0], "192.0.2", "Peer 1", "test", "fingerprint", "address", "link"):
            self.assertNotIn(secret, raw)
        self.assertEqual(report["requesterBudgetMiB"]["reserveMiB"], 2048)
        self.assertEqual([m["stage"] for m in report["measurements"]], ["once", "save", "restart"])
        for row in report["measurements"]:
            self.assertEqual(row["verifiedBytes"], 4 * MIB)
            self.assertEqual(row["routes"][0]["p95Ms"], 2.0)
        self.assertEqual(report["interruption"]["verifiedReadBytes"], 3 * CHUNK)
        self.assertTrue(report["interruption"]["staleReadRejected"])
        self.assertIn("pendingDeclined", report["operatorConfirmed"])
        self.assertTrue(report["peerClosedFinalRequest"])

    def test_persistent_manual_with_survivor(self):
        self.answers = [1, 1, 2, 1, 1]
        self.assertEqual(self.trial("--persistent", "--manual", "--survivor"), 0, self.errors.getvalue())
        self.agent.assert_called_once_with(None, persistent=True)
        self.assertEqual(self.checked, 5)
        self.assertFalse(any(q.get("browse") for q in self.fake.log))
        self.assertEqual(json.loads(self.report.getvalue())["survivingReadVerifiedBytes"], 2 * CHUNK)
        self.assertFalse(self.fake.rows)

    def test_no_persistence_without_confirmation(self):
        self.deny = "OS credential store"
        self.assertEqual(self.trial("--persistent"), 1)
        self.agent.assert_not_called()
        self.open_file.assert_not_called()

    def test_scope_trial_preserves_existing_computer_trust(self):
        self.fake.trust = True
        self.assertEqual(self.trial(), 1)
        self.assertIn("already trusts this computer", self.errors.getvalue())
        self.assertFalse(any(q["op"] in ("allocate", "revokeAccess") for q in self.fake.log))
        self.assertFalse(self.fake.rows)
        self.open_file.assert_not_called()

    def test_interactive_terminal_required(self):
        self.input.isatty = lambda: False
        self.assertEqual(self.trial(), 2)
        self.agent.assert_not_called()

    def test_unverified_request_never_confirmed(self):
        self.deny = "all 64"
        self.assertEqual(self.trial(), 1)
        self.assertEqual(self.fake.main_grants, 0)
        self.open_file.assert_not_called()

    def test_restarted_identity_must_match(self):
        self.answers = [1, 1, 2]
        self.assertEqual(self.trial(), 1)
        self.assertEqual(self.fake.main_grants, 2)
        self.assertEqual(sum(q["op"] == "confirm" for q in self.fake.log), 2)
        self.open_file.assert_not_called()

    def test_second_provider_must_be_distinct(self):
        self.assertEqual(self.trial("--survivor"), 1)
        self.assertEqual(self.fake.main_grants, 2)
        self.open_file.assert_not_called()

    def test_missing_revocation_fails(self):
        self.fake.interrupt = False
        self.assertEqual(self.trial(), 1)
        self.assertEqual(self.fake.main_grants, 3)
        self.open_file.assert_not_called()

    def test_reduction_is_never_silently_accepted(self):
        self.fake.offers[PINS[0]] = (1, 120)
        self.assertEqual(self.trial(), 1)
        self.assertFalse(any(q["op"] in ("accept", "allocate") for q in self.fake.log))
        self.open_file.assert_not_called()

    def test_interruption_needs_independent_operator_confirmation(self):
        self.deny = "rule disappeared"
        self.assertEqual(self.trial(), 1)
        self.assertEqual(self.fake.main_grants, 3)
        self.open_file.assert_not_called()

    def test_busy_or_unreachable_is_not_a_decline(self):
        self.fake.final_reason = "Peer busy. Try again later."
        self.assertEqual(self.trial(), 1)
        self.open_file.assert_not_called()

    def test_unexpected_final_grant_is_closed_without_allocating(self):
        self.fake.final_reason = None
        self.assertEqual(self.trial(), 1)
        self.assertEqual(self.fake.main_grants, 4)
        self.assertFalse(self.fake.rows)
        self.assertEqual(sum(q["op"] == "allocate" for q in self.fake.log), 3)
        self.open_file.assert_not_called()


if __name__ == "__main__":
    unittest.main()
