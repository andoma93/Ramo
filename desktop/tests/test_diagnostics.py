"""Desktop presentation and scheduler checks with synthetic data."""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import tkinter
except ImportError as exc:
    raise unittest.SkipTest("The desktop requires Python with Tk.") from exc

from ramo import Budget, Desktop, hardware_summary, memory_size, metric_rows, peer_row, permission_prompt, schedule_command


class DiscoveryTests(unittest.TestCase):
    def test_metadata_and_protocol_compatibility_are_separate(self):
        peer = dict(id="one", name="Ramo Demo", links=["demo"], compatible=True, available=True, protocolVersion="3")
        self.assertEqual(peer_row(peer), ("one", ("Ramo Demo", "—", "—", "v3 · Compatible", "demo")))
        updated = dict(peer, appVersion="0.22.0", os="macOS", osVersion="27.0")
        self.assertEqual(peer_row(updated)[1][1:3], ("0.22.0", "macOS 27.0"))
        other = dict(updated, protocolVersion="4", compatible=False)
        self.assertIn("v4 · Incompatible", peer_row(other)[1])
        self.assertIn("Offline", peer_row(dict(peer, available=False))[1])

    def test_stale_selection_cannot_start_an_incompatible_request(self):
        app = object.__new__(Desktop)
        app.peers = Mock()
        app.peers.selection.return_value = ("selected",)
        peer = dict(id="selected", compatible=True, available=True)
        app.peer_rows = [peer]
        self.assertIs(app.selected_peer(), peer)
        for change in (dict(compatible=False), dict(compatible=None), dict(available=False), dict(id="other")):
            app.peer_rows = [dict(peer, **change)]
            self.assertIsNone(app.selected_peer())

    def test_restore_runs_once_only_on_an_unlocked_safe_start(self):
        for reason in ("", "Locked"):
            app = object.__new__(Desktop)
            app.poll, app.watch, app.agent, app.guard = Mock(), Mock(), Mock(), Mock()
            app.ended, app.blocked, app.awaiting, app.config_id = False, "", "", 0
            app.update_settings, app.refresh_cluster, app.clear_selection = Mock(), Mock(), Mock()
            app.summary, app.show_notice = Mock(), Mock()
            app.guard.check.return_value = reason
            app.start()
            app.agent.send.assert_called_once_with(dict(op="reset", configID=1) if reason else dict(op="restore"))
            app.guard.check.assert_called_once_with()
            app.poll.assert_called_once_with()
            app.watch.assert_called_once_with()


class DiagnosticsTests(unittest.TestCase):
    def test_missing_hardware_and_private_fields(self):
        self.assertIn("unavailable", hardware_summary(None))
        self.assertEqual(memory_size(0), "unknown")
        self.assertEqual(memory_size(512), "512 MiB")
        self.assertEqual(memory_size(1536), "1.5 GiB")
        profile = dict(os="windows", arch="amd64", threads=8, totalMiB=8192,
                       cpu="Local CPU", gpu="Local GPU", availableMiB=512)
        text = hardware_summary(profile)
        self.assertIn("Windows amd64", text)
        self.assertIn("8 threads", text)
        self.assertIn("8 GiB", text)
        self.assertNotIn("Local", text)
        self.assertNotIn("512", text)

    def test_routes_display_all_samples_and_selection(self):
        routes = [dict(link="first", selected=False, rttMs=0.25, p95Ms=1.5, samples=21, mibPerSec=50),
                  dict(link="second", selected=True, rttMs=0.15, p95Ms=1.0, samples=3, mibPerSec=45)]
        self.assertEqual(metric_rows(routes), [
            ("first", ("first", "—", 21, "0.25", "1.50", "1.25", "50.0")),
            ("second", ("second", "Yes", 3, "0.15", "1.00", "0.85", "45.0")),
        ])


class SchedulerTests(unittest.TestCase):
    def test_goals_use_current_grant_permissions(self):
        for goal in ("Speed", "Capacity", "Throughput"):
            for adaptive in (False, True):
                session = dict(state="active", workload="moe", id="selected", adaptive=adaptive)
                self.assertEqual(schedule_command(session, goal), dict(
                    op="schedule", id="selected", goal=goal.lower(), workload="moe",
                    cpu=True, model=True, adaptive=adaptive,
                ))

    def test_invalid_operation_cannot_start(self):
        active = dict(state="active", workload="moe", id="selected", adaptive=False)
        for session in (None, dict(active, state="verify"), dict(active, state="testing"),
                        dict(active, workload="blocks"), dict(active, adaptive=None)):
            with self.assertRaises(ValueError):
                schedule_command(session, "Speed")
        with self.assertRaises(ValueError):
            schedule_command(active, "Unknown")

    def test_selection_change_suppresses_stale_action(self):
        app = object.__new__(Desktop)
        app.selected_provider = lambda: dict(state="active", workload="moe", id="new", adaptive=True)
        app.send = self.fail
        with self.assertRaises(ValueError):
            app.schedule("old", "Speed")


class PermissionTests(unittest.TestCase):
    def setUp(self):
        self.pending = dict(id="one", fingerprint="bc01" * 16, route="wired", known=False,
                            state="pending", mib=256, seconds=100, workload="moe", adaptive=True)
        self.command = dict(op="allow", id="one", remember=True, mib=128, seconds=60,
                            model=True, cpu=True, workload="moe", adaptive=True)
        self.app = object.__new__(Desktop)
        self.app.state = dict(persistent=True, limit=256, incoming=self.pending)
        self.app.budget = Budget(256, 512, 102, 179)
        self.app.blocked = ""
        self.app.access_error = ""
        self.sent = []
        self.app.send = lambda cmd, grant: self.sent.append((cmd, grant))

    def test_explicit_scope_uses_approved_terms(self):
        summary = permission_prompt(self.pending, self.command)
        self.assertIn("BC01" * 16, "".join(summary.split()))
        for field in ("wired", "128 MiB", "60 s", "CPU", "adaptive on", "Revoke access"):
            self.assertIn(field, summary)
        self.app.approve(self.pending, self.command)
        self.assertEqual(self.sent, [(self.command, 128)])

    def test_full_trust_explains_future_scope_and_current_duration(self):
        cmd = dict(self.command, trust=True)
        prompt = permission_prompt(dict(self.pending, requestedUnlimited=True), cmd)
        for text in ("BC01" * 16, "128 MiB", "No time limit", "RAM", "CPU", "adaptive",
                     "every link", "survives restarts", "Revoke access", "Offer memory"):
            self.assertIn("".join(text.split()), "".join(prompt.split()))
        self.assertNotIn("60 s", prompt)
        self.assertIn("60 s", permission_prompt(self.pending, cmd))
        self.assertIn("separate from the desktop app", permission_prompt(dict(self.pending, caller="sdk"), cmd))

    def test_promotion_rechecks_selection_and_saved_permission_after_prompt(self):
        key = self.pending["fingerprint"]
        app = self.app
        app.awaiting, app.ended = "", False
        app.root, app.known, app.send = Mock(), Mock(), Mock()
        app.known.selection.return_value = (key,)
        app.known_rows = [dict(fingerprint=key, blocked=False)]
        for condition, value in (("blocked", "Locked"), ("ended", True), ("access_error", "Failed"),
                                 ("awaiting", "reset")):
            with patch.object(app, condition, value):
                self.assertFalse(app.can_trust(key))
        with patch.dict(app.state, persistent=False):
            self.assertFalse(app.can_trust(key))
        for change in (dict(blocked=True), dict(access=dict(trusted=False))):
            app.known_rows = [dict(fingerprint=key, blocked=False)]

            def change_during_dialog(*args, **kwargs):
                app.known_rows[0].update(change)
                return True

            with patch("ramo.messagebox.askyesno", change_during_dialog), self.assertRaises(ValueError):
                app.change_device("trust")
        app.known.selection.side_effect = [(key,), ("cd01" * 16,)]
        with patch("ramo.messagebox.askyesno", return_value=True), self.assertRaises(ValueError):
            app.change_device("trust")
        app.send.assert_not_called()

    def test_stale_dialog_never_authorizes_a_changed_request(self):
        for change in (dict(id="new"), dict(route="radio"), dict(fingerprint="ab01" * 16),
                       dict(state="active"), dict(seconds=50), dict(workload="blocks"), dict(adaptive=False),
                       dict(requestedUnlimited=True), dict(unlimited=True), dict(trusted=True), dict(caller="temporary")):
            self.app.state["incoming"] = dict(self.pending, **change)
            with self.assertRaises(ValueError):
                self.app.approve(self.pending, self.command)
        self.assertFalse(self.sent)

    def test_changed_budget_or_identity_blocks_pending_approval(self):
        for limit, persistent, maximum in ((64, True, 256), (256, False, 256), (256, True, 127), (256, True, 0)):
            self.app.state.update(limit=limit, persistent=persistent)
            self.app.budget = Budget(maximum)
            with self.assertRaises(ValueError):
                self.app.approve(self.pending, self.command)
        self.assertFalse(self.sent)

    def test_suspended_saved_decisions_prevent_new_ongoing_permissions(self):
        self.app.access_error = "Could not save."
        with self.assertRaises(ValueError):
            self.app.approve(self.pending, self.command)
        self.assertFalse(self.sent)
        self.app.approve(self.pending, dict(self.command, remember=False))
        self.assertEqual(len(self.sent), 1)


if __name__ == "__main__":
    unittest.main()
