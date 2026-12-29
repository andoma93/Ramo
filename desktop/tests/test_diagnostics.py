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

from ramo import (Budget, Desktop, hardware_summary, memory_size, metric_rows, offer_action,
                  peer_row, permission_prompt, schedule_command)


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


class OfferTests(unittest.TestCase):
    def setUp(self):
        app = self.app = object.__new__(Desktop)
        app.state = dict(browse=True, offer=False, limit=768, persistent=True, fingerprint="1234" * 16,
                         links=[dict(id="wired", enabled=True, address="192.0.2.1"),
                                dict(id="wifi", enabled=False, auto=True)])
        app.ended, app.blocked, app.awaiting, app.access_error = False, "", "", ""
        app.root, app.send, app.tabs = Mock(), Mock(), Mock()
        app.budget = Budget(maximum=3072, reserve=1024, low=1228, recommended=2150)
        app.checked = {"wired"}
        for name in ("browse", "offer", "limit"):
            variable = Mock()
            variable.get.return_value = str(app.state[name]) if name == "limit" else app.state[name]
            setattr(app, name, variable)

    def test_only_applied_links_and_limit_are_offered(self):
        app = self.app
        with patch("ramo.messagebox.askyesno", return_value=False) as prompt:
            app.quick_offer()
            app.send.assert_not_called()
            self.assertIn("768 MiB", prompt.call_args.args[1])
            self.assertIn("wired", prompt.call_args.args[1])
            self.assertNotIn("wifi", prompt.call_args.args[1])
            self.assertEqual(prompt.call_args.kwargs["default"], "no")
        with patch("ramo.messagebox.askyesno", return_value=True):
            app.quick_offer()
            app.send.assert_called_once_with(dict(op="configure", browse=True, offer=True, limit=768,
                                                  saveSettings=True, links=["wired"]))

    def test_network_change_during_confirmation_aborts(self):
        app = self.app

        def changed(*args, **kwargs):
            link = dict(app.state["links"][0], address="192.0.2.2")
            app.state = dict(app.state, links=[link, app.state["links"][1]])
            return True

        with patch("ramo.messagebox.askyesno", side_effect=changed), self.assertRaises(ValueError):
            app.quick_offer()
        app.send.assert_not_called()

    def test_offer_never_enables_a_disabled_link_or_submits_draft(self):
        app = self.app
        app.limit.get.return_value = "1234"
        with patch("ramo.messagebox.askyesno") as prompt, self.assertRaises(ValueError):
            app.quick_offer()
        prompt.assert_not_called()
        app.state["links"][0]["enabled"] = False
        self.assertIsNone(offer_action(app.state))
        app.quick_offer()
        app.tabs.select.assert_called_with(4)
        app.send.assert_not_called()

    def test_can_stop_when_budget_or_saved_access_is_unavailable(self):
        app = self.app
        app.budget = Budget()
        app.access_error = "Permissions suspended"
        with patch("ramo.messagebox.askyesno", return_value=True):
            with self.assertRaises(ValueError):
                app.quick_offer()
            app.state["offer"] = app.offer.get.return_value = True
            app.quick_offer()
            app.send.assert_called_once_with(dict(op="configure", browse=True, offer=False, limit=768,
                                                  saveSettings=True, links=["wired"]))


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
        sdk = permission_prompt(dict(self.pending, caller="sdk"), cmd)
        self.assertIn("An SDK tool sent this request", sdk)
        self.assertIn("Older tools may use a different fingerprint", sdk)
        self.assertIn("Trust covers the app and any SDK tools using this fingerprint", prompt)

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


class SDKAccessTests(unittest.TestCase):
    def setUp(self):
        self.app = app = object.__new__(Desktop)
        app.root, app.guard, app.agent = Mock(), Mock(), Mock()
        app.root.focus_displayof.return_value.winfo_toplevel.return_value = app.root
        app.guard.check.return_value = ""
        app.state = dict(persistent=True, sdkEnabled=False, fingerprint="DF34" * 16)
        app.ended, app.blocked, app.awaiting = False, "", ""

    def test_enable_requires_explicit_owner_consent(self):
        app = self.app
        with patch("ramo.messagebox.askyesno", return_value=False) as prompt:
            app.change_sdk()
            app.agent.send.assert_not_called()
            self.assertEqual(prompt.call_args.kwargs["default"], tkinter.messagebox.NO)
            self.assertIs(prompt.call_args.kwargs["parent"], app.root)
            message = prompt.call_args.args[1]
            self.assertIn(app.state["fingerprint"], "".join(message.split()))
            for scope in ("OS account", "paired devices", "automatically", "cannot join desktop sessions",
                          "Browse nearby", "survives restarts", "keeps peer trust"):
                self.assertIn(scope, message)
            prompt.return_value = True
            app.change_sdk()
            app.agent.send.assert_called_once_with(dict(op="setSDK", fingerprint="DF34" * 16, sdkEnabled=True))
            self.assertFalse(app.state["sdkEnabled"])  # Only an agent snapshot can change status.

    def test_unavailable_or_stale_approval_does_not_authorize_tools(self):
        app = self.app
        for field in ("persistent", "sdkEnabled"):
            with patch.dict(app.state):
                del app.state[field]
                self.assertFalse(app.can_change_sdk())
        for value in (None, 1, 0, "false"):
            with patch.dict(app.state, sdkEnabled=value):
                self.assertFalse(app.can_change_sdk())
        for change in (dict(persistent=False), dict(accessError="Paused"), dict(retryAccess=True),
                       dict(sdkEnabled=True), dict(fingerprint="AE12" * 16)):
            def change_during_confirmation(*_, **kwargs):
                app.state.update(change)
                return True

            with patch.dict(app.state), patch("ramo.messagebox.askyesno", change_during_confirmation):
                with self.assertRaises(ValueError):
                    app.change_sdk()
        app.agent.send.assert_not_called()

    def test_activation_requires_main_window_foreground_before_and_after_confirmation(self):
        app = self.app
        for focus in (None, Mock()):
            with patch.object(app.root, "focus_displayof", return_value=focus):
                with patch("ramo.messagebox.askyesno") as prompt, self.assertRaises(ValueError):
                    app.change_sdk()
                prompt.assert_not_called()
        app.root.focus_displayof.side_effect = [app.root.focus_displayof.return_value, None]
        with patch("ramo.messagebox.askyesno", return_value=True), self.assertRaises(ValueError):
            app.change_sdk()
        app.agent.send.assert_not_called()

    def test_disable_stays_available_while_permissions_suspended(self):
        app = self.app
        app.state.update(sdkEnabled=True, accessError="Paused", retryAccess=True)
        app.blocked = "Reset"
        with patch("ramo.messagebox.askyesno") as prompt:
            app.change_sdk()
            prompt.assert_not_called()
        app.agent.send.assert_called_once_with(dict(op="setSDK", fingerprint="DF34" * 16, sdkEnabled=False))
        app.guard.check.assert_not_called()


class BenchmarkTests(unittest.TestCase):
    def test_selected_count_only_applies_to_the_active_cpu_session(self):
        app = object.__new__(Desktop)
        app.selected_provider, app.send = Mock(), Mock()
        app.repetitions = {"one": Mock()}
        session = dict(id="one", workload="moe", state="active")
        app.selected_provider.return_value = session
        for value in ("0", "21", "1.5"):
            app.repetitions["one"].get.return_value = value
            with self.assertRaises(ValueError):
                app.run_test("one")
        for change in (dict(id="other"), dict(state="testing")):
            app.selected_provider.return_value = dict(session, **change)
            with self.assertRaises(ValueError):
                app.run_test("one")
        app.send.assert_not_called()
        app.selected_provider.return_value = session
        for count in (1, 10, 20):
            app.repetitions["one"].get.return_value = str(count)
            app.run_test("one")
            app.send.assert_called_with(dict(op="test", id="one", repetitions=count))
        app.selected_provider.return_value = dict(session, workload="")
        app.run_test("one")
        app.send.assert_called_with(dict(op="test", id="one"))


if __name__ == "__main__":
    unittest.main()
