"""Offline desktop tests. No network, session manager, or real notifications."""

import io
import queue
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine
import guard


class ConsentTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(id="request", fingerprint="ab01" * 16, known=False, state="pending", mib=96, seconds=100)

    def test_fingerprint_uses_every_digit(self):
        text = engine.fingerprint(self.row["fingerprint"])
        self.assertEqual("".join(text.split()), "AB01" * 16)
        for value in ("A" * 63, "Z" * 64, "", None):
            with self.assertRaises(ValueError):
                engine.fingerprint(value)

    def test_new_identities_require_comparison_on_both_sides(self):
        for state, op in (("pending", "allow"), ("verify", "confirm")):
            row = dict(self.row, state=state)
            with self.assertRaises(ValueError):
                engine.decision(op, row, False, 64, 32, 90)
            self.assertEqual(engine.decision(op, row, True, 64, 32, 90)["op"], op)
            row["known"] = True
            self.assertEqual(engine.decision(op, row, False, 64, 32, 90)["op"], op)

    def test_compute_permissions_are_separate(self):
        row = dict(self.row, workload="moe", adaptive=True)
        for kwargs in ({}, {"cpu": True}, {"cpu": True, "model": True}, {"model": True, "adaptive": True}):
            with self.assertRaises(ValueError):
                engine.decision("allow", row, True, 128, 16, 50, **kwargs)
        consent = dict(model=True, cpu=True, adaptive=True)
        self.assertTrue(engine.decision("allow", row, True, 128, 16, 50, **consent)["adaptive"])
        for session in (row, dict(row, workload="blocks")):
            with self.assertRaises(ValueError):
                engine.decision("allow", session, True, 128, 15, 50, **consent)

    def test_offer_needs_the_correct_phase(self):
        with self.assertRaises(ValueError):
            engine.decision("accept", self.row, True, 64)
        self.row["state"] = "offer"
        self.assertEqual(engine.decision("accept", self.row, False, 64), {"op": "accept", "id": "request"})

    def test_reduced_terms_and_both_limits(self):
        self.assertEqual(engine.decision("allow", self.row, True, 64, "32", "60"),
                         dict(op="allow", id="request", mib=32, seconds=60))
        for limit, mib, seconds in [(64, 65, 60), (128, 97, 60), (64, 32, 101),
                                    (64, "1.5", 60), (64, -1, 60), (64, 0, 60), (64, 1, 0)]:
            with self.assertRaises(ValueError):
                engine.decision("allow", self.row, True, limit, mib, seconds)

    def test_full_trust_preserves_identity_and_cpu_checks(self):
        row = dict(self.row, route="wired", workload="moe", adaptive=True, requestedUnlimited=True)
        flags = dict(remember=True, trust=True, persistent=True, model=True, cpu=True, adaptive=True)
        for flag in ("remember", "persistent", "model", "cpu", "adaptive"):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                engine.decision("allow", row, True, 128, 32, 90, **dict(flags, **{flag: False}))
        with self.assertRaises(ValueError):
            engine.decision("allow", row, False, 128, 32, 90, **flags)
        with self.assertRaises(ValueError):
            engine.decision("confirm", dict(row, state="verify"), True, 128, **flags)
        cmd = engine.decision("allow", row, True, 128, 32, 90, **flags)
        self.assertEqual(cmd, dict(op="allow", id="request", mib=32, seconds=90, remember=True,
                                   trust=True, model=True, cpu=True, workload="moe", adaptive=True))

    def test_only_explicit_verified_ongoing_grants_set_remember(self):
        row = dict(self.row, route="wired")
        for checked, persistent, link in ((False, True, "wired"), (True, False, "wired"), (True, True, "")):
            with self.assertRaises(ValueError):
                engine.decision("allow", dict(row, route=link), checked, 64, 32, 90,
                                remember=True, persistent=persistent)
        default = engine.decision("allow", row, True, 64, 32, 90, persistent=True)
        self.assertNotIn("remember", default)
        cmd = engine.decision("allow", row, True, 64, 32, 90, remember=True, persistent=True)
        self.assertEqual(cmd, dict(default, remember=True))
        existing = dict(row, known=True, workload="moe", adaptive=True)
        cmd = engine.decision("allow", existing, False, 64, 32, 90, remember=True, persistent=True,
                              cpu=True, model=True, adaptive=True)
        self.assertEqual(cmd, dict(default, remember=True, workload="moe", adaptive=True, cpu=True, model=True))
        for op, state in (("confirm", "verify"), ("accept", "offer")):
            with self.assertRaises(ValueError):
                engine.decision(op, dict(row, state=state), True, 64, remember=True, persistent=True)

    def test_live_and_protocol_limits(self):
        row = dict(self.row, mib=99999, seconds=1000)
        self.assertEqual(engine.decision("allow", row, True, 65536, 65536, 600)["mib"], 65536)
        for limit, mib, seconds in [(0, 1, 60), (99999, 65537, 60), (64, 64, 601)]:
            with self.assertRaises(ValueError):
                engine.decision("allow", row, True, limit, mib, seconds)


class BudgetTests(unittest.TestCase):
    def test_thresholds_are_inclusive_and_follow_snapshot(self):
        budget = engine.Budget.read(dict(budget=dict(availableMiB=1512, totalMiB=4096, reserveMiB=512,
                                                     maximumMiB=1000, lowMiB=400, recommendedMiB=700)))
        self.assertEqual(budget.reserve, 512)
        for value, risk in [(1, "Low"), (400, "Low"), (401, "Moderate"), (700, "Moderate"),
                            (701, "High"), (1000, "High"), (1001, "Over")]:
            self.assertTrue(budget.risk(value).startswith(risk))

    def test_unknown_and_inconsistent_limits_disable_approval(self):
        blank = dict(maximumMiB=0, lowMiB=0, recommendedMiB=0, reserveMiB=512)
        for value in (None, {}, blank, dict(blank, maximumMiB=True), dict(blank, lowMiB=-1),
                      dict(blank, recommendedMiB=16), dict(blank, maximumMiB=16, reserveMiB=0)):
            budget = engine.Budget.read(dict(budget=value))
            self.assertEqual(budget.maximum, 0)
            self.assertEqual(budget.risk(1), "Unavailable")
        self.assertEqual(engine.Budget.read(dict(budget=dict(blank, maximumMiB=99999))).maximum, 65536)


class GuardTests(unittest.TestCase):
    def test_active_unlocked_local_session_required(self):
        for data, expected in [
            ("Active=yes\nLockedHint=no\nRemote=no", True),
            ("Active=yes\nLockedHint=yes\nRemote=no", False),
            ("Active=no\nLockedHint=no\nRemote=no", False),
            ("Active=yes\nLockedHint=no\nRemote=yes", False),
            ("Active=yes", False),
        ]:
            with patch.object(guard.subprocess, "run") as run:
                run.return_value.stdout = data
                self.assertEqual(guard.linux_unlocked(), expected)

    def test_lowest_ancestor_and_local_cgroup_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "self").mkdir()
            (root / "meminfo").write_text("MemAvailable: 8192 kB\n")
            self.assertEqual(guard.linux_available(root, root), 8192 * 1024)
            (root / "cgroup.controllers").touch()
            (root / "self/cgroup").write_text("0::/apps/ramo\n")
            group = root / "apps" / "ramo"
            group.mkdir(parents=True)
            (group / "memory.max").write_text("max")
            (group / "memory.high").write_text("6000")
            (group / "memory.current").write_text("2000")
            self.assertEqual(guard.linux_available(root, root), 4000)
            (group.parent / "memory.max").write_text("11000")
            (group.parent / "memory.current").write_text("10000")
            self.assertEqual(guard.linux_available(root, root), 1000)
            (group / "memory.current").write_text("6200")
            self.assertEqual(guard.linux_available(root, root), 0)

    def test_guard_rechecks_and_fails_closed(self):
        for platform, prefix in [("win32", "windows"), ("linux", "linux")]:
            with patch.object(sys, "platform", platform), patch.object(guard, "sleep_time", return_value=0) as sleep, \
                    patch.object(guard, prefix + "_available") as available, patch.object(guard, prefix + "_unlocked") as unlocked:
                g = guard.Guard()
                unlocked.return_value = True
                available.return_value = guard.MARGIN + 32 * guard.MIB
                self.assertFalse(g.check(32))
                self.assertTrue(g.check(33))
                self.assertIn("512 MiB", g.check(32, 512))
                available.return_value = (512 + 32) * guard.MIB
                self.assertFalse(g.check(32, 512))
                available.return_value = guard.MARGIN - 1
                self.assertTrue(g.check())
                available.return_value = guard.MARGIN
                unlocked.return_value = False
                self.assertTrue(g.check())
                unlocked.return_value = True
                sleep.return_value = 1
                self.assertTrue(g.check())
                self.assertFalse(g.check())
                g.last -= 6
                self.assertTrue(g.check())
                unlocked.side_effect = OSError
                self.assertTrue(g.check())


class TransportTests(unittest.TestCase):
    def test_child_round_trip_and_clean_eof(self):
        # Substitute a local echo process for the engine. A real agent is never launched.
        popen = engine.subprocess.Popen
        with patch.object(engine, "binaries", return_value=(Path(sys.executable), Path(sys.executable))), \
                patch.object(engine.subprocess, "Popen", side_effect=lambda _, **kw: popen(
                    [sys.executable, "-B", "-c",
                     "import sys; sys.stdout.buffer.write(sys.stdin.buffer.readline()); "
                     "sys.stdout.buffer.flush(); sys.stdin.buffer.read()"], **kw)):
            agent = engine.Agent()
        try:
            command = dict(op="manual", link="Réseau", address="192.0.2.1", port=1234)
            agent.send(command)
            self.assertEqual(agent.updates.get(timeout=5), command)
        finally:
            agent.close()
        self.assertEqual(agent.child.returncode, 0)
        with self.assertRaises(BrokenPipeError):
            agent.send(dict(op="reset"))

    def test_malformed_snapshot_fails_closed(self):
        for payload in (b"{}", b"[]\n", b"nope\n", b"\xff\n"):
            agent = object.__new__(engine.Agent)
            agent.child = type("Child", (), {"stdout": io.BytesIO(payload)})()
            agent.closed = threading.Event()
            agent.updates = queue.Queue()
            agent._read()
            self.assertTrue(agent.closed.is_set())
            self.assertTrue(agent.updates.empty())


if __name__ == "__main__":
    unittest.main()
