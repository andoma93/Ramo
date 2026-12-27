"""Desktop presentation and scheduler checks with synthetic data."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import tkinter
except ImportError as exc:
    raise unittest.SkipTest("The desktop requires Python with Tk.") from exc

from ramo import Desktop, hardware_summary, memory_size, metric_rows, schedule_command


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


if __name__ == "__main__":
    unittest.main()
