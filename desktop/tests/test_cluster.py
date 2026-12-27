"""Offline tests for the read-only dashboard. No Tk or worker process required."""

import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cluster import MIB, host_meter, measured_route, overview


def grant(key, **overrides):
    session = dict(id=key, state="active", fingerprint="ab01" * 16, workload="",
                   mib=128, used=8 * MIB, route="wired")
    session.update(overrides)
    return session


class ClusterTests(unittest.TestCase):
    def test_idle_ignores_discovery_and_inactive_grants(self):
        state = dict(connecting=True, peers=[dict(available=True)], incoming=grant("one", state="pending"),
                     outgoings=[grant(phase, state=phase) for phase in ("verify", "waiting", "offer")])
        view = overview(state)
        for value in ("0 active grants", "0 peers", "4 in review", "Connecting"):
            self.assertIn(value, view.connections)
        self.assertEqual(view.rows, ())
        self.assertEqual(view.meters[0].value, "Unknown")
        for meter in view.meters[1:]:
            self.assertEqual(meter.value, "0 MiB granted")
            self.assertIsNone(meter.percent)
        self.assertEqual(overview({"outgoings": None}), overview({}))

    def test_counts_bidirectional_identity_once_and_preserves_provider_numbers(self):
        outgoing = grant("same", state="testing", workload="blocks")
        state = dict(outgoing=outgoing, outgoings=[grant("first", state="verify"), outgoing],
                     incoming=grant("same", fingerprint="AB01" * 16, used=32 * MIB, workerRSSBytes=50 * MIB))
        before = deepcopy(state)
        view = overview(state)
        self.assertEqual(state, before)
        self.assertEqual(view.connections, "2 active grants   ·   1 peer   ·   1 in review")
        self.assertEqual([key for key, _ in view.rows], ["out-same", "in-same"])
        self.assertEqual(view.rows[0][1][:4], ("Borrow #2", "AB01AB01AB", "SDK storage", "Testing"))
        self.assertEqual(view.rows[1][1][0], "Sharing")
        self.assertEqual(view.meters[1].percent, 6.25)
        self.assertEqual(view.meters[2].percent, 25)
        self.assertIn("50 MiB", view.compute)
        self.assertIn("SDK storage  1", view.workloads)
        self.assertIn("RAM test  1", view.workloads)

    def test_storage_is_weighted_by_granted_bytes_and_excludes_compute(self):
        sessions = [grant("a", mib=16, used=16 * MIB), grant("b", mib=48, used=0, workload="blocks"),
                    grant("cpu", mib=16, workload="moe", fingerprint="cd01" * 16, workerRSSBytes=18 * MIB)]
        view = overview(dict(outgoings=sessions))
        self.assertIn("2 peers", view.connections)
        self.assertIn("Mini MoE CPU  1", view.workloads)
        self.assertEqual(view.meters[1].percent, 25)
        self.assertEqual(view.meters[1].value, "16 MiB allocated")
        self.assertEqual(view.rows[2][1][4:6], (16, "—"))
        self.assertNotIn("18 MiB", view.compute)
        self.assertEqual(overview(dict(outgoing=sessions[1])).meters[1].percent, 0)
        self.assertIn("<0.01 MiB", overview(dict(outgoing=grant("tiny", used=1))).meters[1].value)

    def test_local_hardware_and_utilization_are_distinct(self):
        state = dict(hardware=dict(threads=12, totalMiB=8192, availableMiB=2048, gpu="Display label"),
                     outgoing=grant("a", hardware=dict(totalMiB=32768, availableMiB=4096, gpu="Remote label")))
        view = overview(state)
        self.assertEqual(view.meters[0].percent, 75)
        self.assertEqual(view.meters[0].note, "2 GiB of 8 GiB available")
        for text in ("Display label", "Logical threads 12", "GPU execution disabled", "utilization unavailable"):
            self.assertIn(text, view.compute)
        self.assertNotIn("Remote label", view.compute)
        for available in (0, -1, None, 4097, True):
            self.assertIsNone(host_meter(dict(totalMiB=4096, availableMiB=available)).percent)
        self.assertEqual(host_meter(dict(totalMiB=1024, availableMiB=1024)).percent, 0)

    def test_route_requires_selected_current_measurement(self):
        reading = dict(link="wired", selected=True, samples=21, rttMs=.47, mibPerSec=512.25)
        for invalid in (dict(link="old"), dict(selected=False), dict(samples=0), dict(rttMs=0, mibPerSec=0)):
            self.assertEqual(measured_route(grant("a", metrics=[dict(reading, **invalid)])),
                             ("wired", "—", "—"))
        self.assertEqual(measured_route(grant("b", metrics=[dict(reading, link="other"), reading])),
                         ("wired", "0.47", "512.2"))
        self.assertEqual(measured_route(grant("c", metrics=[dict(reading, rttMs=.001, mibPerSec=None)])),
                         ("wired", "<0.01", "—"))
        self.assertEqual(measured_route({}), ("—", "—", "—"))


if __name__ == "__main__":
    unittest.main()
