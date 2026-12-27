"""Offline placement tests. No models, interfaces or provider processes."""

import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import Client, ProtocolError, RamoError, Terms
from ramo.placement import plan_stage


class StagePipe:
    """Issue a single grant and emulate only a probe, never a weight transfer."""

    def __init__(self):
        self.log = []
        self.row = None
        self.limit = None
        self.trust = self.unlimited = False
        self.after_probe = None
        self.headroom = 2048
        self.measurement = dict(link="data", selected=True, samples=21,
                                rttMs=1, p95Ms=2, mibPerSec=100)
        self.metrics = [dict(self.measurement, link="control", selected=False), self.measurement]

    def close(self):
        pass

    def exchange(self, q):
        self.log.append(q)
        op = q["op"]
        if op == "manual":
            self.row = dict(id="one", route="control", state="verify", fingerprint="a"*64,
                            workload=q["workload"], mib=q["mib"], seconds=q["seconds"],
                            adaptive=False, remaining=q["seconds"], used=0)
        elif op in ("confirm", "accept"):
            self.row.update(state="active", trusted=self.trust, unlimited=self.unlimited,
                            remaining=0 if self.unlimited else q["seconds"])
            if op == "confirm" and self.limit:
                self.row.update(state="offer", mib=self.limit, remaining=40)
        elif op == "probeStage":
            assert set(q) == {"seq", "id", "op"} and q["id"] == "one"
            self.row.update(route="data", metrics=self.metrics)
            if self.after_probe:
                self.after_probe()
        elif op == "close":
            self.row = None
        elif op not in ("snapshot", "configure"):
            raise AssertionError(op)
        h = self.headroom
        budget = dict(totalMiB=8192, availableMiB=1024+h, reserveMiB=1024,
                      lowMiB=h*4//10, recommendedMiB=h*7//10, maximumMiB=h)
        screen = dict(fingerprint="b"*64, connecting=False, budget=budget,
                      links=[dict(id="control", title="Example", address="192.0.2.1", enabled=True)],
                      outgoings=[copy.deepcopy(self.row)] if self.row else [])
        return dict(seq=q["seq"], screen=screen)


class StagePlacement(unittest.TestCase):
    def setUp(self):
        self.pipe = StagePipe()
        with patch("ramo.client.Pipe", return_value=self.pipe):
            self.client = Client()
        self.addCleanup(self.client.close)
        self.client.select(["control"])
        self.target = self.client.manual("control", "192.0.2.2", 1234)

    def lease(self, *, mib=1440, seconds=600, unlimited=False, accept=None, workload="stage"):
        terms = Terms(mib, seconds, workload, model=True, cpu=True, gpu=True, unlimited=unlimited)
        return self.client.request(self.target, terms, verify=lambda *_: True, accept=accept)

    def choose(self, lease, **options):
        plan = plan_stage(lease, **dict({"resident_layers": 8, "target_mib": 600}, **options))
        self.assertEqual(plan.remote, plan.layers > 0)
        self.assertEqual(plan.weight_bytes, plan.layers * 350_511_616)
        self.assertTrue(plan.reason)
        json.dumps(asdict(plan), allow_nan=False)
        return plan

    def probes(self):
        return sum(q["op"] == "probeStage" for q in self.pipe.log)

    def test_selected_connection_and_minimum_payload(self):
        lease = self.lease()
        choice = self.choose(lease, layer=3)
        self.assertEqual((choice.layer, choice.layers, choice.remaining_s), (3, 2, 600))
        self.assertEqual((choice.p95_ms, choice.mib_per_sec), (2, 100))
        frames = 1 + math.ceil(701_023_232 / 262144)
        self.assertAlmostEqual(choice.upload_s, 1 + 1.25 * (701_023_232 / 1048576 / 50 + frames * .002))
        self.assertEqual(lease.status()["used"], 0)
        self.assertEqual(self.probes(), 1)
        self.assertEqual(sum(q["op"] == "manual" for q in self.pipe.log), 1)
        self.assertNotIn("data", asdict(choice))

    def test_targets_and_resident_range(self):
        lease = self.lease()
        for target, n in [(1, 1), (334, 1), (335, 2), (669, 3), (1024, 4), (65536, 4)]:
            self.assertEqual(self.choose(lease, target_mib=target).layers, n)
        for kwargs, expected, why in [({"layer": 7}, 1, "resident"),
                                      ({"max_layers": 1}, 1, "selected layer"),
                                      ({"target_mib": 65536}, 4, "four-layer")]:
            p = self.choose(lease, **kwargs)
            self.assertEqual(p.layers, expected)
            self.assertIn(why, p.reason)

    def test_reduced_timed_offer_keeps_real_limit(self):
        self.pipe.limit = 448
        seen = []
        lease = self.lease(unlimited=True, accept=lambda old, new: seen.append(new) is None)
        self.assertEqual(seen, [lease.terms])
        self.assertFalse(lease.terms.unlimited)
        self.assertNotIn("unlimited", next(q for q in self.pipe.log if q["op"] == "accept"))
        plan = self.choose(lease)
        self.assertEqual(plan.layers, 1)
        self.assertIn("quota", plan.reason)

    def test_unlimited_with_short_fallback(self):
        self.pipe.trust = self.pipe.unlimited = True
        self.pipe.limit = 768
        seen = []
        lease = self.lease(seconds=2, unlimited=True, accept=lambda old, new: seen.append(new) is None)
        self.assertEqual(seen, [lease.terms])
        plan = self.choose(lease)
        self.assertTrue(lease.trusted and lease.terms.unlimited)
        self.assertIsNone(plan.remaining_s)
        self.assertEqual(plan.layers, 2)

    def test_unsolicited_unlimited_offer(self):
        self.pipe.limit = 448
        self.pipe.trust = self.pipe.unlimited = True
        with self.assertRaises(ProtocolError):
            self.lease(accept=lambda *_: self.fail("unsupported offer reached callback"))

    def test_automatic_target_and_live_budget(self):
        lease = self.lease()
        self.assertFalse(self.choose(lease, target_mib=0).remote)
        self.pipe.headroom = 0
        self.assertFalse(self.choose(lease).remote)
        self.assertEqual(self.probes(), 0)
        self.pipe.headroom = 500
        p = self.choose(lease, target_mib=0)
        self.assertEqual((p.target_mib, p.available_mib, p.reserve_mib, p.layers), (524, 1524, 1024, 2))
        self.pipe.after_probe = lambda: setattr(self.pipe, "headroom", 1024)
        self.assertFalse(self.choose(lease, target_mib=0).remote)

    def test_time_and_latency_limits(self):
        lease = self.lease()
        for options, n, reason in [({"max_upload_s": 17}, 1, "upload"),
                                   ({"max_upload_s": 1}, 0, "upload"),
                                   ({"max_rtt_ms": 1.99}, 0, "latency"),
                                   ({"max_rtt_ms": 2}, 2, "smallest")]:
            p = self.choose(lease, **options)
            self.assertEqual(p.layers, n)
            self.assertIn(reason, p.reason)
        self.pipe.measurement["mibPerSec"] = 1
        self.assertFalse(self.choose(lease).remote)
        self.pipe.measurement["mibPerSec"] = 100000
        self.assertGreater(self.choose(lease).upload_s, 1 + 1.25 * 668 / 128)

    def test_grant_clock_is_rechecked_after_probe(self):
        lease = self.lease()
        self.pipe.after_probe = lambda: self.pipe.row.update(remaining=50)
        choice = self.choose(lease)
        self.assertEqual(choice.layers, 1)
        self.assertIn("duration", choice.reason)
        self.pipe.after_probe = lambda: self.pipe.row.update(remaining=43)
        self.assertFalse(self.choose(lease).remote)
        self.pipe.row["remaining"] = 30
        self.assertFalse(self.choose(lease).remote)
        self.assertEqual(self.probes(), 2)

    def test_occupied_or_revoked(self):
        lease = self.lease()
        self.pipe.row["used"] = 1
        self.assertFalse(self.choose(lease).remote)
        self.assertEqual(self.probes(), 0)
        self.pipe.row["used"] = 0
        self.pipe.after_probe = lambda: setattr(self.pipe, "row", None)
        self.assertFalse(self.choose(lease).remote)
        self.assertEqual(self.client.refresh(), ())

    def test_other_workload_cannot_probe(self):
        lease = self.lease(workload="qwen")
        with self.assertRaises(RamoError):
            lease.probe()
        self.assertFalse(self.choose(lease).remote)
        self.assertEqual(self.probes(), 0)

    def test_reject_incomplete_or_ambiguous_measurements(self):
        lease = self.lease()
        self.pipe.measurement["samples"] = 3
        self.assertIn("samples", self.choose(lease).reason)
        self.pipe.measurement["samples"] = 21
        metric = self.pipe.measurement
        for metrics in [[], [metric, metric], [dict(metric, selected=False)], [dict(metric, link="other")],
                        [dict(metric, p95Ms=math.nan)], [dict(metric, samples=0)],
                        [dict(metric, mibPerSec=0)], [dict(metric, rttMs=4)]]:
            self.pipe.metrics = metrics
            with self.assertRaises(ProtocolError):
                lease.probe()
            self.assertFalse(self.choose(lease).remote)

    def test_invalid_inputs_before_probe(self):
        lease = self.lease()
        for field, value in (("resident_layers", 49), ("layer", 8), ("target_mib", True),
                             ("target_mib", 65537), ("max_layers", 5), ("max_layers", 0),
                             ("max_rtt_ms", math.inf), ("max_rtt_ms", 0), ("min_runtime_s", -1),
                             ("max_upload_s", False), ("max_upload_s", math.nan)):
            with self.assertRaises(ValueError):
                self.choose(lease, **{field: value})
        self.assertEqual(self.probes(), 0)


class SeveralProviders(unittest.TestCase):
    """Use actual Lease methods with in-memory snapshots for each grant."""

    def setUp(self):
        self._leases, self._rows, self.probed = {}, {}, []
        self.budget = dict(availableMiB=3000, reserveMiB=1024, maximumMiB=1976)
        self.on_probe = None

    def grant(self, mib, p95=1, speed=100):
        from ramo import Lease
        key = str(len(self._leases))
        terms = Terms(mib, 600, "stage", model=True, cpu=True, gpu=True)
        self._leases[key] = Lease(self, key, key, terms)
        self._rows[key] = dict(remaining=600, route=key, used=0, metrics=[
            dict(link=key, selected=True, samples=21, rttMs=p95, p95Ms=p95, mibPerSec=speed)])
        return self._leases[key]

    def _check(self):
        pass

    def refresh(self):
        return tuple(self._leases.values())

    def _send(self, op, **kwargs):
        self.assertEqual(op, "probeStage")
        self.assertEqual(set(kwargs), {"id"})
        self.probed.append(kwargs["id"])
        if self.on_probe:
            self.on_probe(kwargs["id"])
        return {}

    def choose(self, grants, target=600):
        from ramo.placement import choose_stage
        return choose_stage(grants, resident_layers=8, target_mib=target)

    def test_coverage_then_latency_then_upload_then_order(self):
        grants = [self.grant(448, 1), self.grant(768, 4), self.grant(768, 2, 60),
                  self.grant(1440, 2), self.grant(768, 2)]
        lease, plan = self.choose(grants)
        self.assertIs(lease, grants[3])
        self.assertEqual(plan.layers, 2)
        self.assertEqual(self.probed, list(self._leases))
        self.assertEqual(list(self.refresh()), grants)

    def test_partial_coverage_and_no_viable_route(self):
        grants = [self.grant(448), self.grant(768, 4)]
        lease, plan = self.choose(grants, 1024)
        self.assertIs(lease, grants[1])
        self.assertEqual(plan.layers, 2)
        self.assertIn("Partial", plan.reason)
        for row in self._rows.values():
            row["remaining"] = 1
        lease, plan = self.choose(grants)
        self.assertIsNone(lease)
        self.assertFalse(plan.remote)

    def test_recheck_winner_after_other_probes(self):
        grants = [self.grant(768), self.grant(768, 3), self.grant(768, 4)]

        def change(key):
            if key == "2":
                del self._leases["0"]
                self._rows["1"]["remaining"] = 50  # Only one layer still fits.

        self.on_probe = change
        lease, plan = self.choose(grants)
        self.assertIs(lease, grants[2])
        self.assertEqual(plan.layers, 2)
        self.assertEqual(self.probed, ["0", "1", "2"])
        self.assertIn("1", self._leases)

    def test_only_one_client_and_distinct_grants(self):
        grants = [self.grant(768) for _ in range(9)]
        other = SeveralProviders()
        other.setUp()
        for bad in ([], grants, [grants[0]]*2, [grants[1], other.grant(768)], [None]):
            with self.assertRaises(ValueError):
                self.choose(bad)
        self.assertEqual(self.probed, [])
        self.assertEqual(other.probed, [])
        self.assertIs(self.choose(grants[:8])[0], grants[0])
