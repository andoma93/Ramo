"""Offline capacity checks with one grant. No model, probe or data channel."""

from dataclasses import asdict
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import Lease, Terms
from ramo.client import MIB
from ramo.placement import plan_independent


class Session:
    """Only snapshots may be read. The requester has no provider budget."""

    def __init__(self, mib=384, total=16384, *, unlimited=True, workload="qwen"):
        terms = Terms(mib, 600, workload, model=workload != "blocks", cpu=workload != "blocks",
                      gpu=workload in ("qwen", "stage"), unlimited=unlimited)
        key = "private-session"
        self.lease = Lease(self, key, "private-pin", terms, trusted=unlimited)
        self._leases = {key: self.lease}
        self.row = dict(remaining=0 if unlimited else 600, used=0, route="private-link",
                        hardware=dict(totalMiB=total, arch="arm64", os="darwin"))
        self._rows = {key: self.row}
        self.refreshes = 0
        self.revoke_at = None

    def _check(self):
        pass

    def refresh(self):
        self.refreshes += 1
        if self.refreshes == self.revoke_at:
            self._leases.clear()
        return tuple(self._leases.values())


class IndependentPlacementTests(unittest.TestCase):
    def plan(self, session, **options):
        plan = plan_independent(session.lease, **options)
        self.assertFalse(plan.supported)
        self.assertFalse(plan.remote)
        self.assertIn("local", plan.reason)
        self.assertIn("standalone", plan.blockers[-1])
        self.assertNotIn("private-", json.dumps(asdict(plan), allow_nan=False))
        return plan

    def test_one_bank_is_far_below_the_full_checkpoint_floor(self):
        session = Session()
        plan = self.plan(session)
        self.assertEqual(plan.weight_bytes, 17_174_622_208)
        self.assertEqual(plan.kv_bytes, 192 * MIB)
        self.assertEqual(plan.required_mib, 16571)
        self.assertIsNone(plan.workspace_bytes)
        self.assertEqual((plan.grant_mib, plan.free_grant_mib), (384, 384))
        self.assertEqual(plan.provider_total_mib, 16384)
        self.assertIsNone(plan.provider_budget_mib)
        self.assertFalse(plan.capacity_ok)
        self.assertIn("16571 MiB", plan.reason)
        self.assertIn("384 MiB", plan.reason)
        self.assertEqual(session.row["used"], 0)
        session.row["used"] = 324 * MIB
        self.assertEqual(self.plan(session).free_grant_mib, 60)

    def test_kv_allocation_and_aggregate_rounding(self):
        session = Session(16571, 32768)
        for context, mib in ((32, 24), (256, 24), (257, 48), (8192, 768)):
            self.assertEqual(self.plan(session, context=context).kv_bytes, mib * MIB)
        exact = self.plan(session, workspace_bytes=4096, provider_budget_mib=16571)
        self.assertTrue(exact.capacity_ok)
        self.assertEqual(exact.required_mib, 16571)
        self.assertEqual(len(exact.blockers), 1)
        over = self.plan(session, workspace_bytes=4096, cache_bytes=1, provider_budget_mib=16571)
        self.assertFalse(over.capacity_ok)
        self.assertEqual(over.required_mib, 16572)
        self.assertIn("provider budget", over.blockers[1])

    def test_grant_size_and_profile_are_not_free_memory(self):
        session = Session(24576, 32768)
        session.row["hardware"]["availableMiB"] = 32768
        plan = self.plan(session, workspace_bytes=MIB)
        self.assertFalse(plan.capacity_ok)
        self.assertIsNone(plan.provider_budget_mib)
        self.assertIn("budget", plan.reason)
        self.assertFalse(self.plan(session, provider_budget_mib=20000).capacity_ok)
        self.assertFalse(self.plan(session, workspace_bytes=MIB, provider_budget_mib=0).capacity_ok)
        self.assertFalse(self.plan(session, workspace_bytes=MIB, provider_budget_mib=33792).capacity_ok)
        del session.row["hardware"]
        self.assertIsNone(self.plan(session).provider_total_mib)

    def test_no_existing_workload_can_run_an_independent_request(self):
        for workload in ("blocks", "moe", "qwen", "stage"):
            session = Session(24576, 32768, workload=workload)
            self.assertTrue(self.plan(session, workspace_bytes=MIB, provider_budget_mib=20000).capacity_ok)
            session.row["used"] = 1
            self.assertFalse(self.plan(session, workspace_bytes=MIB, provider_budget_mib=20000).capacity_ok)

    def test_revocation_expiration_and_malformed_status(self):
        def rejected(session):
            plan = self.plan(session, workspace_bytes=MIB, provider_budget_mib=20000)
            self.assertFalse(plan.capacity_ok)
            self.assertIsNone(plan.free_grant_mib)

        session = Session(24576, 32768)
        session.revoke_at = 2
        rejected(session)
        rejected(session)
        session = Session(24576, 32768, unlimited=False)
        session.row["remaining"] = 0
        rejected(session)
        for change in (dict(remaining=1), dict(used=True), dict(used=24576 * MIB + 1),
                       dict(hardware={"totalMiB": -1}), dict(hardware={"totalMiB": 16385})):
            session = Session(24576, 32768)
            session.row.update(change)
            rejected(session)

    def test_bad_arguments_rejected_before_refresh(self):
        session = Session()
        with self.assertRaises(ValueError):
            plan_independent(object())
        for option, value in (("context", True), ("context", 31), ("context", 8193),
                              ("workspace_bytes", 0), ("workspace_bytes", False),
                              ("cache_bytes", -1), ("cache_bytes", 1.0),
                              ("provider_budget_mib", True), ("provider_budget_mib", 65537)):
            with self.assertRaises(ValueError):
                plan_independent(session.lease, **{option: value})
        self.assertEqual(session.refreshes, 0)
