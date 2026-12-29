"""Offline tests. No real Ramo process, interfaces, discovery or network required."""

import base64
import copy
import io
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import (
    CHUNK, MIB, Client, Declined, LeaseEnded, ProtocolError, RamoError, Terms, Unavailable,
)
from ramo.__main__ import main
from ramo._pipe import MAX_COMMAND, MAX_FRAME, Pipe

LOCAL = "f" * 64
PINS = [f"{i:064x}" for i in range(1, 10)]


def compare(local, remote):
    return local == LOCAL and remote in PINS


class Fake:
    """One deterministic agent. Offers and revocations are controlled by each test."""

    def __init__(self, *, stable=False):
        self.stable = stable
        self.log, self.rows, self.ended, self.store = [], {}, {}, {}
        self.enabled = self.browse = self.closed = False
        self.offers, self.denied = {}, set()
        self.pending = self.fail_read = None
        self.next_session = 0
        self.trust, self.unlimited = False, False

    def close(self):
        self.closed = True

    def revoke(self, key, reason="Owner revoked access."):
        self.ended[key] = reason
        self.rows.pop(key)

    def exchange(self, q):
        self.log.append(q)
        op, key = q["op"], q.get("id")
        r = {"seq": q["seq"], "error": ""}
        if op == "configure":
            assert not q["offer"] and q["links"] == ["test"]
            self.browse, self.enabled = q["browse"], True
        elif op == "reset":
            self.browse = self.enabled = False
            for k in list(self.rows):
                self.revoke(k, "Reset.")
        elif op in ("manual", "request"):
            n = int(q.get("peer") or q["address"].split(".")[-1])
            self.next_session += 1
            self.pending = dict(id=str(self.next_session), state="verify", route="test",
                                fingerprint=PINS[n - 1], mib=q["mib"], seconds=q["seconds"],
                                caller="sdk" if self.stable else "temporary", known=self.stable,
                                peer=q.get("peer", ""), reconnect=bool(self.trust and self.stable and q.get("reconnect")),
                                adaptive=q["adaptive"], workload=q["workload"], used=0,
                                remaining=q["seconds"])
        elif op == "snapshot":
            if self.pending:
                self.rows[self.pending["id"]] = self.pending
                self.pending = None
            for k, row in list(self.rows.items()):
                if row["state"] == "waiting":
                    if row["fingerprint"] in self.denied:
                        self.revoke(k, "Declined by owner.")
                    elif row["fingerprint"] in self.offers:
                        mib, seconds = self.offers[row["fingerprint"]]
                        row.update(state="offer", mib=mib, seconds=seconds)
                    else:
                        row.update(state="active", trusted=self.trust, unlimited=self.unlimited)
                        if self.unlimited:
                            row["remaining"] = 0
        elif op in ("confirm", "accept"):
            row = self.rows[key]
            for field in ("mib", "seconds", "workload", "adaptive"):
                assert q[field] == row[field]
            row["state"] = "waiting" if op == "confirm" else "active"
        elif op == "close":
            self.revoke(key, "Closed.")
        elif op == "read" and key == self.fail_read:
            self.revoke(key)
            r["error"] = "Provider unavailable."
        elif op in ("allocate", "place"):
            if op == "place":
                assert q["workload"] == "blocks"
                r["provider"] = len(q["providers"]) - 1
                key = q["providers"][r["provider"]]
            row = self.rows[key]
            row["metrics"] = [dict(link="test", rttMs=1.5, p95Ms=2.0, mibPerSec=50, samples=9, selected=True)]
            if row["used"] + q["size"] > row["mib"] * MIB:
                r["error"] = "Provider capacity exceeded."
            else:
                r["block"] = len(self.store) + 1
                self.store[key, r["block"]] = bytearray(q["size"])
                row["used"] += q["size"]
        elif op in ("write", "read", "release"):
            index = key, q["block"]
            if op == "release":
                self.rows[key]["used"] -= len(self.store.pop(index))
            else:
                area = memoryview(self.store[index])[q["offset"]:q["offset"] + q["size"]]
                if op == "write":
                    area[:] = base64.b64decode(q["data"], validate=True)
                else:
                    r["data"] = base64.b64encode(area).decode("ascii")
        elif op in ("local", "predict"):
            r["tokens"] = [(t + 1) % 64 for t in q["tokens"]]
        elif op == "schedule":
            assert q["workload"] == "moe" and q["cpu"] is True and q["model"] is True
            workers, jobs = [], []
            for index in range(-int(q["local"]), len(q["providers"])):
                workers.append(dict(provider=index, jobs=0, budgetMiB=16, route="local" if index == -1 else "test",
                                    unitNs=100))
            for i, ids in enumerate(q["jobs"]):
                index = i % len(workers)
                workers[index]["jobs"] += 1
                jobs.append(dict(worker=index, tokens=[(t + 1) % 64 for t in ids], elapsedNs=123))
            r["schedule"] = dict(goal=q["goal"], setupNs=1000, runNs=2000, jobs=jobs, workers=workers)
        elif op == "benchmark":
            r["report"] = dict(verified=True, model="ramo-mini-moe-v1",
                               results=[dict(name="local", trials=[{}] * q["repetitions"])])
        else:
            raise AssertionError(op)
        for row in self.rows.values():
            if row["state"] == "active":
                row["hardware"] = dict(os="linux", arch="amd64", threads=8, totalMiB=16384)
        r["screen"] = dict(
            callerPersistent=self.stable, supportsReconnect=self.stable, sdkComputer=self.stable,
            known=[], incoming=None, persistent=False, offer=False,
            budget=dict(totalMiB=16384, availableMiB=1024, reserveMiB=2048,
                        lowMiB=0, recommendedMiB=0, maximumMiB=0),
            hardware=dict(os="darwin", arch="arm64", cpu="Example", threads=8, totalMiB=16384, availableMiB=1024, gpu=""),
            fingerprint=LOCAL, connecting=self.pending is not None, ended=self.ended,
            outgoings=list(self.rows.values()), browse=self.browse,
            links=[dict(id="test", address="192.0.2.10", title="Example", enabled=self.enabled)],
            peers=[dict(id=str(n), name=f"Peer {n}", links=["test"], available=n < 4,
                        compatible=n != 3, **(dict(appVersion="1.2.3", os="macOS", osVersion="15.2",
                                                  protocolVersion="3") if n == 1 else {})) for n in range(1, 5)],
        )
        return copy.deepcopy(r)


class SDK(unittest.TestCase):
    def setUp(self):
        self.fake = Fake()
        for p in (patch("ramo.client.Pipe", return_value=self.fake), patch("ramo.client.time.sleep")):
            p.start()
            self.addCleanup(p.stop)
        self.client = Client()
        self.addCleanup(self.client.close)
        self.client.select(["test"])
        self.a, self.b = self.target(1), self.target(2)

    def target(self, n):
        return self.client.manual("test", f"192.0.2.{n}", 1234)

    def test_open_ended_requires_request_and_provider_trust(self):
        for bad in (0, 1, None, "true"):
            with self.assertRaises(ValueError):
                Terms(unlimited=bad)
        self.fake.unlimited = True
        with self.assertRaises(ProtocolError):
            self.client.request(self.a, Terms(unlimited=True), verify=compare)
        self.fake.trust = True
        with self.assertRaises(ProtocolError):
            self.client.request(self.a, Terms(), verify=compare)
        lease = self.client.request(self.a, Terms(3, 10, unlimited=True), verify=compare)
        self.assertTrue(lease.trusted and lease.terms.unlimited)
        self.assertTrue(lease.status()["unlimited"])
        self.assertEqual(lease.status()["remaining"], 0)
        with lease.allocate(4) as block:
            block.write(b"ramo")
            self.assertEqual(block.read(), b"ramo")
        self.fake.revoke(lease._key)
        with self.assertRaises(LeaseEnded):
            lease.status()

    def test_open_ended_falls_back_to_timed_without_changing_later(self):
        lease = self.client.request(self.a, Terms(3, 10, unlimited=True), verify=compare)
        self.assertEqual(lease.terms, Terms(3, 10))
        self.assertFalse(lease.trusted)
        self.assertTrue(next(q for q in self.fake.log if q["op"] == "manual")["unlimited"])
        self.fake.rows[lease._key].update(unlimited=True, trusted=True, remaining=0)
        with self.assertRaises(ProtocolError):
            lease.status()

    def test_select_then_discover(self):
        with self.assertRaises(RamoError):
            self.client.discover(0)
        self.client.select(["test"], browse=True)
        peers = self.client.discover(0)
        self.assertEqual(len(peers), 2)
        with self.assertRaises(ValueError):
            self.client.request(self.a, Terms(), verify=compare)
        grant = self.client.request(peers[1], Terms(), verify=compare, link="test")
        self.assertEqual(grant.fingerprint, PINS[1])
        self.client.reset()
        with self.assertRaises(LeaseEnded):
            grant.status()
        with self.assertRaises(ValueError):
            self.client.request(peers[1], Terms(), verify=compare)

    def test_identity_verification_is_explicit(self):
        for result in (False, None, "yes", 1):
            with self.assertRaises(Declined):
                self.client.request(self.a, Terms(), verify=lambda *_: result)
        self.assertFalse(any(q["op"] == "confirm" for q in self.fake.log))
        self.assertFalse(self.fake.rows)

    def test_reduction_is_explicit(self):
        self.fake.offers[PINS[0]] = (128, 300)
        for callback in (None, lambda old, new: False):
            with self.assertRaises(Declined):
                self.client.request(self.a, Terms(), verify=compare, accept=callback)
        self.assertFalse(any(q["op"] == "accept" for q in self.fake.log))
        self.assertFalse(self.fake.rows)

    def test_no_increased_limits(self):
        self.fake.offers[PINS[0]] = (257, 300)
        with self.assertRaises(ProtocolError):
            self.client.request(self.a, Terms(), verify=compare, accept=self.fail)

    def test_paired_mismatch_preserves_the_agent_notice_for_only_the_failed_lease(self):
        for where in ("", " at token 1", " at token 32"):
            notice = (f"Qwen3 order 1, group 1, lane 1 (A5) differed from the public reference{where}. "
                      "No group result was sent.")
            with self.subTest(where=where):
                grants = self.client.request_many([self.a, self.b], Terms(), verify=compare)
                first, second = grants.leases
                self.fake.revoke(second._key, notice)
                with self.assertRaises(LeaseEnded) as failure:
                    second._call("snapshot")
                self.assertEqual(str(failure.exception), notice)
                self.assertEqual(first.status()["used"], 0)
                grants.close()

    def test_two_providers_with_revocation_during_read(self):
        self.fake.offers[PINS[1]] = (128, 300)
        grants = self.client.request_many(
            [self.a, self.b], Terms(), verify=compare,
            accept=lambda old, new: old == Terms() and new == Terms(128, 300),
        )
        self.assertEqual(grants.total_mib, 384)
        first, second = [lease.allocate(4) for lease in grants.leases]
        first.write(b"abcd")
        second.write(b"efgh")
        self.fake.fail_read = "2"
        with self.assertRaisesRegex(LeaseEnded, "revoked"):
            second.read()
        self.assertEqual(first.read(), b"abcd")
        self.assertEqual(first.lease.status()["used"], 4)
        self.assertEqual(grants.total_mib, 256)
        self.assertEqual(self.client.total_mib, 256)
        grants.close()
        self.assertEqual(self.client.total_mib, 0)
        with self.assertRaises(LeaseEnded):
            first.read()

    def test_rollback_leaves_preexisting_grants_intact(self):
        old = self.client.request(self.target(3), Terms(4), verify=compare)
        self.fake.denied.add(PINS[1])
        with self.assertRaisesRegex(Unavailable, "Declined"):
            self.client.request_many([self.a, self.b], Terms(), verify=compare)
        self.assertEqual(self.client.refresh(), (old,))
        self.assertEqual(self.client.total_mib, 4)

    def test_partial_and_distinct_terms(self):
        self.fake.denied.add(PINS[0])
        grants = self.client.request_many([self.a, self.b], [Terms(5), Terms(7)],
                                          verify=compare, partial=True)
        self.assertEqual(grants.total_mib, 7)
        self.assertEqual(grants.failures[0][0], self.a)
        self.assertEqual(grants.leases[0].fingerprint, PINS[1])

    def test_bounded_provider_set(self):
        self.client.request_many([self.target(i) for i in range(1, 9)], Terms(1), verify=compare)
        with self.assertRaises(RamoError):
            self.client.request(self.target(9), Terms(1), verify=compare)
        self.assertEqual(self.client.total_mib, 8)

    def test_other_client_and_stale_handles(self):
        lease = self.client.request(self.a, Terms(), verify=compare)
        stale = lease.allocate(1)
        other = Fake()
        with patch("ramo.client.Pipe", return_value=other), Client() as client:
            client.select(["test"])
            with self.assertRaises(ValueError):
                client.request(self.a, Terms(), verify=compare)
            fresh = client.request(client.manual("test", "192.0.2.1", 1234), Terms(), verify=compare)
            block = fresh.allocate(1)
            lease.close()
            with self.assertRaises(LeaseEnded):
                stale.write(b"x")
            block.write(b"y")
            self.assertEqual(block.read(), b"y")
        with self.assertRaises(LeaseEnded):
            block.read()
        with patch("ramo.client.os.getpid", return_value=-1), self.assertRaises(Unavailable):
            self.client.refresh()

    def test_chunking_bounds_and_publication(self):
        lease = self.client.request(self.a, Terms(1), verify=compare)
        source = bytes(range(256)) * 2049
        with lease.allocate(len(source)) as block:
            block.write(source[:1])
            with self.assertRaises(RamoError):
                block.read()
            block.write(source[1:])
            with self.assertRaises(ValueError):
                block.write(b"x")
            self.assertEqual(list(map(len, block.chunks())), [CHUNK, CHUNK, 256])
            self.assertEqual(block.read(CHUNK - 1, 2), source[CHUNK - 1:CHUNK + 1])
            self.assertEqual(block.read(), source)
            with self.assertRaises(ValueError):
                block.read(len(source), 1)
            with self.assertRaisesRegex(RamoError, "capacity"):
                lease.allocate(MIB)
        self.assertTrue(all(q["size"] <= CHUNK for q in self.fake.log if q["op"] in ("read", "write")))
        self.assertEqual(lease.status()["used"], 0)
        with self.assertRaises(RamoError):
            block.read()

    def test_compute_consent_and_separate_memory(self):
        terms = Terms(32, 90, "moe", adaptive=True, model=True, cpu=True)
        self.fake.offers[PINS[0]] = (16, 60)
        lease = self.client.request(self.a, terms, verify=compare,
                                    accept=lambda old, new: new.mib == 16 and new.seconds == 60)
        self.assertEqual(lease.predict([0, 63]), [1, 0])
        self.assertTrue(lease.benchmark(3)["verified"])
        for q in self.fake.log:
            if q["op"] in ("manual", "confirm", "accept"):
                self.assertTrue(q["model"] and q["cpu"] and q["adaptive"])
                self.assertFalse(q.get("gpu"))
        with self.assertRaises(RamoError):
            lease.allocate(4)
        with self.assertRaises(ValueError):
            lease.benchmark(21)
        memory = self.client.request(self.b, Terms(), verify=compare)
        with self.assertRaises(RamoError):
            memory.predict([0])
        with self.assertRaises(RamoError):
            memory.benchmark()

    def test_benchmark_rejects_an_incomplete_remote_plan_even_when_verified(self):
        lease = self.client.request(self.a, Terms(16, 60, "moe", model=True, cpu=True), verify=compare)
        exchange = self.fake.exchange

        def partial(command):
            reply = exchange(command)
            if command["op"] == "benchmark":
                reply["report"]["results"].append(dict(name="fixed-profiled", trials=[{}] * 3))
            return reply

        self.fake.exchange = partial
        self.assertTrue(lease.benchmark(3)["verified"])
        with self.assertRaisesRegex(ProtocolError, "requested repetitions"):
            lease.benchmark(10)

    def test_hardware_metrics_and_ordered_placement(self):
        self.assertEqual(self.client.hardware["availableMiB"], 1024)
        a, b = self.client.request_many([self.a, self.b], Terms(1), verify=compare).leases
        self.assertEqual(a.hardware["os"], "linux")
        self.assertNotIn("cpu", a.hardware)
        self.assertEqual(a.metrics, ())
        with self.client.allocate(4, [b, a]) as block:
            self.assertIs(block.lease, a)
            self.assertEqual(self.fake.log[-1]["providers"], ["2", "1"])
            self.assertEqual(self.fake.log[-1]["goal"], "capacity")
            block.write(b"data")
            self.assertEqual(block.read(), b"data")
            self.assertEqual(a.metrics[0]["p95Ms"], 2.0)
            self.assertEqual(b.metrics, ())
        self.assertEqual(a.status()["used"], 0)
        self.fake.revoke("1")
        with self.assertRaises(LeaseEnded):
            self.client.allocate(1, [a, b])
        with self.assertRaises(LeaseEnded):
            _ = a.hardware
        with self.client.allocate(1, [b], goal="speed") as block:
            self.assertIs(block.lease, b)

    def test_schedule_order_consent_and_scope(self):
        terms = Terms(16, 120, "moe", model=True, cpu=True)
        a, b = self.client.request_many([self.a, self.b], terms, verify=compare).leases
        jobs = [[1, 2], [63], [3, 5, 7]]
        report = self.client.schedule(jobs, [b, a], model=True, cpu=True, local=False, goal="throughput")
        self.assertEqual(self.fake.log[-1]["providers"], ["2", "1"])
        self.assertEqual([w["provider"] for w in report["workers"]], [0, 1])
        self.assertEqual([j["tokens"] for j in report["jobs"]], [[2, 3], [0], [4, 6, 8]])
        report = self.client.schedule(jobs, [a], model=True, cpu=True)
        self.assertEqual(self.fake.log[-1]["providers"], ["1"])
        self.assertEqual([w["provider"] for w in report["workers"]], [-1, 0])
        local = self.client.schedule([[0] * 64] * 64, [], model=True, cpu=True)
        self.assertEqual(local["workers"][0]["jobs"], 64)
        self.assertEqual(local["goal"], "speed")
        self.assertEqual(self.fake.log[-1]["providers"], [])
        with self.assertRaises(RamoError):
            self.client.allocate(4, [a])
        a.close()
        with self.assertRaises(LeaseEnded):
            self.client.schedule(jobs, [a], model=True, cpu=True)

    def test_invalid_plans_are_not_submitted(self):
        memory = self.client.request(self.a, Terms(1), verify=compare)
        cpu = self.client.request(self.b, Terms(16, 60, "moe", model=True, cpu=True), verify=compare)
        for providers in ([], [memory, memory], [memory] * 9, [self.a], "a"):
            with self.assertRaises(ValueError):
                self.client.allocate(4, providers)
        for size in (0, True, MIB + 1):
            with self.assertRaises(ValueError):
                self.client.allocate(size, [memory])
        with self.assertRaises(ValueError):
            self.client.allocate(1, [memory], goal="unsupported")
        with self.assertRaises(RamoError):
            self.client.schedule([[1]], [memory], model=True, cpu=True)
        for providers in ([], [cpu, cpu], [cpu] * 9):
            with self.assertRaises(ValueError):
                self.client.schedule([[1]], providers, model=True, cpu=True, local=False)
        for jobs in ([], [1], [[]], [[True]], [[64]], [[0] * 65], [[0]] * 65):
            with self.assertRaises(ValueError):
                self.client.schedule(jobs, [], model=True, cpu=True)
        for options in (dict(model=False), dict(cpu=1), dict(local=1), dict(goal="invalid")):
            with self.assertRaises(ValueError):
                self.client.schedule([[1]], [], **(dict(model=True, cpu=True) | options))
        with patch("ramo.client.Pipe", return_value=Fake()), Client() as other:
            with self.assertRaises(ValueError):
                other.allocate(1, [memory])
            with self.assertRaises(ValueError):
                other.schedule([[1]], [cpu], model=True, cpu=True)
        self.assertFalse(any(q["op"] in ("schedule", "place") for q in self.fake.log))

    def test_malformed_scheduler_and_placement_results(self):
        memory = self.client.request(self.a, Terms(1), verify=compare)
        original = self.fake.exchange
        for fields in (dict(provider=False), dict(provider=1), dict(block=-1), dict(block=True)):
            self.fake.exchange = lambda q: dict(original(q), **fields)
            with self.assertRaises(ProtocolError):
                self.client.allocate(1, [memory])
        for bad in (dict(setupNs=True), dict(workers=[]), dict(jobs=[]), dict(goal="other"),
                    dict(jobs=[dict(worker=1, elapsedNs=1, tokens=[0])]),
                    dict(jobs=[dict(worker=0, elapsedNs=1, tokens=[2, 3])]),
                    dict(workers=[dict(provider=0, route="local", jobs=1, budgetMiB=16, unitNs=1)])):
            def changed(q):
                response = original(q)
                response["schedule"].update(bad)
                return response
            self.fake.exchange = changed
            with self.assertRaises(ProtocolError):
                self.client.schedule([[1]], [], model=True, cpu=True)

    def test_cli_info_placement_and_schedule(self):
        def run(arguments, answers):
            output = io.StringIO()
            with patch.object(sys, "argv", ["ramo", *arguments]), patch("builtins.input", side_effect=answers), \
                    patch("sys.stdout", output), patch("ramo.client.Pipe", return_value=Fake(stable=arguments[0] == "demo")):
                self.assertEqual(main(), 0)
            return output.getvalue()

        self.assertIn("Local hardware", run(["info"], []))
        manual = ["demo", "--manual", "test", "192.0.2.1", "1234"]
        result = run(manual + ["--goal", "capacity"], ["yes"])
        self.assertIn("Verified 1 MiB on provider index 0", result)
        self.assertIn("median RTT", result)
        result = run(manual + ["--moe", "--goal", "throughput", "--jobs", "8"], ["yes"] * 3)
        self.assertIn('"goal": "throughput"', result)
        self.assertIn("Peer hardware", result)
        self.assertIn('"provider": -1', run(["local", "--goal", "speed", "1", "2"], ["yes"] * 2))

    def test_discovery_versions_are_optional_and_incompatible_targets_are_display_only(self):
        self.client.select(["test"], browse=True)
        one, old, bad = self.client.discover(0, include_incompatible=True)
        self.assertEqual((one.app_version, one.os, one.os_version, one.protocol_version),
                         ("1.2.3", "macOS", "15.2", "3"))
        self.assertTrue(old.compatible)
        self.assertEqual(old.app_version, "")
        self.assertFalse(bad.compatible)
        with self.assertRaises(RamoError):
            self.client.request(bad, Terms(), verify=self.fail)
        self.assertFalse(any(q["op"] == "request" for q in self.fake.log))

    def test_reconnect_only_for_confirmed_pairing_and_explicit_client_mode(self):
        with self.assertRaises(ValueError):
            Client(reconnect=True)
        for enabled, changes in [(False, {}), (True, {"known": False}), (True, {"caller": "temporary"}),
                                 (True, {"route": "elsewhere"}), (True, {"peer": "2"}),
                                 (True, {"reconnect": False}), (True, {})]:
            fake = Fake(stable=True)
            send = fake.exchange

            def exchange(q):
                result = send(q)
                if fake.pending:
                    fake.pending.update(dict(known=True, reconnect=True, caller="sdk", peer="1") | changes)
                return result

            fake.exchange = exchange
            with patch("ramo.client.Pipe", return_value=fake), Client(persistent=True, reconnect=enabled) as client:
                client.select(["test"], browse=True)
                target = client.discover(0)[0]
                if enabled and not changes:
                    lease = client.request(target, Terms(), verify=self.fail)
                    lease.close()
                elif "caller" in changes or "known" in changes:
                    with self.assertRaises(ProtocolError):
                        client.request(target, Terms(), verify=self.fail)
                    self.assertTrue(fake.closed)
                    self.assertFalse(any(q["op"] == "confirm" for q in fake.log))
                else:
                    with self.assertRaises(Declined):
                        client.request(target, Terms(), verify=lambda *_: False)
                    self.assertFalse(any(q["op"] == "confirm" for q in fake.log))

    def test_computer_requires_current_outbound_mode_and_no_desktop_records(self):
        for field, value in (("callerPersistent", False), ("sdkComputer", False), ("sdkComputer", 1),
                             ("supportsReconnect", False), ("known", [{"fingerprint": PINS[0]}]),
                             ("persistent", True), ("offer", True), ("incoming", {}),
                             ("outgoings", [dict(id="prior", caller="sdk", known=True)])):
            for missing in (False, True):
                with self.subTest(field=field, missing=missing):
                    fake = Fake(stable=True)
                    exchange = fake.exchange

                    def malformed(command):
                        reply = exchange(command)
                        if missing:
                            del reply["screen"][field]
                        else:
                            reply["screen"][field] = value
                        return reply

                    fake.exchange = malformed
                    with patch("ramo.client.Pipe", return_value=fake) as launch, self.assertRaises(ProtocolError):
                        Client(persistent=True)
                    launch.assert_called_once_with(None, persistent=True)
                    self.assertTrue(fake.closed)

    def test_computer_refuses_changed_identity_or_authority_during_session(self):
        for change in (dict(fingerprint="b" * 64), dict(sdkComputer=False), dict(known=[{}])):
            fake = Fake(stable=True)
            fake.trust = True
            with patch("ramo.client.Pipe", return_value=fake), Client(persistent=True, reconnect=True) as client:
                client.select(["test"])
                lease = client.request(client.manual("test", "192.0.2.1", 1234), Terms(), verify=self.fail)
                exchange = fake.exchange

                def changed(command):
                    reply = exchange(command)
                    reply["screen"].update(change)
                    return reply

                fake.exchange = changed
                with self.assertRaises(ProtocolError):
                    client.refresh()
                self.assertTrue(fake.closed)
                with self.assertRaises(LeaseEnded):
                    lease.allocate(1)

    def test_cli_benchmark_reuses_computer_on_each_launch_unless_temporary(self):
        command = ["demo", "--moe", "--repetitions", "10", "--manual", "test", "192.0.2.1", "1234"]
        for flags, stable in (([], True), (["--persistent"], True), (["--temporary"], False)):
            fake = Fake(stable=stable)
            fake.trust = stable
            answers = ["yes", "yes"] if stable else ["yes", "yes", "yes"]
            with patch("ramo.client.Pipe", return_value=fake) as launch, \
                    patch.object(sys, "argv", ["ramo", *flags, *command]), \
                    patch("builtins.input", side_effect=answers) as prompts, patch("sys.stdout", io.StringIO()):
                self.assertEqual(main(), 0)
            self.assertEqual(prompts.call_count, len(answers))
            launch.assert_called_once_with(None, **({"persistent": True} if stable else {}))
            request = next(q for q in fake.log if q["op"] == "manual")
            self.assertIs(request.get("reconnect", False), stable)
            self.assertEqual([q["repetitions"] for q in fake.log if q["op"] == "benchmark"], [10])

    def test_local_permissions_and_ranges(self):
        self.assertEqual(self.client.local([1, 2, 3], model=True, cpu=True), [2, 3, 4])
        for tokens in ([], [0] * 65, [64], [-1], [True], [3.2], "abc"):
            with self.assertRaises(ValueError):
                self.client.local(tokens, model=True, cpu=True)
        with self.assertRaises(ValueError):
            self.client.local([0], model=True, cpu=False)
        for fields in (dict(mib=0), dict(seconds=601), dict(workload="moe"), dict(adaptive=True),
                       dict(workload="moe", mib=15, model=True, cpu=True)):
            with self.assertRaises(ValueError):
                Terms(**fields)

    def test_protocol_errors_fail_closed(self):
        lease = self.client.request(self.a, Terms(), verify=compare)
        self.fake.rows["1"]["fingerprint"] = PINS[1]
        with self.assertRaises(ProtocolError):
            lease.allocate(1)
        self.assertTrue(self.fake.closed)

    def test_bad_read_never_yields_empty_success(self):
        lease = self.client.request(self.a, Terms(), verify=compare)
        block = lease.allocate(4)
        block.write(b"abcd")
        original = self.fake.exchange
        for data in ("?", "", "eA=="):
            self.fake.exchange = lambda q: dict(original(q), data=data)
            with self.assertRaises(ProtocolError):
                block.read()

    def test_refuse_persistent_or_incoming_mode(self):
        for field in ("persistent", "offer", "incoming"):
            fake = Fake()
            original = fake.exchange
            fake.exchange = lambda q: dict(original(q), screen={"outgoings": [], field: True})
            with patch("ramo.client.Pipe", return_value=fake), self.assertRaises(ProtocolError):
                Client()
            self.assertTrue(fake.closed)

    def test_sequence_and_missing_response(self):
        self.fake.exchange = lambda _: {"seq": 0}
        with self.assertRaises(ProtocolError):
            self.client.refresh()
        self.assertTrue(self.fake.closed)

    def test_cli_discovery_and_explicit_reduction(self):
        self.fake.offers[PINS[1]] = (128, 300)
        output = io.StringIO()
        with patch("sys.stdout", output):
            with patch.object(sys, "argv", ["ramo", "discover", "--link", "test"]):
                self.assertEqual(main(), 0)
            self.fake.stable = True
            with patch.object(sys, "argv", ["ramo", "demo", "--link", "test", "--providers", "2"]), \
                    patch("builtins.input", side_effect=["1 2", "yes", "yes", "yes"]):
                self.assertEqual(main(), 0)
        self.assertIn("Found 2 compatible providers", output.getvalue())
        self.assertIn("Incompatible", output.getvalue())
        self.assertTrue(all(q["reconnect"] for q in self.fake.log if q["op"] == "request"))
        self.assertIn("Active capacity 384 MiB", output.getvalue())

    def test_cli_requires_model_cpu_and_adaptive_consent(self):
        argv = ["ramo", "demo", "--moe", "--adaptive", "--manual", "test", "192.0.2.1", "1234"]
        self.fake.stable = True
        for answers in (["no"], ["yes", "no"], ["yes", "yes", "no"]):
            with patch.object(sys, "argv", argv), patch("builtins.input", side_effect=answers), \
                    patch("sys.stdout", io.StringIO()), patch("sys.stderr", io.StringIO()):
                self.assertEqual(main(), 1)
        self.assertFalse(any(q["op"] == "manual" for q in self.fake.log))


class Framing(unittest.TestCase):
    def test_computer_mode_has_no_legacy_or_temporary_fallback(self):
        real = subprocess.Popen
        for status, hint in ((2, "Update Ramo"), (3, "SDK & benchmarks"), (1, "stopped")):
            with self.subTest(status=status), patch(
                "ramo._pipe.subprocess.Popen",
                side_effect=lambda args, **kw: real([sys.executable, "-B", "-c", f"raise SystemExit({status})"], **kw),
            ) as launch:
                with self.assertRaisesRegex(Unavailable, hint):
                    Client(sys.executable, persistent=True)
                launch.assert_called_once()
                self.assertEqual(launch.call_args.args[0][1:], ["--sdk-computer"])

    def pipe(self, code):
        real = subprocess.Popen
        with patch("ramo._pipe.subprocess.Popen",
                   side_effect=lambda args, **kw: real([sys.executable, "-B", "-c", code], **kw)):
            pipe = Pipe(sys.executable)
        self.addCleanup(pipe.close)
        return pipe

    def test_echo_and_command_limit(self):
        pipe = self.pipe("import sys\nfor line in sys.stdin.buffer: print(line.decode().strip(), flush=True)")
        q = dict(op="snapshot", seq=1)
        self.assertEqual(pipe.exchange(q), q)
        with self.assertRaises(ProtocolError):
            pipe.exchange(dict(op="write", data="x" * MAX_COMMAND))

    def test_no_truncated_or_oversized_lines(self):
        for code in ("print('{}', end='')", f"print('x' * {MAX_FRAME})"):
            pipe = self.pipe("input()\n" + code)
            with self.assertRaises(ProtocolError):
                pipe.exchange(dict(op="snapshot", seq=1))


if __name__ == "__main__":
    unittest.main()
