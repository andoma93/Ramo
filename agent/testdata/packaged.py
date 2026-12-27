"""Installed wheel and packaged requester test, driven by TestPackagedSDK."""

import json
import os
import time
from importlib.metadata import distribution
from pathlib import Path

import ramo
from ramo import MIB, Client, LeaseEnded, Terms


MODES = ("local", "speed", "capacity", "throughput")
JOBS = [[(i * 13 + j + 1) % 64 for j in range(length)]
        for i, length in enumerate((3, 10, 4, 8, 15, 5, 14, 6, 9, 7, 11, 12))]


def grants_for_test(client, link):
    """Match only the four fresh identities supplied by the parent test."""
    names, pins = zip(*json.loads(input()))
    local_pin = client.fingerprint
    assert len(names) == len(set(names)) == 4
    assert len(set(pins + (local_pin,))) == 5
    client.select([link], browse=True)
    for _ in range(16):
        found = [peer for peer in client.discover(seconds=1) if peer.name in names]
        assert len(found) == len({peer.name for peer in found})
        if len(found) == 4:
            break
    assert len(found) == 4 and all(peer.links == (link,) for peer in found)
    targets = {peer.name: peer for peer in found}

    storage = Terms(256, 120)
    compute = Terms(32, 120, workload="moe", model=True, cpu=True)
    requests = (storage, storage, compute, compute)
    expected = (storage, Terms(128, 120), compute,
                Terms(16, 120, workload="moe", model=True, cpu=True))
    verified, reductions = [], []

    def verify(local, remote):
        if local != local_pin or len(verified) >= len(pins) or remote != pins[len(verified)]:
            return False
        verified.append(remote)
        return True

    def accept(before, after):
        i = len(verified) - 1
        if i not in (1, 3) or i in reductions or before != requests[i] or after != expected[i]:
            return False
        reductions.append(i)
        return True

    grants = client.request_many([targets[name] for name in names], requests,
                                 verify=verify, accept=accept)
    assert tuple(verified) == pins and reductions == [1, 3]
    assert not grants.failures and grants.leases == client.refresh()
    assert tuple(lease.fingerprint for lease in grants.leases) == pins
    assert tuple(lease.terms for lease in grants.leases) == expected
    assert grants.total_mib == client.total_mib == 432
    return grants


def check_profiles(client, leases, link):
    own = client.hardware
    expected = {key: own[key] for key in ("os", "arch", "threads", "totalMiB")}
    expected["totalMiB"] = expected["totalMiB"] // 1024 * 1024
    assert expected["threads"] > 0 and expected["totalMiB"] > 0
    assert 0 < own["availableMiB"] <= own["totalMiB"]
    for lease in leases:
        deadline = time.monotonic() + 4
        while not lease.hardware and time.monotonic() < deadline:
            time.sleep(0.02)
        assert lease.hardware == expected
        metric, = lease.metrics
        assert metric["selected"] and metric["link"] == link
        assert metric["samples"] == 21 and metric["mibPerSec"] > 0
        assert 0 < metric["rttMs"] <= metric["p95Ms"]


def measure(client, providers, mode, expected, link):
    # The local baseline invokes the same scheduler with no remote candidates.
    goal = "speed" if mode == "local" else mode
    selected = () if mode == "local" else providers
    report = client.schedule(JOBS, selected, model=True, cpu=True, local=True, goal=goal)
    assert report["goal"] == goal
    assert [job["tokens"] for job in report["jobs"]] == expected
    assert all(0 < job["elapsedNs"] <= report["runNs"] for job in report["jobs"])
    workers = report["workers"]
    budgets = {-1: 16} if not selected else {-1: 16, 0: 32, 1: 16}
    assert len(workers) == len(budgets)
    assert {w["provider"]: w["budgetMiB"] for w in workers} == budgets
    counts = {-1: 0, 0: 0, 1: 0}
    for job in report["jobs"]:
        counts[workers[job["worker"]]["provider"]] += 1
    for worker in workers:
        key = worker["provider"]
        assert worker["unitNs"] > 0 and worker["jobs"] == counts[key]
        assert worker["route"] == ("local" if key == -1 else link)
    if mode == "capacity":
        assert counts[0] == len(JOBS)
    return dict(goal=mode, setupNs=report["setupNs"], runNs=report["runNs"],
                local=counts[-1], large=counts[0], small=counts[1])


def main():
    # Isolated Python and distribution metadata exclude a source-tree import.
    wheel = distribution("ramo-sdk")
    if not __debug__ or not wheel.read_text("WHEEL") or not Path(ramo.__file__).samefile(
            wheel.locate_file("ramo/__init__.py")):
        raise RuntimeError("Run the installed SDK wheel with assertions enabled.")
    link = os.environ["RAMO_TEST_LINK"]
    with Client(agent=os.environ["RAMO_SDK_AGENT"]) as client:
        print(client.fingerprint, flush=True)
        grants = grants_for_test(client, link)
        first, second, large, small = grants.leases
        cpus = (large, small)
        payload = (bytes(range(251)) * (MIB // 251 + 1))[:MIB]
        reverse, shifted = payload[::-1], payload[1:] + payload[:1]
        start = time.perf_counter_ns()
        # The larger lease is intentionally second in the placement request.
        with (first.allocate(MIB) as a, second.allocate(MIB) as b,
              client.allocate(MIB, [second, first], goal="capacity") as placed):
            assert placed.lease is first
            a.write(payload)
            b.write(reverse)
            placed.write(shifted)
            assert a.read() == payload and b.read() == reverse and placed.read() == shifted
            storage_ns = time.perf_counter_ns() - start
            assert first.status()["used"] == 2 * MIB and second.status()["used"] == MIB
            expected = [client.local(job, model=True, cpu=True) for job in JOBS]
            assert expected[0] == [26, 30, 15]
            for cpu in cpus:
                assert cpu.predict(JOBS[0]) == expected[0]
            check_profiles(client, grants.leases, link)
            # All data connections are warm. Each invocation still includes
            # its own worker setup, calibration and assignment in setupNs.
            runs = [measure(client, cpus, mode, expected, link) for i in range(10)
                    for mode in (MODES if i % 2 == 0 else reversed(MODES))]
            print(json.dumps(dict(storageNs=storage_ns, runs=runs)), flush=True)
            assert input() == "revoked"
            deadline = time.monotonic() + 10
            while client.total_mib != 304 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert grants.total_mib == 304 and client.refresh() == (first, large, small)
            try:
                b.read()
            except LeaseEnded:
                pass
            else:
                raise AssertionError("A revoked block remained readable")
            assert a.read() == payload and placed.read() == shifted
            for cpu in cpus:
                assert cpu.predict(JOBS[1]) == expected[1]
        assert first.status()["used"] == 0
        grants.close()
        assert client.total_mib == 0
    print("closed", flush=True)


if __name__ == "__main__":
    main()
