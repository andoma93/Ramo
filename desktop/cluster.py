"""Read-only view of this desktop's grants and local hardware snapshot."""

from collections import Counter
from dataclasses import dataclass
from math import isfinite

from guard import MIB


def providers(state):
    if "outgoings" in state:
        return state["outgoings"] or []
    return [state["outgoing"]] if state.get("outgoing") else []


def memory_size(mib):
    if not mib:
        return "unknown"
    if mib < 1024:
        return f"{mib} MiB"
    return f"{mib / 1024:.1f}".removesuffix(".0") + " GiB"


def allocated_mib(size):
    if 0 < size < MIB / 100:
        return "<0.01"
    return f"{size / MIB:.2f}".rstrip("0").rstrip(".")


@dataclass(frozen=True)
class Meter:
    value: str
    note: str
    percent: float | None = None


def host_meter(profile):
    total, available = profile.get("totalMiB"), profile.get("availableMiB")
    if type(total) is not int or type(available) is not int or not 0 < available <= total:
        return Meter("Unknown", "No current headroom estimate")
    load = 100 * (total - available) / total
    return Meter(f"{load:.0f}% occupied", f"{memory_size(available)} of {memory_size(total)} available", load)


def storage_meter(grants):
    capacity = sum(s["mib"] for s in grants)
    if not capacity:
        return Meter("0 MiB granted", "No storage grants")
    used = sum(s["used"] for s in grants)
    percent = 100 * used / (capacity * MIB)
    return Meter(f"{allocated_mib(used)} MiB allocated",
                 f"{capacity} MiB granted  ·  {percent:.1f}% full", percent)


def measured_route(session):
    """Only show a probe result for the currently attached route."""
    route = session.get("route")
    for measurement in session.get("metrics") or []:
        if (route and measurement.get("link") == route and measurement.get("selected")
                and measurement.get("samples", 0) > 0):
            def formatted(key, digits):
                value = measurement.get(key)
                if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                    return "—"
                if value < 10 ** -digits:
                    return f"<{10 ** -digits:.{digits}f}"
                return f"{value:.{digits}f}"
            return route, formatted("rttMs", 2), formatted("mibPerSec", 1)
    return route or "—", "—", "—"


@dataclass(frozen=True)
class Cluster:
    connections: str
    workloads: str
    compute: str
    meters: tuple
    rows: tuple


def overview(snapshot):
    """Storage allocations are logical bytes. Worker RSS is a separate local reading."""
    profile = snapshot.get("hardware") or {}
    sessions = [(f"Borrow #{i}", s) for i, s in enumerate(providers(snapshot), start=1)]
    if snapshot.get("incoming"):
        sessions.append(("Sharing", snapshot["incoming"]))
    peers, workloads, rows = set(), Counter(), []
    borrowed, shared = [], []
    resident = "—"
    names = {"": "RAM test", "blocks": "SDK storage", "moe": "Mini MoE CPU", "catalog": "DeepSeek GPU"}
    for direction, session in sessions:
        if session["state"] not in ("active", "testing"):
            continue
        key = session["fingerprint"].upper()
        peers.add(key)
        workload = session.get("workload", "")
        label = names.get(workload, "Other")
        workloads[label] += 1
        incoming = direction == "Sharing"
        used = "—"
        if workload in ("", "blocks"):
            (shared if incoming else borrowed).append(session)
            used = allocated_mib(session["used"])
        if incoming:
            rss = session.get("workerRSSBytes")
            if type(rss) is int and 0 < rss < 2**63:
                resident = f"{allocated_mib(rss)} MiB"
        rows.append((("in-" if incoming else "out-") + session["id"], (
            direction, key[:10], label, session["state"].capitalize(), session["mib"], used,
            *measured_route(session))))
    grants = "1 active grant" if len(rows) == 1 else f"{len(rows)} active grants"
    identities = "1 peer" if len(peers) == 1 else f"{len(peers)} peers"
    connections = f"{grants}   ·   {identities}   ·   {len(sessions) - len(rows)} in review"
    if snapshot.get("connecting"):
        connections += "   ·   Connecting…"
    counts = [f"{name}  {workloads[name]}" for name in names.values()]
    if workloads["Other"]:
        counts.append(f"Other  {workloads['Other']}")
    threads = profile.get("threads") or "unknown"
    gpu = profile.get("gpu") or "Unknown"
    gpu_mode = ("AMD Vulkan ready. Check DeepSeek in Settings." if snapshot.get("vulkan") == "ready"
                else "GPU execution disabled in this desktop.")
    compute = (f"Mini MoE runs on CPU  ·  Logical threads {threads}  ·  Local worker RSS {resident}\n"
               f"GPU label  {gpu}\n{gpu_mode} CPU and GPU utilization unavailable.")
    return Cluster(connections, "    ·    ".join(counts), compute,
                   (host_meter(profile), storage_meter(borrowed), storage_meter(shared)), tuple(rows))
