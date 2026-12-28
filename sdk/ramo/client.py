"""Synchronous high-level API. A Client belongs to one process and one calling thread."""

import base64
import binascii
import ipaddress
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field, replace
from typing import TypedDict

from ._pipe import Pipe, ProtocolError, RamoError, Unavailable
from ._expert_wire import STAGE_GRANTS

MIB = 1024 * 1024
MAX_GRANT_MIB = 65536
CHUNK = 262144
MODEL = "Ramo Mini MoE v1"
Tokens = list[int] | tuple[int, ...]


GOALS = ("speed", "capacity", "throughput")


class Hardware(TypedDict, total=False):
    os: str
    arch: str
    threads: int
    totalMiB: int
    availableMiB: int
    cpu: str
    gpu: str


class CapacitySnapshot(TypedDict):
    availableMiB: int
    reserveMiB: int
    maximumMiB: int
    limitMiB: int
    pressure: bool


class LinkMetric(TypedDict):
    link: str
    rttMs: float
    p95Ms: float
    mibPerSec: float
    samples: int
    selected: bool


class ScheduleWorker(TypedDict):
    provider: int
    budgetMiB: int
    unitNs: int
    jobs: int
    route: str


class ScheduleJob(TypedDict):
    worker: int
    tokens: list[int]
    elapsedNs: int


class ScheduleReport(TypedDict):
    goal: str
    setupNs: int
    runNs: int
    workers: list[ScheduleWorker]
    jobs: list[ScheduleJob]


class PlanResult(TypedDict):
    name: str
    median_ns: int
    p95_ns: int
    median_wait_ns: int
    trials: list[dict]


class BenchmarkReport(TypedDict):
    model: str
    revision: str
    prefix: list[int]
    prompt_length: int
    predictions: list[int]
    hits: list[int]
    verified: bool
    results: list[PlanResult]
    selected: str
    decision: str


class Declined(RamoError):
    """The caller declined the identity check or a change of terms."""


class LeaseEnded(Unavailable):
    """The permission ended. Its blocks are permanently invalid."""


def _integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"Expected an integer between {low} and {high}.")
    return value


def _identity(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", value):
        raise ProtocolError("Invalid certificate fingerprint.")
    return value


def _tokens(values):
    if not isinstance(values, (tuple, list)) or not 1 <= len(values) <= 64:
        raise ValueError("Provide 1 to 64 token IDs.")
    return [_integer(t, 0, 63) for t in values]


def _predictions(response, n):
    try:
        result = _tokens(response.get("tokens"))
    except ValueError:
        raise ProtocolError("Invalid prediction IDs.") from None
    if len(result) != n:
        raise ProtocolError("Expected one prediction for every prefix.")
    return result


def _goal(value):
    if not isinstance(value, str) or value not in GOALS:
        raise ValueError("Choose speed, capacity or throughput.")
    return value


def _count(value):
    if type(value) is not int or value < 0:
        raise ProtocolError("Expected a nonnegative integer in the agent response.")
    return value


def _hardware(value, *, local=False):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ProtocolError("Invalid hardware information.")
    result = {}
    for key in (("os", "arch", "cpu", "gpu") if local else ("os", "arch")):
        if key in value:
            if not isinstance(value[key], str):
                raise ProtocolError("Invalid hardware label.")
            result[key] = value[key]
    for key in ("threads", "totalMiB", "availableMiB"):
        if key in value:
            result[key] = _count(value[key])
    return result


def _metrics(value):
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ProtocolError("Invalid list of route measurements.")
    result = []
    for row in value:
        if (not isinstance(row, dict) or not isinstance(row.get("link"), str)
                or type(row.get("selected")) is not bool):
            raise ProtocolError("Invalid route measurement.")
        item = dict(link=row["link"], selected=row["selected"], samples=_count(row.get("samples")))
        for key in ("rttMs", "p95Ms", "mibPerSec"):
            number = row.get(key)
            if type(number) not in (int, float) or not 0 <= number < math.inf:
                raise ProtocolError("Invalid route timing or throughput.")
            item[key] = number
        result.append(item)
    return tuple(result)


def _schedule_report(value, jobs, providers, local, goal):
    if (not isinstance(value, dict) or value.get("goal") != goal
            or not isinstance(value.get("workers"), list) or not value["workers"]
            or not isinstance(value.get("jobs"), list) or len(value["jobs"]) != len(jobs)):
        raise ProtocolError("Missing or incomplete schedule report.")
    workers, results, seen = [], [], set()
    for item in value["workers"]:
        if not isinstance(item, dict) or not isinstance(item.get("route"), str):
            raise ProtocolError("Missing worker details.")
        key = item.get("provider")
        if type(key) is not int or not (-int(local) <= key < len(providers)) or key in seen:
            raise ProtocolError("Worker refers to a duplicate or unselected provider.")
        seen.add(key)
        budget = _count(item.get("budgetMiB"))
        limit = 16 if key == -1 else providers[key].terms.mib
        if not 16 <= budget <= limit:
            raise ProtocolError("Reported worker budget is outside the approved limits.")
        workers.append(ScheduleWorker(provider=key, budgetMiB=budget, route=item["route"],
                                      unitNs=_count(item.get("unitNs")), jobs=_count(item.get("jobs"))))
    counts = [0] * len(workers)
    for job, item in zip(jobs, value["jobs"]):
        if not isinstance(item, dict):
            raise ProtocolError("Invalid job result.")
        index = _count(item.get("worker"))
        if index >= len(workers):
            raise ProtocolError("Unrecognized worker index.")
        counts[index] += 1
        results.append(ScheduleJob(worker=index, tokens=_predictions(item, len(job)),
                                   elapsedNs=_count(item.get("elapsedNs"))))
    if counts != [w["jobs"] for w in workers]:
        raise ProtocolError("Worker totals do not match the returned jobs.")
    return ScheduleReport(goal=goal, setupNs=_count(value.get("setupNs")), runNs=_count(value.get("runNs")),
                          workers=workers, jobs=results)


@dataclass(frozen=True)
class Terms:
    """Request unlimited time only when trusted. Seconds is the timed fallback."""
    mib: int = 256
    seconds: int = 600
    workload: str = "blocks"
    adaptive: bool = False
    model: bool = False
    cpu: bool = False
    gpu: bool = False
    unlimited: bool = False

    def __post_init__(self):
        if type(self.unlimited) is not bool:
            raise ValueError("unlimited must be a boolean.")
        minimum = {"blocks": 1, "moe": 16, "qwen": 384, "stage": STAGE_GRANTS[0]}
        if type(self.workload) is not str or self.workload not in minimum:
            raise ValueError("Expected blocks, moe, qwen or stage.")
        compute, metal = self.workload != "blocks", self.workload in ("qwen", "stage")
        if (self.model is not compute or self.cpu is not compute or self.gpu is not metal
                or type(self.adaptive) is not bool):
            raise ValueError("Compute requires model and CPU consent. Both Qwen3 workloads require GPU consent.")
        if self.adaptive and self.workload != "moe":
            raise ValueError("Adaptive placement requires a moe grant.")
        _integer(self.mib, minimum[self.workload], MAX_GRANT_MIB)
        _integer(self.seconds, 1, 600)

    def _fields(self):
        fields = dict(mib=self.mib, seconds=self.seconds, workload=self.workload,
                      adaptive=self.adaptive, model=self.model, cpu=self.cpu)
        if self.gpu:
            fields["gpu"] = True
        if self.unlimited:
            fields["unlimited"] = True
        return fields


@dataclass(frozen=True)
class Link:
    id: str
    title: str
    address: str


@dataclass(frozen=True)
class Target:
    """One current discovery result or manual endpoint, bound to its selecting client."""
    name: str
    links: tuple[str, ...]
    _scope: object = field(repr=False)
    _peer: str = field(default="", repr=False)
    _address: str = field(default="", repr=False)
    _port: int = field(default=0, repr=False)
    app_version: str = ""
    os: str = ""
    os_version: str = ""
    protocol_version: str = ""
    compatible: bool | None = None  # Manual addresses have no announcement.


@dataclass(frozen=True)
class Grants:
    leases: tuple["Lease", ...]
    failures: tuple[tuple[Target, RamoError], ...]

    @property
    def total_mib(self):
        if not self.leases:
            return 0
        client = self.leases[0]._client
        client.refresh()
        return sum(lease.terms.mib for lease in self.leases if lease._ended is None)

    def close(self):
        for lease in self.leases:
            lease.close()


class Client:
    """Create one outbound-only private agent. Use as a context manager.

    Set persistent=True to use the computer identity enabled in Ramo.
    Set reconnect=True as well to skip comparison for a paired certificate
    when the provider still trusts this computer.
    """

    def __init__(self, agent=None, *, persistent=False, reconnect=False):
        if type(persistent) is not bool:
            raise ValueError("Choose a temporary identity or this computer's Ramo identity.")
        if type(reconnect) is not bool or (reconnect and not persistent):
            raise ValueError("Reconnecting to verified providers requires this computer's Ramo identity.")
        self._reconnect = reconnect
        self._persistent = persistent
        self._owner = (os.getpid(), threading.current_thread())
        self._pipe = Pipe(agent, persistent=True) if persistent else Pipe(agent)
        self._scope = object()
        self._seq = 0
        self._selected = ()
        self._leases = {}
        self._closed = False
        self._requesting = False
        try:
            self.refresh()
            self.fingerprint = _identity(self._screen.get("fingerprint"))
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _check(self):
        if self._owner != (os.getpid(), threading.current_thread()):
            raise Unavailable("Use the client only from its original process and thread.")
        if self._closed:
            raise Unavailable("The client has closed.")

    def close(self):
        if self._closed:
            return
        self._check()
        self._closed = True
        for lease in self._leases.values():
            lease._ended = "Client closed."
        self._leases.clear()
        self._pipe.close()

    def _check_mode(self, screen):
        # Check every reply. A shared certificate never grants the SDK the
        # desktop's control channel, pairing records or existing leases.
        if (screen.get("callerPersistent", False) is not self._persistent
                or screen.get("sdkComputer", False) is not self._persistent
                or self._persistent and screen.get("supportsReconnect") is not True):
            raise ProtocolError("The agent did not confirm the requested identity. Update Ramo and the SDK together.")
        if self._persistent and (screen.get("known") != [] or not {"persistent", "offer", "incoming"} <= screen.keys()):
            raise ProtocolError("Expected a private outbound agent without desktop pairing records.")
        if (screen.get("persistent", False) is not False or screen.get("offer", False) is not False
                or screen.get("incoming") is not None or self._seq == 1 and screen["outgoings"]):
            raise ProtocolError("Expected a new outbound-only agent.")

    def _send(self, op, **fields):
        self._check()
        self._seq += 1
        try:
            reply = self._pipe.exchange(dict(op=op, seq=self._seq, **fields))
            if not isinstance(reply, dict) or type(reply.get("seq")) is not int or reply["seq"] != self._seq:
                raise ProtocolError("Unexpected response sequence. Check the agent version.")
            screen = reply.get("screen")
            if not isinstance(screen, dict) or "outgoings" not in screen:
                raise ProtocolError("The agent does not support this SDK.")
            self._check_mode(screen)
            if self._seq > 1 and screen.get("fingerprint") != self.fingerprint:
                raise ProtocolError("The local identity changed during the session.")
            sessions = screen["outgoings"] or []
            if not isinstance(sessions, list) or len(sessions) > 8:
                raise ProtocolError("Invalid provider list.")
            if self._persistent and any(s.get("caller") != "sdk" or s.get("known") is not True for s in sessions):
                raise ProtocolError("This provider is not paired for SDK use. Check the saved devices in Ramo.")
            self._rows = {s["id"]: s for s in sessions}
            if len(self._rows) != len(sessions) or not all(isinstance(k, str) and k for k in self._rows):
                raise ProtocolError("Invalid provider list.")
            self._screen = screen
            ended = screen.get("ended") or {}
            for key, lease in list(self._leases.items()):
                if key not in self._rows:
                    lease._ended = ended.get(key) or "Provider session ended."
                    del self._leases[key]
                elif not lease._matches(self._rows[key]):
                    raise ProtocolError("Provider identity or terms changed during the lease.")
        except (KeyError, TypeError, AttributeError) as exc:
            self.close()
            raise ProtocolError("Malformed agent response.") from exc
        except BaseException:
            self.close()
            raise
        if reply.get("error"):
            raise RamoError(reply["error"])
        return reply

    def refresh(self):
        """Poll once and retire the handles for lost providers."""
        self._send("snapshot")
        return tuple(self._leases.values())

    def reset(self):
        """Close all grants, stop browsing and clear the trusted link selection."""
        self._send("reset")
        self._scope = object()
        self._selected = ()

    @property
    def hardware(self) -> Hardware:
        """Local CPU, memory and display hints. No discovery or compute is started."""
        self.refresh()
        return _hardware(self._screen.get("hardware"), local=True)

    @property
    def budget(self):
        """Live local headroom in MiB, before any user-selected ceiling."""
        self.refresh()
        raw = self._screen.get("budget")
        if not isinstance(raw, dict):
            raise Unavailable("Use a matching Ramo agent with live memory budgets.")
        keys = ("totalMiB", "availableMiB", "reserveMiB", "lowMiB", "recommendedMiB", "maximumMiB")
        b = {key: _count(raw.get(key)) for key in keys}
        if (b["availableMiB"] > b["totalMiB"] or not
                b["lowMiB"] <= b["recommendedMiB"] <= b["maximumMiB"] <= min(
                    MAX_GRANT_MIB, max(0, b["availableMiB"] - b["reserveMiB"]))):
            raise ProtocolError("Inconsistent local memory budget.")
        return b

    @property
    def links(self):
        self.refresh()
        return tuple(Link(l["id"], l["title"], l["address"]) for l in self._screen["links"] or [])

    @property
    def total_mib(self):
        return sum(l.terms.mib for l in self.refresh())

    def select(self, links, *, browse=False):
        if self._requesting or self._leases:
            raise RamoError("Close current requests and leases before changing links.")
        if not isinstance(links, (list, tuple)) or not links or type(browse) is not bool:
            raise ValueError("Select one or more trusted link IDs.")
        if not set(links) <= {l.id for l in self.links}:
            if self._persistent:
                raise ValueError("Select this network in Ramo and keep Browse nearby on.")
            raise ValueError("Unknown link.")
        self._send("configure", links=list(dict.fromkeys(links)), browse=browse, offer=False, limit=1024)
        self._scope = object()
        self._selected = tuple(l["id"] for l in self._screen["links"] or [] if l["enabled"])
        if set(links) != set(self._selected):
            raise Unavailable("One or more links are unavailable.")

    def discover(self, seconds=2, *, include_incompatible=False):
        """Return available peers. Version and OS fields are unverified hints."""
        if type(include_incompatible) is not bool:
            raise ValueError("Choose whether to include incompatible providers.")
        if not self._screen.get("browse"):
            raise RamoError("Select trusted links with browse=True first.")
        _integer(seconds, 0, 30)
        time.sleep(seconds)
        self.refresh()
        return tuple(Target(p["name"], tuple(p["links"]), self._scope, p["id"],
                            app_version=p.get("appVersion", ""), os=p.get("os", ""),
                            os_version=p.get("osVersion", ""), protocol_version=p.get("protocolVersion", ""),
                            compatible=p.get("compatible") is True)
                     for p in self._screen["peers"] or []
                     if p["available"] and (include_incompatible or p.get("compatible") is True))

    def capacity_snapshot(self, target: Target, *, link: str, fingerprint: str) -> CapacitySnapshot:
        """Read one opted-in provider's current memory limits without requesting a grant.

        Use a discovered target and a previously verified provider fingerprint.
        This measurement is advisory. Admission always checks live capacity again.
        """
        self._check()
        if (not self._persistent or not self._reconnect or self._screen.get("sdkComputer") is not True
                or self._screen.get("supportsReconnect") is not True or self._requesting):
            raise Unavailable("Use the paired desktop SDK with reconnect enabled.")
        if (not isinstance(target, Target) or target._scope is not self._scope or not target._peer
                or target.compatible is not True or not link or link not in target.links
                or link not in self._selected):
            raise ValueError("Select a discovered compatible provider on an enabled link.")
        pin = _identity(fingerprint).upper()
        if pin == self.fingerprint.upper():
            raise ValueError("Use the paired provider's fingerprint.")
        response = self._send("capacitySnapshot", peer=target._peer, link=link, fingerprint=pin)
        data = response.get("capacity")
        if data is None:
            raise Unavailable("No capacity reading. Check both versions and the provider's diagnostics setting.")
        fields = {"availableMiB", "reserveMiB", "maximumMiB", "limitMiB"}
        if (not isinstance(data, dict) or set(data) != fields | {"pressure"} or type(data["pressure"]) is not bool
                or any(type(data[k]) is not int or not 0 <= data[k] <= 1 << 30 for k in fields)
                or not 512 <= data["reserveMiB"] <= 1 << 27 or not 1 <= data["limitMiB"] <= MAX_GRANT_MIB):
            raise ProtocolError("Invalid capacity snapshot.")
        expected = min(MAX_GRANT_MIB, max(0, data["availableMiB"] - data["reserveMiB"]))
        if data["maximumMiB"] != (0 if data["pressure"] else expected):
            raise ProtocolError("Inconsistent capacity snapshot.")
        return data.copy()

    def request_update(self, target: Target, *, link: str, fingerprint: str) -> str:
        """Ask one trusted provider to check for a signed update and relaunch Ramo.

        The provider chooses the release. "accepted" only confirms the request
        was queued. "busy" and "cooldown" leave it unqueued. No automatic retry.
        """
        self._check()
        if (not self._persistent or not self._reconnect or self._screen.get("sdkComputer") is not True
                or self._screen.get("supportsReconnect") is not True or self._requesting):
            raise Unavailable("Use the paired desktop SDK with reconnect enabled.")
        if (not isinstance(target, Target) or target._scope is not self._scope or not target._peer
                or target._address or target._port or target.compatible is not True
                or not link or link not in target.links or link not in self._selected):
            raise ValueError("Select a discovered compatible provider on an enabled link.")
        pin = _identity(fingerprint).upper()
        if pin == self.fingerprint.upper():
            raise ValueError("Use the paired provider's fingerprint.")
        response = self._send("requestUpdate", peer=target._peer, link=link, fingerprint=pin)
        status = response.get("updateStatus")
        if status is None:
            raise Unavailable("No update status. Check both versions and the provider's update permission.")
        if status not in ("accepted", "busy", "cooldown"):
            raise ProtocolError("Invalid update status.")
        return status

    def manual(self, link, address, port):
        self._check()
        if link not in self._selected:
            raise ValueError("Select this trusted link first.")
        if not isinstance(address, str) or len(address) > 256:
            raise ValueError("Enter a numeric local IP address.")
        ipaddress.ip_address(address)
        return Target(address, (link,), self._scope, _address=address, _port=_integer(port, 1, 65535))

    def local(self, tokens: Tokens, *, model: bool, cpu: bool) -> list[int]:
        """Run the fixed model locally. Both permissions must be explicitly true."""
        terms = Terms(16, 60, workload="moe", model=model, cpu=cpu)
        ids = _tokens(tokens)
        return _predictions(self._send("local", tokens=ids, **terms._fields()), len(ids))

    def _providers(self, providers, workload, allow_empty=False):
        if not isinstance(providers, (tuple, list)) or len(providers) > 8 or not (providers or allow_empty):
            raise ValueError("Select up to eight distinct providers. Only local runs allow an empty list.")
        chosen = tuple(providers)
        keys = set()
        for lease in chosen:
            if not isinstance(lease, Lease) or lease._client is not self:
                raise ValueError("Use leases from this client only.")
            lease._check()
            if lease._key in keys:
                raise ValueError("Each provider may appear only once.")
            if lease.terms.workload != workload:
                raise RamoError(f"Every provider needs an active {workload} grant.")
            keys.add(lease._key)
        if chosen:
            self.refresh()
            for lease in chosen:
                lease._check()
        return chosen

    def allocate(self, size, providers, *, goal="capacity") -> "Block":
        """Place one complete block on a selected storage lease."""
        goal = _goal(goal)
        leases = self._providers(providers, "blocks")
        size = _integer(size, 1, max(lease.terms.mib for lease in leases) * MIB)
        reply = self._send("place", workload="blocks", providers=[lease._key for lease in leases],
                           size=size, goal=goal)
        index, key = reply.get("provider"), reply.get("block")
        if (type(index) is not int or not 0 <= index < len(leases)
                or type(key) is not int or key <= 0 or size > leases[index].terms.mib * MIB):
            raise ProtocolError("Invalid provider or block placement.")
        leases[index]._check()
        return Block(leases[index], key, size)

    def schedule(self, jobs, providers, *, model: bool, cpu: bool, local: bool = True,
                 goal="speed") -> ScheduleReport:
        """Schedule independent prefixes on the approved CPUs and return results in input order."""
        if model is not True or cpu is not True or type(local) is not bool:
            raise ValueError("Explicit model and CPU consent and a Boolean local option are required.")
        goal = _goal(goal)
        if not isinstance(jobs, (list, tuple)) or not 1 <= len(jobs) <= 64:
            raise ValueError("Provide 1 to 64 independent token sequences.")
        inputs = [_tokens(job) for job in jobs]
        leases = self._providers(providers, "moe", allow_empty=local)
        reply = self._send("schedule", workload="moe", model=True, cpu=True, local=local,
                           providers=[lease._key for lease in leases], jobs=inputs, goal=goal)
        return _schedule_report(reply.get("schedule"), inputs, leases, local, goal)

    def _wait(self, predicate):
        deadline = time.monotonic() + 70
        while not predicate():
            if time.monotonic() >= deadline:
                raise Unavailable("Timed out waiting for the provider.")
            time.sleep(0.15)
            self.refresh()

    def request(self, target, terms, *, verify, accept=None, link=""):
        """Verify the certificate, reusing a trusted desktop pairing only with reconnect=True."""
        self._check()
        if not isinstance(target, Target) or target._scope is not self._scope:
            raise ValueError("This target belongs to another client or link selection.")
        if target.compatible is False:
            raise RamoError("This provider uses an incompatible Ramo protocol.")
        if not isinstance(terms, Terms) or not callable(verify):
            raise ValueError("Supply Terms and a fingerprint verification callback.")
        if self._requesting or (link and link not in target.links):
            raise RamoError("A request is in progress or this route is unavailable.")
        if len(self.refresh()) >= 8:
            raise RamoError("Up to eight simultaneous providers are supported.")
        before = set(self._rows)
        self._requesting = True
        key = None
        try:
            reuse = self._reconnect and self._screen.get("supportsReconnect") is True
            fields = terms._fields()
            if reuse:
                fields["reconnect"] = True
            if target._peer:
                self._send("request", peer=target._peer, link=link, **fields)
            else:
                self._send("manual", address=target._address, port=target._port,
                           link=target.links[0], **fields)
            self._wait(lambda: not self._screen["connecting"])
            fresh = set(self._rows) - before
            if len(fresh) != 1:
                raise Unavailable(self._screen.get("notice") or "No provider responded.")
            key = fresh.pop()
            row = self._rows[key]
            pin = _identity(row["fingerprint"])
            if row["state"] != "verify" or not _matches(row, pin, terms):
                raise ProtocolError("Invalid initial review.")
            if any(l.fingerprint == pin for l in self._leases.values()):
                raise RamoError("This provider is already active.")
            verified = (reuse and row.get("reconnect") is True and row.get("known") is True
                        and row.get("caller") == "sdk" and row.get("route") in target.links
                        and (not link or row["route"] == link) and (not target._peer or row.get("peer") == target._peer))
            if not verified and verify(self.fingerprint, pin) is not True:
                raise Declined("Identity comparison declined.")
            self._send("confirm", id=key, **terms._fields())
            while True:
                self._wait(lambda: key not in self._rows or self._rows[key]["state"] != "waiting")
                if key not in self._rows:
                    raise Unavailable((self._screen.get("ended") or {}).get(key)
                                      or self._screen.get("notice") or "The provider declined.")
                row = self._rows[key]
                if row["state"] == "active" and _matches(row, pin, terms):
                    unlimited = row.get("unlimited", False)
                    if (type(unlimited) is not bool or type(row.get("trusted", False)) is not bool or
                            (unlimited and (not terms.unlimited or not row.get("trusted") or row["remaining"] != 0))):
                        raise ProtocolError("Unexpected open-ended grant.")
                    lease = Lease(self, key, pin, replace(terms, unlimited=unlimited),
                                  trusted=row.get("trusted", False))
                    self._leases[key] = lease
                    return lease
                if row["state"] != "offer" or not accept:
                    raise Declined("Provider terms changed without approval.")
                unlimited = row.get("unlimited", False)
                if type(unlimited) is not bool or (unlimited and
                        (not terms.unlimited or row.get("trusted") is not True)):
                    raise ProtocolError("Unexpected open-ended offer.")
                offer = replace(terms, mib=row["mib"], seconds=row["seconds"], unlimited=unlimited)
                if (offer.mib > terms.mib or offer.seconds > terms.seconds
                        or (offer.mib == terms.mib and offer.seconds == terms.seconds)
                        or not _matches(row, pin, offer)):
                    raise ProtocolError("Unexpected change to the requested limits or workload.")
                if accept(terms, offer) is not True:
                    raise Declined("Reduced offer declined.")
                self._send("accept", id=key, **offer._fields())
                terms, accept = offer, None
        finally:
            self._requesting = False
            if not self._closed and key in self._rows and key not in self._leases:
                try:
                    self._send("close", id=key)
                except RamoError:
                    if key in self._rows:
                        raise

    def request_many(self, targets, terms, *, verify, accept=None, partial=False):
        """Open independent grants. In all mode, roll back this batch on any failure."""
        if not 1 <= len(targets) <= 8 or type(partial) is not bool:
            raise ValueError("Select between one and eight providers.")
        requests = [terms] * len(targets) if isinstance(terms, Terms) else terms
        if (not isinstance(requests, (list, tuple)) or len(requests) != len(targets)
                or not all(isinstance(item, Terms) for item in requests)):
            raise ValueError("Pass shared Terms or one set of Terms per provider.")
        leases, failures = [], []
        try:
            for target, request in zip(targets, requests):
                try:
                    leases.append(self.request(target, request, verify=verify, accept=accept))
                except RamoError as exc:
                    if not partial or self._closed or isinstance(exc, ProtocolError):
                        raise
                    failures.append((target, exc))
            self.refresh()
            if not partial and any(lease._ended for lease in leases):
                raise LeaseEnded("A grant ended before the batch was complete.")
            return Grants(tuple(leases), tuple(failures))
        except BaseException:
            for lease in leases:
                lease.close()
            raise


def _matches(row, pin, terms):
    return (row["fingerprint"] == pin and row["mib"] == terms.mib
            and row["seconds"] == terms.seconds and row["adaptive"] is terms.adaptive
            and row["workload"] == terms.workload)


class Lease:
    def __init__(self, client, key, pin, terms, *, trusted=False):
        self._client, self._key = client, key
        self.fingerprint, self.terms = pin, terms
        self.trusted = trusted
        self._ended = None

    def _matches(self, row):
        return (row["state"] == "active" and _matches(row, self.fingerprint, self.terms)
                and row.get("trusted", False) is self.trusted
                and row.get("unlimited", False) is self.terms.unlimited
                and (not self.terms.unlimited or row["remaining"] == 0))

    def _check(self):
        if self._ended is not None or self._client._leases.get(self._key) is not self:
            raise LeaseEnded(self._ended or "This lease is invalid.")
        self._client._check()

    def _call(self, op, **fields):
        self._check()
        try:
            result = self._client._send(op, id=self._key, **fields)
        except ProtocolError:
            raise
        except RamoError:
            self._check()
            raise
        self._check()
        return result

    def _snapshot(self):
        self._check()
        self._client.refresh()
        self._check()
        return self._client._rows[self._key]

    @property
    def hardware(self) -> Hardware:
        """Provider information disclosed after approval, if supported."""
        return _hardware(self._snapshot().get("hardware"))

    @property
    def metrics(self) -> tuple[LinkMetric, ...]:
        """Route measurements collected when this lease first uses a data connection."""
        return _metrics(self._snapshot().get("metrics"))

    def probe(self) -> LinkMetric:
        """Attach an empty, approved stage and return its selected route measurement.

        Reuses the initial measurements for an already attached connection.
        No weights or activations are sent.
        """
        if self.terms.workload != "stage":
            raise RamoError("This probe requires an approved decoder stage.")
        self._call("probeStage")
        return self._stage_measurement()

    def _stage_measurement(self):
        self._check()
        row = self._client._rows[self._key]
        selected = [m for m in _metrics(row.get("metrics")) if m["selected"]]
        if len(selected) != 1 or _count(row.get("used")) != 0:
            raise ProtocolError("Expected an empty stage with one selected route.")
        metric = selected[0]
        if (not metric["link"] or metric["link"] != row.get("route")
                or metric["samples"] not in (3, 21) or metric["mibPerSec"] <= 0
                or not 0 < metric["rttMs"] <= metric["p95Ms"]):
            raise ProtocolError("Incomplete stage route measurement.")
        return metric

    def status(self):
        row = self._snapshot()
        return dict(remaining=row["remaining"], used=row["used"], route=row["route"],
                    unlimited=self.terms.unlimited, trusted=self.trusted)

    def close(self):
        if self._ended is None:
            self._check()
            try:
                self._client._send("close", id=self._key)
            except RamoError:
                if self._client._closed or self._ended is None:
                    raise
            self._client._leases.pop(self._key, None)
            self._ended = self._ended or "Lease closed."

    def allocate(self, size):
        if self.terms.workload != "blocks":
            raise RamoError("A compute grant cannot store blocks.")
        size = _integer(size, 1, self.terms.mib * MIB)
        key = self._call("allocate", size=size).get("block")
        if type(key) is not int or key <= 0:
            raise ProtocolError("Invalid block identifier.")
        return Block(self, key, size)

    def predict(self, tokens: Tokens) -> list[int]:
        if self.terms.workload != "moe":
            raise RamoError("A memory grant cannot run a model.")
        ids = _tokens(tokens)
        return _predictions(self._call("predict", tokens=ids), len(ids))

    def benchmark(self, repetitions: int = 3) -> BenchmarkReport:
        if self.terms.workload != "moe":
            raise RamoError("A memory grant cannot run a model.")
        result = self._call("benchmark", repetitions=_integer(repetitions, 1, 20)).get("report")
        if (not isinstance(result, dict) or result.get("verified") is not True
                or result.get("model") != "ramo-mini-moe-v1" or not result.get("results")):
            raise ProtocolError("Missing or unverified benchmark report.")
        if not isinstance(result["results"], list) or any(
                not isinstance(plan, dict) or not isinstance(plan.get("trials"), list)
                or len(plan["trials"]) != repetitions for plan in result["results"]):
            raise ProtocolError("The benchmark did not report the requested repetitions for each plan.")
        return result


class Block:
    """Append sequentially. The provider publishes the block only when full."""

    def __init__(self, lease, key, size):
        self._lease, self._key = lease, key
        self.size, self.written, self._released = size, 0, False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()

    @property
    def lease(self):
        return self._lease

    def _check(self):
        self._lease._check()
        if self._released:
            raise RamoError("Block released.")

    def write(self, data):
        self._check()
        view = memoryview(data).cast("B")
        _integer(len(view), 1, self.size - self.written)
        for start in range(0, len(view), CHUNK):
            piece = view[start:start + CHUNK]
            self._lease._call("write", block=self._key, offset=self.written, size=len(piece),
                              data=base64.b64encode(piece).decode("ascii"))
            self.written += len(piece)

    def chunks(self, offset=0, size=None):
        self._check()
        if self.written != self.size:
            raise RamoError("Finish the write before reading.")
        _integer(offset, 0, self.size - 1)
        remaining = self.size - offset if size is None else _integer(size, 1, self.size - offset)
        while remaining:
            self._check()
            count = min(CHUNK, remaining)
            reply = self._lease._call("read", block=self._key, offset=offset, size=count)
            try:
                data = base64.b64decode(reply["data"], validate=True)
            except (KeyError, ValueError, TypeError, binascii.Error):
                raise ProtocolError("Invalid read payload.") from None
            if len(data) != count:
                raise ProtocolError("Truncated or oversized read.")
            offset += count
            remaining -= count
            yield data

    def read(self, offset=0, size=None):
        return b"".join(self.chunks(offset, size))

    def release(self):
        if not self._released and self._lease._ended is None:
            self._lease._call("release", block=self._key)
            self._released = True
