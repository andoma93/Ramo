"""Synchronous high-level API. A Client belongs to one process and one calling thread."""

import base64
import binascii
import ipaddress
import os
import re
import threading
import time
from dataclasses import dataclass, field, replace
from typing import TypedDict

from ._pipe import Pipe, ProtocolError, RamoError, Unavailable

MIB = 1024 * 1024
CHUNK = 262144
MODEL = "Ramo Mini MoE v1"
Tokens = list[int] | tuple[int, ...]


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


@dataclass(frozen=True)
class Terms:
    mib: int = 256
    seconds: int = 600
    workload: str = "blocks"
    adaptive: bool = False
    model: bool = False
    cpu: bool = False

    def __post_init__(self):
        if self.workload not in ("blocks", "moe"):
            raise ValueError("Expected blocks or moe.")
        compute = self.workload == "moe"
        if self.model is not compute or self.cpu is not compute or type(self.adaptive) is not bool:
            raise ValueError("Only moe requires explicit model and CPU consent.")
        if self.adaptive and not compute:
            raise ValueError("Adaptive placement requires a compute grant.")
        _integer(self.mib, 16 if compute else 1, 1024)
        _integer(self.seconds, 1, 600)

    def _fields(self):
        return dict(mib=self.mib, seconds=self.seconds, workload=self.workload,
                    adaptive=self.adaptive, model=self.model, cpu=self.cpu)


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
    """Create one outbound-only private agent. Use as a context manager."""

    def __init__(self, agent=None):
        self._owner = (os.getpid(), threading.current_thread())
        self._pipe = Pipe(agent)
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
            if screen.get("persistent") or screen.get("offer") or screen.get("incoming"):
                raise ProtocolError("Expected a temporary, outbound-only agent.")
            if self._seq > 1 and screen.get("fingerprint") != self.fingerprint:
                raise ProtocolError("The local identity changed during the session.")
            sessions = screen["outgoings"] or []
            if not isinstance(sessions, list) or len(sessions) > 8:
                raise ProtocolError("Invalid provider list.")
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
            raise ValueError("Unknown link.")
        self._send("configure", links=list(dict.fromkeys(links)), browse=browse, offer=False, limit=1024)
        self._scope = object()
        self._selected = tuple(l["id"] for l in self._screen["links"] or [] if l["enabled"])
        if set(links) != set(self._selected):
            raise Unavailable("One or more links are unavailable.")

    def discover(self, seconds=2):
        """Return available compatible peers. Names are unverified display hints."""
        if not self._screen.get("browse"):
            raise RamoError("Select trusted links with browse=True first.")
        _integer(seconds, 0, 30)
        time.sleep(seconds)
        self.refresh()
        return tuple(Target(p["name"], tuple(p["links"]), self._scope, p["id"])
                     for p in self._screen["peers"] or [] if p["available"] and p["compatible"])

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

    def _wait(self, predicate):
        deadline = time.monotonic() + 70
        while not predicate():
            if time.monotonic() >= deadline:
                raise Unavailable("Timed out waiting for the provider.")
            time.sleep(0.15)
            self.refresh()

    def request(self, target, terms, *, verify, accept=None, link=""):
        """Request one provider. Callbacks must explicitly return True to proceed."""
        self._check()
        if not isinstance(target, Target) or target._scope is not self._scope:
            raise ValueError("This target belongs to another client or link selection.")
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
            if target._peer:
                self._send("request", peer=target._peer, link=link, **terms._fields())
            else:
                self._send("manual", address=target._address, port=target._port,
                           link=target.links[0], **terms._fields())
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
            if verify(self.fingerprint, pin) is not True:
                raise Declined("Identity comparison declined.")
            self._send("confirm", id=key, **terms._fields())
            while True:
                self._wait(lambda: key not in self._rows or self._rows[key]["state"] != "waiting")
                if key not in self._rows:
                    raise Unavailable((self._screen.get("ended") or {}).get(key)
                                      or self._screen.get("notice") or "The provider declined.")
                row = self._rows[key]
                if row["state"] == "active" and _matches(row, pin, terms):
                    lease = Lease(self, key, pin, terms)
                    self._leases[key] = lease
                    return lease
                if row["state"] != "offer" or not accept:
                    raise Declined("Provider terms changed without approval.")
                offer = replace(terms, mib=row["mib"], seconds=row["seconds"])
                if (offer.mib > terms.mib or offer.seconds > terms.seconds or offer == terms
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
    def __init__(self, client, key, pin, terms):
        self._client, self._key = client, key
        self.fingerprint, self.terms = pin, terms
        self._ended = None

    def _matches(self, row):
        return row["state"] == "active" and _matches(row, self.fingerprint, self.terms)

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

    def status(self):
        self._check()
        self._client.refresh()
        self._check()
        row = self._client._rows[self._key]
        return {key: row[key] for key in ("remaining", "used", "route")}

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
