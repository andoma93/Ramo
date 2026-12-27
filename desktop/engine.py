"""Private child process transport shared by the Windows and Linux windows."""

import json
import queue
import re
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

MAX_MIB = 65536


@dataclass(frozen=True)
class Budget:
    """Local estimates from the latest agent snapshot. Never infer an approval limit."""

    maximum: int = 0
    reserve: int = 0
    low: int = 0
    recommended: int = 0

    @classmethod
    def read(cls, snapshot):
        data = snapshot.get("budget") or {}
        values = tuple(data.get(key) for key in ("maximumMiB", "reserveMiB", "lowMiB", "recommendedMiB"))
        if not all(type(v) is int and v >= 0 for v in values):
            return cls()
        maximum, reserve, low, recommended = values
        if not low <= recommended <= maximum or not reserve:
            return cls()
        return cls(min(maximum, MAX_MIB), reserve, min(low, MAX_MIB), min(recommended, MAX_MIB))

    def risk(self, value):
        if not self.maximum:
            return "Unavailable"
        if value > self.maximum:
            return "Over budget"
        if value <= self.low:
            return "Low risk"
        if value <= self.recommended:
            return "Moderate risk"
        return "High risk"


def binaries():
    base = Path(sys._MEIPASS) if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1] / "dist"
    suffix = ".exe" if sys.platform == "win32" else ""
    return tuple(base / (name + suffix) for name in ("ramo-agent", "ramo-worker"))


class Agent:
    def __init__(self):
        agent, worker = binaries()
        if not agent.is_file() or not worker.is_file():
            raise FileNotFoundError("Ramo requires both the agent and the memory worker.")
        self.child = subprocess.Popen(
            [str(agent)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.updates = queue.Queue(maxsize=32)
        self.commands = queue.Queue(maxsize=32)
        self.closed = threading.Event()
        self.closing = threading.Event()
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._write, daemon=True).start()

    def _read(self):
        try:
            with self.child.stdout as stream:
                while not self.closed.is_set():
                    line = stream.readline(4 * 1024 * 1024)
                    if not line.endswith(b"\n"):
                        break
                    data = json.loads(line.decode("utf-8"))
                    if not isinstance(data, dict):
                        break
                    if not self.closing.is_set():
                        self.updates.put(data, timeout=2)
        except (ValueError, OSError, queue.Full):
            pass
        finally:
            self.closed.set()

    def _write(self):
        try:
            with self.child.stdin as stream:
                while not self.closed.is_set():
                    if self.closing.is_set() and self.commands.empty():
                        break
                    command = self.commands.get()
                    if command is None:
                        return
                    stream.write(json.dumps(command, ensure_ascii=False).encode("utf-8") + b"\n")
                    stream.flush()
        except (OSError, ValueError):
            self.closed.set()

    def send(self, command):
        if self.closing.is_set() or self.closed.is_set():
            raise BrokenPipeError
        try:
            self.commands.put_nowait(command)
        except queue.Full:
            self.closed.set()
            raise BrokenPipeError from None

    def close(self):
        if self.closing.is_set():
            return
        # Stop accepting new commands, then flush earlier Apply or Stop all
        # commands in order before closing stdin. Keep draining stdout to EOF.
        self.closing.set()
        try:
            while True:
                self.updates.get_nowait()
        except queue.Empty:
            pass
        try:
            self.commands.put_nowait(None)
        except queue.Full:
            pass  # The writer checks for an empty queue while closing.
        try:
            self.child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait()
        finally:
            self.closed.set()


def number(value, maximum):
    if not re.fullmatch(r"[0-9]{1,6}", str(value)) or not 1 <= int(value) <= maximum:
        raise ValueError(f"Enter a whole number from 1 to {maximum}.")
    return int(value)


def fingerprint(value):
    """Format the whole identity for comparison. Never display a shortened ID."""
    if not isinstance(value, str) or not re.fullmatch("[0-9A-Fa-f]{64}", value):
        raise ValueError("Missing or invalid fingerprint.")
    return "\n".join(" ".join(value[i:i + 4].upper() for i in range(j, j + 32, 4))
                     for j in (0, 32))


def decision(op, session, checked, limit, mib=None, seconds=None, *, model=False, cpu=False, adaptive=False,
             remember=False, persistent=False, trust=False):
    if not session or session["state"] != {"confirm": "verify", "allow": "pending", "accept": "offer"}[op]:
        raise ValueError("The request is no longer available.")
    fingerprint(session["fingerprint"])
    if op in ("allow", "confirm") and not session["known"] and not checked:
        raise ValueError("Compare the full fingerprints on both computers before continuing.")
    command = {"op": op, "id": session["id"]}
    if trust:
        if remember is not True or trust is not True:
            raise ValueError("Trust requires explicit ongoing approval.")
        command["trust"] = True
    if remember:
        if session.get("caller") == "temporary":
            raise ValueError("A temporary requester can only use Allow once.")
        if op != "allow" or persistent is not True or not session.get("route"):
            raise ValueError("Ongoing access needs a saved local identity and a verified link.")
        command["remember"] = True
    if op == "allow":
        if limit <= 0:
            raise ValueError("No memory is available for approval.")
        command.update(mib=number(mib, min(MAX_MIB, limit, session["mib"])),
                       seconds=number(seconds, min(600, session["seconds"])))
    workload = session.get("workload", "")
    if workload not in ("", "moe", "blocks"):
        raise ValueError("Unknown workload.")
    if workload:
        command["workload"] = workload
    if workload == "moe":
        if not (model and cpu) or adaptive != session["adaptive"]:
            raise ValueError("Approve the model, CPU and any requested expert moves separately.")
        if command.get("mib", session["mib"]) < 16:
            raise ValueError("This model needs at least 16 MiB.")
        command.update(model=True, cpu=True, adaptive=adaptive)
    elif model or cpu or adaptive or session.get("adaptive"):
        raise ValueError("Memory grants cannot include computation.")
    return command


def reconnect_confirmation(request, session, state):
    """Only repeat the exact action just requested for an agent-verified trusted peer."""
    if (not request or not request.get("id") or request["id"] != session.get("requestID")
            or session.get("state") != "verify" or session.get("reconnect") is not True
            or session.get("known") is not True or state.get("persistent") is not True
            or state.get("accessError") or state.get("retryAccess") or session.get("unlimited")
            or state.get("fingerprint") == session.get("fingerprint")):
        return None
    if not any(person["fingerprint"] == session["fingerprint"] and person.get("blocked") is False
               for person in state.get("known") or []):
        return None
    route = session.get("route")
    if not route or not any(link["id"] == route and link["enabled"] is True for link in state.get("links") or []):
        return None
    if request["op"] == "manual":
        if request.get("link") != route:
            return None
    elif request["op"] == "request":
        if (state.get("browse") is not True or not request.get("peer") or request["peer"] != session.get("peer")
                or request.get("link") not in ("", route)):
            return None
        if not any(peer["id"] == request["peer"] and peer.get("available") is True
                   and peer.get("compatible") is True and route in (peer.get("links") or [])
                   for peer in state.get("peers") or []):
            return None
    else:
        return None
    if (request["mib"] != session.get("mib") or request["seconds"] != session.get("seconds")
            or request.get("workload", "") != session.get("workload", "")
            or request.get("adaptive", False) is not session.get("adaptive", False)
            or request.get("unlimited", False) is not session.get("requestedUnlimited", False)):
        return None
    try:
        return decision("confirm", session, checked=False, limit=0, model=request.get("model", False),
                        cpu=request.get("cpu", False), adaptive=request.get("adaptive", False))
    except ValueError:
        return None
