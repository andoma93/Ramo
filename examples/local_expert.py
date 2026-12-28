"""Local IPC control for the Qwen3 benchmark, independent of discovery and grants.

Supply the executable in a trusted RamoExpert.app. The helper receives the
same binary frames as a provider, including ordinary opcode 3 for timed calls.
It receives neither a model path nor the requester's environment.
"""

import base64
import binascii
import os
from pathlib import Path
import select
import struct
import subprocess
from threading import RLock
import time

from ramo import ProtocolError, Unavailable
from ramo._expert_wire import CHUNK, LAYOUTS, MAX_ROWS


_LAYOUT = LAYOUTS[2]
_BANK_BYTES = _LAYOUT.bank_bytes
_HEADER = struct.Struct(">BI")
_START_NS = 30_000_000_000
_STEP_NS = 25_000_000_000


def _plan(remaining, body):
    """Validate the next transition before touching the pipe."""
    if remaining is None:
        if body == b"\x01\x02":
            return _BANK_BYTES, 1
    elif remaining:
        size = min(CHUNK, remaining)
        if body[:1] == b"\x02" and len(body) == 1 + size:
            return remaining - size, 1
    elif body == b"\x04":
        return None, 1
    elif len(body) >= 2 and body[0] in (3, 7):
        rows = body[1]
        if 1 <= rows <= MAX_ROWS and len(body) == 2 + _LAYOUT.request_bytes(rows):
            return 0, 1 + rows * _LAYOUT.width * 2
    raise ProtocolError("Invalid Qwen3 expert transition or payload size.")


def _transfer(stream, buffer, deadline, *, write=False):
    """Bound even partial writes, using one deadline for the entire exchange."""
    fd = stream.fileno()
    pending = memoryview(buffer)
    while pending:
        left = deadline - time.monotonic_ns()
        if left <= 0:
            raise Unavailable("Local expert helper timed out.")
        try:
            n = os.write(fd, pending) if write else os.readv(fd, [pending])
        except BlockingIOError:
            select.select([] if write else [fd], [fd] if write else [], [], left / 1e9)
            continue
        if not n:
            raise Unavailable("Local expert helper stopped.")
        pending = pending[n:]
    return buffer


class LocalExpert:
    """One local helper and at most one bank. Serialize all frame exchanges."""

    def __init__(self, executable):
        self._path = Path(executable).absolute()
        self._child = self._remaining = None
        self._lock = RLock()

    def __enter__(self):
        if self._child is not None:
            raise Unavailable("The local expert helper is already active.")
        path = self._path
        if (path.parts[-4:] != ("RamoExpert.app", "Contents", "MacOS", "ramo-expert")
                or not path.is_file() or path.resolve() != path or not os.access(path, os.X_OK)):
            raise Unavailable("Select the executable in a trusted local RamoExpert.app.")
        try:
            self._child = subprocess.Popen(
                [str(path)], cwd="/", env={}, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, bufsize=0, close_fds=True)
            for stream in (self._child.stdin, self._child.stdout):
                os.set_blocking(stream.fileno(), False)
            if _transfer(self._child.stdout, bytearray(1), time.monotonic_ns() + _START_NS) != b"\x01":
                raise ProtocolError("Local expert helper failed to initialize.")
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            child, self._child = self._child, None
            self._remaining = None
            if child is None:
                return
            child.stdin.close()
            child.stdout.close()
            try:
                child.wait(timeout=1)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=2)

    def status(self):
        with self._lock:
            return {"used": _BANK_BYTES if self._remaining is not None else 0}

    def _call(self, op, *, data):
        with self._lock:
            if self._child is None or self._child.poll() is not None:
                self.close()
                raise Unavailable("Local expert helper is unavailable.")
            if op != "expert" or type(data) is not str or len(data) > 4 * ((CHUNK + 3) // 3):
                raise ProtocolError("Expected a bounded expert command.")
            try:
                body = base64.b64decode(data, validate=True)
            except (ValueError, binascii.Error):
                raise ProtocolError("Invalid expert command encoding.") from None
            remaining, expected = _plan(self._remaining, body)
            try:
                reply = self._exchange(body, expected)
                self._remaining = remaining
                return {"data": base64.b64encode(reply).decode("ascii")}
            except BaseException:
                # A partially written or unread frame cannot be retried.
                self.close()
                raise

    def _exchange(self, body, expected):
        timed = body[0] == 7
        if timed:
            body = b"\x03" + body[1:]
        start = time.monotonic_ns()
        deadline = start + _STEP_NS
        _transfer(self._child.stdin, _HEADER.pack(0xA7, len(body)) + body, deadline, write=True)
        header = _transfer(self._child.stdout, bytearray(_HEADER.size), deadline)
        if _HEADER.unpack(header) != (0xA7, expected):
            raise ProtocolError("Unexpected local expert reply shape.")
        reply = _transfer(self._child.stdout, bytearray(expected), deadline)
        elapsed = time.monotonic_ns() - start
        if reply[0] != 1:
            raise ProtocolError("Missing local expert acknowledgement.")
        if not 0 < elapsed <= _STEP_NS:
            raise Unavailable("Invalid local helper duration.")
        if timed:
            # The local control has no network hop. Its two intervals coincide.
            reply[1:1] = struct.pack(">QQ", elapsed, elapsed)
        return reply
