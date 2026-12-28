"""One fixed expert bank or decoder stage on a separately approved MLX peer."""

import base64
import binascii
import time

from ._expert_wire import CHUNK, LAYOUTS, MAX_ROWS, STAGE_CONTEXT, STAGE_GRANTS, StageLayout
from .client import Lease, ProtocolError, RamoError, _integer


def _read(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ProtocolError("Incomplete expert payload.")
    return data


class RemoteExperts:
    """Counters for payload bytes and round trips. Excludes framing and TLS."""

    def __init__(self, lease: Lease):
        self._lease = lease
        self._layout = None
        self.bytes_written = self.sent_bytes = self.received_bytes = self.calls = 0
        self.upload_ms = self.compute_ms = 0.0
        self.provider_ns = self.socket_ns = 0

    def _exchange(self, body, size=0):
        response = self._lease._call("expert", data=base64.b64encode(body).decode("ascii"))
        encoded = response.get("data")
        try:
            if not isinstance(encoded, str):
                raise ValueError
            raw = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            raise ProtocolError("Invalid expert response encoding.") from None
        if len(raw) != 1 + size or raw[0] != 1:
            raise ProtocolError("Unexpected expert response.")
        return raw[1:]

    def _upload(self, stream, identifier):
        if self._layout is not None or type(identifier) is not int or identifier not in LAYOUTS:
            raise ProtocolError("Unexpected expert layout.")
        self._transfer(stream, LAYOUTS[identifier], bytes((1, identifier)))

    def _transfer(self, stream, layout, init):
        if self._lease.status()["used"] != 0:
            raise RamoError("The expert grant is already occupied.")
        self._layout = layout
        self._exchange(init)
        total = self._layout.bank_bytes
        while self.bytes_written < total:
            chunk = _read(stream, min(total - self.bytes_written, CHUNK))
            self._exchange(b"\x02" + chunk)
            self.bytes_written += len(chunk)
        if self._lease.status()["used"] != total:
            raise ProtocolError("The provider did not reserve the expected bank.")

    def _evaluate(self, stream, rows, *, timed=False):
        _integer(rows, 1, MAX_ROWS)
        return self._forward(stream, rows, bytes((7 if timed else 3, rows)), timed=timed)

    def _forward(self, stream, rows, header, *, timed=False):
        if self._layout is None or self.bytes_written != self._layout.bank_bytes:
            raise ProtocolError("Missing remote expert bank.")
        data = _read(stream, self._layout.request_bytes(rows))
        start = time.perf_counter()
        raw = self._exchange(header + data, rows * self._layout.width * 2 + (16 if timed else 0))
        self.compute_ms += (time.perf_counter() - start) * 1000
        if timed:
            provider = int.from_bytes(raw[:8], "big")
            socket = int.from_bytes(raw[8:16], "big")
            if not (0 < provider <= 25_000_000_000 and provider <= socket <= 34_000_000_000):
                raise ProtocolError("Invalid expert timing data.")
            raw = raw[16:]
        # Reject infinities and NaNs before admitting peer results into the model.
        if any((hi & 127) == 127 and lo & 128 for lo, hi in zip(raw[::2], raw[1::2])):
            raise ProtocolError("Non-finite expert result.")
        self.calls += 1
        if timed:
            self.provider_ns += provider
            self.socket_ns += socket
        self.sent_bytes += len(data)
        self.received_bytes += len(raw)
        return raw

    def _release(self):
        if self._layout is None:
            return
        try:
            self._exchange(b"\x04")
            if self._lease.status()["used"] != 0:
                raise ProtocolError("The provider did not release its expert bank.")
        except BaseException:
            self._lease.close()
            raise
        finally:
            self._layout = None


class RemoteStage(RemoteExperts):
    """Consecutive Qwen3 decoder layers with a single in-order sequence per grant."""

    def __init__(self, lease, layers):
        super().__init__(lease)
        self.layers = _integer(layers, 1, len(STAGE_GRANTS))
        if lease.terms.mib < STAGE_GRANTS[layers - 1]:
            raise RamoError("This grant is too small for the requested stage.")
        self._offset = 0

    def _upload(self, stream, identifier):
        if self._layout is not None or type(identifier) is not int or identifier != self.layers:
            raise ProtocolError("Unexpected decoder stage layout.")
        self._transfer(stream, StageLayout(identifier), bytes((5, identifier)))

    def _evaluate(self, stream, request):
        if not isinstance(request, list) or len(request) != 2:
            raise ProtocolError("Missing stage position.")
        rows, offset = request
        if (type(rows) is not int or not 1 <= rows <= MAX_ROWS or type(offset) is not int
                or offset not in (0, self._offset) or offset + rows > STAGE_CONTEXT):
            raise ProtocolError("Invalid stage position or context length.")
        raw = self._forward(stream, rows, bytes((6, rows)) + offset.to_bytes(2, "big"))
        self._offset = offset + rows
        return raw
