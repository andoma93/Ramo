"""One fixed expert bank on a separately approved MLX peer."""

import base64
import binascii
import time

from ._expert_wire import CHUNK, LAYOUTS, MAX_ROWS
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
        if self._lease.status()["used"] != 0:
            raise RamoError("The expert grant is already occupied.")
        self._layout = LAYOUTS[identifier]
        self._exchange(bytes((1, identifier)))
        total = self._layout.bank_bytes
        while self.bytes_written < total:
            chunk = _read(stream, min(total - self.bytes_written, CHUNK))
            self._exchange(b"\x02" + chunk)
            self.bytes_written += len(chunk)
        if self._lease.status()["used"] != total:
            raise ProtocolError("The provider did not reserve the expected bank.")

    def _evaluate(self, stream, rows):
        _integer(rows, 1, MAX_ROWS)
        if self._layout is None or self.bytes_written != self._layout.bank_bytes:
            raise ProtocolError("Missing remote expert bank.")
        data = _read(stream, self._layout.request_bytes(rows))
        start = time.perf_counter()
        raw = self._exchange(bytes((3, rows)) + data, rows * self._layout.width * 2)
        self.compute_ms += (time.perf_counter() - start) * 1000
        # Reject infinities and NaNs before admitting peer results into the model.
        if any((hi & 127) == 127 and lo & 128 for lo, hi in zip(raw[::2], raw[1::2])):
            raise ProtocolError("Non-finite expert result.")
        self.calls += 1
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
