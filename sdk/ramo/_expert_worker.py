"""Private provider for one approved Qwen3 expert bank over a local binary pipe."""

import os
import struct
import sys

from ._expert_wire import CHUNK, LAYOUTS, MAX_ROWS

_HEADER = struct.Struct(">BI")
_MARKER = 0xA7
_OK = b"\x01"


def _finite(bits):
    # BF16 infinities and NaNs both have all eight exponent bits set.
    if ((bits & 0x7F80) == 0x7F80).any():
        raise ValueError("Non-finite BF16 values.")


class Provider:
    def __init__(self):
        import mlx.core as mx
        import numpy as np
        from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU

        if not mx.metal.is_available() or sys.byteorder != "little":
            raise RuntimeError("The MLX expert worker requires Apple silicon and Metal.")
        mx.set_cache_limit(32 * 1024**2)
        self.mx, self.np = mx, np
        # SwitchGLU derives all dimensions from the quantized tensors. Avoid
        # constructing a full set of random, unquantized weights on startup.
        self.bank = SwitchGLU(64, 64, 1)
        for name in ("gate_proj", "up_proj", "down_proj"):
            self.bank[name] = QuantizedSwitchLinear(64, 64, 1, bias=False, group_size=64, bits=4)
        self.layout = None
        self.remaining = 0
        self.buffer = None

    def _release(self):
        for name, key, _, _ in self.layout.tensors():
            self.bank[name].pop(key, None)
        self.layout = self.buffer = self.fields = None
        self.remaining = 0
        self.mx.synchronize()
        self.mx.clear_cache()

    def _install(self):
        mx, np = self.mx, self.np
        name, key, shape, _ = self.field
        if key == "weight":
            value = mx.array(np.frombuffer(self.buffer, dtype=np.uint32))
        else:
            bits = np.frombuffer(self.buffer, dtype=np.uint16)
            _finite(bits)
            value = mx.array(bits).view(mx.bfloat16)
        value = value.reshape(shape)
        mx.eval(value)
        self.bank[name][key] = value
        self.buffer = None

    def _upload(self, data):
        if not self.remaining or len(data) != min(CHUNK, self.remaining):
            raise ValueError("Expected the next complete bank chunk.")
        # A chunk may span multiple projections. Allocate exactly one staging
        # tensor (at most 96 MiB) and drop it before starting the next one.
        while data:
            if self.buffer is None:
                self.field = next(self.fields)
                self.buffer = bytearray(self.field[3])
                self.offset = 0
            n = min(len(data), len(self.buffer) - self.offset)
            memoryview(self.buffer)[self.offset:self.offset + n] = data[:n]
            self.offset += n
            if self.offset == len(self.buffer):
                self._install()
            self.remaining -= n
            data = data[n:]

    def _forward(self, body):
        layout, mx, np = self.layout, self.mx, self.np
        rows = body[1] if len(body) >= 2 else 0
        if not 1 <= rows <= MAX_ROWS or len(body) != 2 + layout.request_bytes(rows):
            raise ValueError("Invalid expert input dimensions.")
        count = rows * layout.width
        slots = rows * layout.top
        offset = 2 + count * 2
        x = np.frombuffer(body, np.uint16, count, 2).reshape(1, rows, layout.width)
        ids = np.frombuffer(body, np.uint8, slots, offset).reshape(1, rows, layout.top)
        scores = np.frombuffer(body, np.uint16, slots, offset + slots).reshape(ids.shape)
        _finite(x)
        _finite(scores)
        if (ids >= layout.count).any() or (np.diff(np.sort(ids, axis=-1), axis=-1) == 0).any():
            raise ValueError("Invalid expert selection.")
        # Only the validation copy is widened. Keep the original BF16 values
        # and slot order for the same reduction as the local MLX-LM layer.
        p = (scores.astype(np.uint32) << 16).view(np.float32)
        if (p < 0).any() or (p > 1).any() or (np.abs(p.sum(axis=-1) - 1) > 0.01).any():
            raise ValueError("Expected normalized routing probabilities.")
        y = self.bank(mx.array(x).view(mx.bfloat16), mx.array(ids, dtype=mx.uint32))
        scores = mx.array(scores).view(mx.bfloat16)
        y = (y * scores[..., None]).sum(axis=-2).astype(mx.bfloat16)
        if y.shape != x.shape:
            raise ValueError("Unexpected expert output dimensions.")
        bits = np.asarray(y.view(mx.uint16))
        _finite(bits)
        return _OK + bits.tobytes()

    def handle(self, body: bytes) -> bytes:
        if not body or len(body) > CHUNK + 1:
            raise ValueError("Invalid request length.")
        if body[0] == 1 and len(body) == 2 and self.layout is None and body[1] in LAYOUTS:
            self.layout = LAYOUTS[body[1]]
            self.remaining = self.layout.bank_bytes
            self.fields = iter(self.layout.tensors())
        elif body[0] == 2 and self.remaining:
            try:
                self._upload(memoryview(body)[1:])
            except Exception:
                self._release()
                raise
        elif self.layout is not None and not self.remaining:
            if body[0] == 3:
                return self._forward(body)
            if body == b"\x04":
                self._release()
            else:
                raise ValueError("Expected a forward or release request.")
        else:
            raise ValueError("Invalid expert bank transition.")
        return _OK


def run(source, channel):
    provider = Provider()
    channel.write(_OK)
    channel.flush()
    while header := source.read(_HEADER.size):
        if len(header) != _HEADER.size:
            raise ValueError("Incomplete expert header.")
        marker, size = _HEADER.unpack(header)
        if marker != _MARKER or not 1 <= size <= CHUNK + 1:
            raise ValueError("Invalid expert frame.")
        body = source.read(size)
        if len(body) != size:
            raise ValueError("Incomplete expert frame.")
        reply = provider.handle(body)
        if not 1 <= len(reply) <= CHUNK + 1:
            raise ValueError("Invalid expert reply length.")
        channel.write(_HEADER.pack(_MARKER, len(reply)))
        channel.write(reply)
        channel.flush()


if __name__ == "__main__":
    # Keep native library output off the agent pipe, including during import.
    with os.fdopen(os.dup(1), "wb") as channel:
        os.dup2(2, 1)
        try:
            run(sys.stdin.buffer, channel)
        except Exception:
            # The agent revokes the grant on EOF. Never log inputs or paths.
            raise SystemExit(1) from None
