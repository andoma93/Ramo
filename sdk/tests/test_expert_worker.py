"""Local binary framing and tiny, deterministic MLX expert computation."""

import io
import os
import struct
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

SDK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK))

from ramo._expert_wire import CHUNK, LAYOUTS
from ramo._expert_worker import Provider, run


def frame(body):
    return b"\xa7" + struct.pack(">I", len(body)) + body


class FramingTest(unittest.TestCase):
    @patch("ramo._expert_worker.Provider")
    def test_exact_frames(self, provider):
        body = b"\x02" + bytes(CHUNK)
        provider.return_value.handle.return_value = b"\x01"
        out = io.BytesIO()
        run(io.BytesIO(frame(body)), out)
        provider.return_value.handle.assert_called_once_with(body)
        self.assertEqual(out.getvalue(), b"\x01" + frame(b"\x01"))

    @patch("ramo._expert_worker.Provider")
    def test_invalid_framing(self, provider):
        for data in (b"\xa7", frame(b""), frame(b"x")[:-1], b"\0" + frame(b"x")[1:],
                     frame(bytes(CHUNK + 2))):
            with self.assertRaises(ValueError):
                run(io.BytesIO(data), io.BytesIO())
        provider.return_value.handle.assert_not_called()
        for reply in (b"", bytes(CHUNK + 2)):
            provider.return_value.handle.return_value = reply
            with self.assertRaises(ValueError):
                run(io.BytesIO(frame(b"x")), io.BytesIO())

    def test_catalog_bounds(self):
        self.assertEqual(LAYOUTS[1].bank_bytes, 221184)
        self.assertEqual(LAYOUTS[2].bank_bytes, 339738624)
        self.assertEqual(max(n for _, _, _, n in LAYOUTS[2].tensors()), 96 * 1024**2)


class ExpertWorkerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import mlx.core as mx
            import numpy as np
            from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU
        except ImportError as exc:
            raise unittest.SkipTest("Optional MLX dependencies unavailable.") from exc
        if not mx.metal.is_available():
            raise unittest.SkipTest("Metal unavailable.")
        cls.mx, cls.np = mx, np
        cls.layout = layout = LAYOUTS[1]
        cls.bank = SwitchGLU(layout.width, layout.inner, layout.count)
        rng = np.random.default_rng(42)
        tensors = []
        for name in ("gate_proj", "up_proj", "down_proj"):
            projection = QuantizedSwitchLinear(64, 64, 1, bias=False)
            weights = rng.uniform(-0.1, 0.1, (layout.count, layout.width, layout.inner))
            values = mx.quantize(mx.array(weights, dtype=mx.bfloat16), group_size=64, bits=4)
            projection.weight, projection.scales, projection.biases = values
            cls.bank[name] = projection
            tensors.extend(np.asarray(value.view(mx.uint8)).tobytes() for value in values)
        cls.upload = b"\x02" + b"".join(tensors)

    def vectors(self, rows):
        mx, np, layout = self.mx, self.np, self.layout
        rng = np.random.default_rng(rows)
        x = mx.array(rng.normal(size=(1, rows, layout.width)), dtype=mx.bfloat16)
        ids = mx.array([[[(i + 7) % 8, i % 8] for i in range(rows)]], dtype=mx.uint32)
        p = mx.array([[[0.25, 0.75]] * rows], dtype=mx.bfloat16)
        y = (self.bank(x, ids) * p[..., None]).sum(axis=-2).astype(mx.bfloat16)

        def raw(tensor):
            return np.asarray(tensor.view(mx.uint8)).tobytes()

        return (bytes([3, rows]) + raw(x) + raw(ids.astype(mx.uint8)) + raw(p), b"\x01" + raw(y))

    def load(self, provider):
        self.assertEqual(provider.handle(b"\x01\x01"), b"\x01")
        self.assertEqual(provider.handle(self.upload), b"\x01")

    def test_decode_and_sorted_prefill_match_mlx_lm(self):
        provider = Provider()
        self.assertEqual(len(self.upload), self.layout.bank_bytes + 1)
        for rows in (1, 32):
            self.load(provider)
            body, expected = self.vectors(rows)
            self.assertNotEqual(expected[1:], bytes(len(expected) - 1))
            self.assertEqual(provider.handle(body), expected)
            self.assertEqual(provider.handle(body), expected)
            self.assertEqual(provider.handle(b"\x04"), b"\x01")
            for name, key, _, _ in self.layout.tensors():
                self.assertNotIn(key, provider.bank[name])
            with self.assertRaises(ValueError):
                provider.handle(body)

    def test_chunks_cross_tensor_boundaries(self):
        provider = Provider()
        provider.handle(b"\x01\x01")
        # Exercise the multi-frame path without allocating the large bank.
        step = 16381
        with patch("ramo._expert_worker.CHUNK", step):
            for offset in range(1, len(self.upload), step):
                part = self.upload[offset:offset + step]
                self.assertEqual(provider.handle(b"\x02" + part), b"\x01")
        self.assertIsNone(provider.buffer)
        body, expected = self.vectors(4)
        self.assertEqual(provider.handle(body), expected)

    def test_invalid_transitions_and_corrupt_weights(self):
        provider = Provider()
        for body in (b"", b"\x01\x03", b"\x01\x01\0", self.upload, b"\x04", b"\x03\x01"):
            with self.assertRaises(ValueError):
                provider.handle(body)
        provider.handle(b"\x01\x01")
        for body in (b"\x04", b"\x01\x01", b"\x03\x01", self.upload[:-1], self.upload + b"\0"):
            with self.assertRaises(ValueError):
                provider.handle(body)
        for index in (1, 2):
            damaged = bytearray(self.upload)
            offset = 1 + sum(n for _, _, _, n in list(self.layout.tensors())[:index])
            damaged[offset:offset+2] = b"\x80\x7f"
            provider = Provider()
            provider.handle(b"\x01\x01")
            with self.assertRaises(ValueError):
                provider.handle(bytes(damaged))
            self.assertIsNone(provider.layout)
            self.assertIsNone(provider.buffer)

    def test_invalid_routes_and_inputs(self):
        provider = Provider()
        self.load(provider)
        valid, _ = self.vectors(1)
        for body in (b"\x03", b"\x03\0", b"\x03\x21" + bytes(self.layout.request_bytes(33)),
                     valid + b"\0", valid[:-1], valid[:2] + b"\xc0\x7f" + valid[4:],
                     valid[:-6] + b"\x08\0" + valid[-4:], valid[:-6] + b"\x07\x07" + valid[-4:],
                     valid[:-4] + b"\0\0\0\0", valid[:-4] + b"\x80\x7f\0\0",
                     valid[:-4] + b"\x80\xbf\0\x40"):
            with self.assertRaises(ValueError):
                provider.handle(body)

    def test_nonfinite_result_rejected(self):
        provider = Provider()
        self.load(provider)
        body, _ = self.vectors(1)
        provider.bank = lambda x, ids: self.mx.full((1, 1, 2, self.layout.width), float("inf"))
        with self.assertRaises(ValueError):
            provider.handle(body)

    def test_binary_process(self):
        body, expected = self.vectors(1)
        data = b"".join(map(frame, (b"\x01\x01", self.upload, body, b"\x04")))
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        result = subprocess.run([sys.executable, "-B", "-m", "ramo._expert_worker"],
                                cwd=SDK, env=env, input=data, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, b"\x01" + frame(b"\x01") * 2 + frame(expected) + frame(b"\x01"))


if __name__ == "__main__":
    unittest.main()
