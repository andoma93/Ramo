"""Small offline fixtures for an explicitly built, installed Ramo MLX extension.

Run with the target environment's python -I -B sdk/tests/test_native_mlx.py.
"""

import importlib.util
import mmap
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest


if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class NativeMLXTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if (not importlib.util.find_spec("ramo")
                or not importlib.util.find_spec("ramo._ramo_native")):
            raise unittest.SkipTest("Build the installed SDK's optional C++ extension first.")
        import mlx.core as mx
        import numpy as np
        from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU
        from ramo import _native

        cls.module, cls.mx, cls.np = _native, mx, np
        rng = np.random.default_rng(42)
        cls.x = mx.array(rng.standard_normal((1, 1, 2048)), mx.bfloat16)
        cls.reference = SwitchGLU(64, 64, 1)
        dst = SwitchGLU(64, 64, 1)
        buffers, tensors, spans = [], [], []
        # Three source experts, two reusable slots. Use offsets and read-only
        # storage like the real streamed model, without a checkpoint.
        with tempfile.TemporaryFile() as f:
            f.write(b"fixture")
            for name in ("gate_proj", "up_proj", "down_proj"):
                rows, width = (2048, 768) if name == "down_proj" else (768, 2048)
                source = QuantizedSwitchLinear(64, 64, 1, bias=False)
                target = QuantizedSwitchLinear(64, 64, 1, bias=False)
                for key in ("weight", "scales", "biases"):
                    if key == "weight":
                        values = mx.array(rng.integers(0, 2**32, (3, rows, width // 8), dtype=np.uint32))
                    else:
                        values = mx.array(rng.uniform(-0.003, 0.003, (3, rows, width // 64)), mx.bfloat16)
                    source[key] = values
                    length = values.nbytes // 3
                    spans.append((f.tell(), length))
                    f.write(np.asarray(values.view(mx.uint8)).tobytes())
                    table = np.zeros((2, length), np.uint8)
                    buffers.append(table)
                    tensor = mx.from_dlpack(table).view(values.dtype).reshape(2, *values.shape[1:])
                    target[key] = tensor
                    tensors.append(tensor)
                cls.reference[name], dst[name] = source, target
            f.flush()
            cls.data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        cls.addClassCleanup(cls.data.close)
        cls.bank = SimpleNamespace(bank=dst, count=3, spans=[(cls.data, p, n) for p, n in spans],
                                   pool=SimpleNamespace(buffers=buffers, tensors=tensors))
        mx.eval(tensors, cls.x)

    def test_exact_single_position_and_split_batches(self):
        mx, np = self.mx, self.np
        native = self.module.bind(self.bank)
        for pair in ((2, 0), (1, 2)):
            native.read({pair[0]: 0, pair[1]: 1})
            for k in range(1, 9):
                mapping = np.array([[[i % 2 for i in range(k)]]], dtype=np.uint32)
                route = mx.array([[[pair[i % 2] for i in range(k)]]], mx.uint32)
                expected = self.reference(self.x, route)
                actual = native.run(self.x, mapping)
                self.assertEqual(actual.shape, (1, 1, k, 2048))
                self.assertEqual(actual.dtype, mx.bfloat16)
                self.assertTrue(mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item())
        # The class cleanup closes this mapping once all nine exports are gone.
        with self.assertRaises(BufferError):
            self.data.close()

    def packed_span(self):
        size = sum(n for _, _, n in self.bank.spans)
        with tempfile.TemporaryFile() as f:
            # Use a nonzero layer offset and end the last row at EOF.
            f.seek(16_384)
            for expert in range(self.bank.count):
                for data, start, n in self.bank.spans:
                    pos = start + expert * n
                    f.write(data[pos:pos + n])
            f.flush()
            packed = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.addCleanup(packed.close)
        return packed, 16_384, size

    def test_packed_rows_match_all_nine_planes_and_metal_results(self):
        mx, np = self.mx, self.np
        ordinary = self.module.bind(self.bank)
        span = self.packed_span()
        # No fallback source. Only the single packed layer is available.
        layer = SimpleNamespace(bank=self.bank.bank, pool=self.bank.pool, count=3, packed_span=span)
        native = self.module.bind(layer)
        for pair in ((2, 0), (1, 2)):
            fresh = {pair[0]: 0, pair[1]: 1}
            ordinary.read(fresh)
            expected = [table.copy() for table in layer.pool.buffers]
            for table in layer.pool.buffers:
                table.fill(0)
            native.read(fresh)
            for table, rows in zip(layer.pool.buffers, expected):
                self.assertTrue(np.array_equal(table, rows))
            mapping = np.array([[[1, 0]]], np.uint32)
            route = mx.array([[[pair[1], pair[0]]]], mx.uint32)
            wanted = self.reference(self.x, route)
            actual = native.run(self.x, mapping)
            self.assertTrue(mx.array_equal(actual.view(mx.uint16), wanted.view(mx.uint16)).item())
        with self.assertRaises(BufferError):
            span[0].close()
        del native
        span[0].close()

    def test_packed_rejects_bad_offsets_strides_and_assignments(self):
        data, start, size = self.packed_span()
        layer = SimpleNamespace(**vars(self.bank))
        for bad in ((data, start), (data, start, size, 1), [data, start, size],
                    (data, -1, size), (data, 2**64, size), (data, start + 1, size),
                    (data, start, False), (data, start, 0), (data, start, size - 1),
                    (data, start, size + 1), (bytearray(8), 0, 1)):
            layer.packed_span = bad
            with self.assertRaises((ValueError, OverflowError)):
                self.module.bind(layer)
        layer.packed_span = data, start, size
        native = self.module.bind(layer)
        native.read({0: 0, 1: 1})
        before = [t.copy() for t in layer.pool.buffers]
        for bad in ({2: 0, 1: 0}, {2: 0, 3: 1}, {2: 0, 1: 2}):
            with self.assertRaises(ValueError):
                native.read(bad)
        for a, b in zip(layer.pool.buffers, before):
            self.assertTrue(self.np.array_equal(a, b))
        del native
        data.close()  # Partial registrations must have released their exports too.

    def test_invalid_assignments_write_nothing(self):
        native = self.module.bind(self.bank)
        native.read({0: 0, 1: 1})
        before = [t.copy() for t in self.bank.pool.buffers]
        for invalid in ({2: 0, 1: 0}, {2: 0, 3: 1}, {2: 0, 1: 2}, {-1: 0}, {False: 1}):
            with self.assertRaises((ValueError, OverflowError)):
                native.read(invalid)
        for a, b in zip(self.bank.pool.buffers, before):
            self.assertTrue(self.np.array_equal(a, b))

    def test_rejects_bad_routes_and_inputs(self):
        mx, np = self.mx, self.np
        native = self.module.bind(self.bank)
        for slots in ([], [0] * 9, [2], [2**32 - 1]):
            with self.assertRaises(ValueError):
                native.run(self.x, np.array([[slots]], dtype=np.uint32))
        good = np.zeros((1, 1, 1), np.uint32)
        with self.assertRaises(TypeError):
            native.run(self.x, good.astype(np.float32))
        for bad in (self.x.astype(mx.float32), mx.broadcast_to(self.x, (1, 2, 2048))):
            with self.assertRaises(ValueError):
                native.run(bad, good)

    def test_bad_span_or_nonshared_destination_cannot_bind(self):
        native = self.module._load()
        pool = self.bank.pool
        spans = self.bank.spans.copy()
        spans[-1] = self.data, len(self.data), spans[-1][2]
        with self.assertRaises(ValueError):
            native.Bank(spans, pool.buffers, pool.tensors, 3)
        tables = pool.buffers.copy()
        tables[0] = tables[0].copy()
        with self.assertRaises(ValueError):
            native.Bank(self.bank.spans, tables, pool.tensors, 3)


if __name__ == "__main__":
    unittest.main()
