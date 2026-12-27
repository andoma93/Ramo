"""Small synthetic layouts. Exercise real slots without opening a checkpoint."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class Projection(dict):
    bits = 4


class TaggedSwitch(dict):
    """Expose the input token, selected global expert and precision in every result."""

    def __call__(self, x, indices):
        import mlx.core as mx

        gate = self["gate_proj"]
        tags = mx.take(gate["weight"][:, 0, 0], indices, axis=0).astype(mx.int32)
        return x[..., None, :] + tags[..., None] + gate.bits * 1000


class LayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import mlx.core as mx
            import numpy as np
            from ramo import _layout, _mlx
        except ImportError as exc:
            raise unittest.SkipTest("Optional MLX dependencies unavailable.") from exc
        cls.mx, cls.np, cls.layout, cls.mlx = mx, np, _layout, _mlx

    def setUp(self):
        # The synthetic switch needs no quantization kernels or GPU dispatch.
        stream = self.mx.stream(self.mx.cpu)
        stream.__enter__()
        self.addCleanup(stream.__exit__, None, None, None)

    def bank(self, layer=0, bits=4, ids=range(128)):
        """Only one 64-column row per projection. Each plane has a byte prefix."""
        mx, np = self.mx, self.np
        bank = self.mlx._CachedExperts.__new__(self.mlx._CachedExperts)
        bank.bank = TaggedSwitch()
        bank.layer, bank.count, bank.size = layer, len(ids), 0
        bank.fields, bank.spans = [], []
        bank.fused = bank.native_enabled = False
        bank.advice = bank.kernel = bank.native = bank.observe = bank.predictor = None
        for name in ("gate_proj", "up_proj", "down_proj"):
            proj = Projection()
            proj.bits = bits
            bank.bank[name] = proj
            for key, width, dtype in (("weight", 2 * bits, mx.uint32),
                                      ("scales", 1, mx.bfloat16), ("biases", 1, mx.bfloat16)):
                payload = np.zeros((len(ids), width), dtype=np.uint32 if key == "weight" else np.uint16)
                payload[:, 0] = ids
                n = payload.nbytes // len(ids)
                bank.fields.append((proj, key, bank.size, n, (1, width), dtype, name))
                bank.spans.append((bytes(64) + payload.tobytes(), 64, n))
                bank.size += n
        return bank

    def backend(self, *banks):
        layers = [SimpleNamespace(mlp=SimpleNamespace(switch_mlp=bank)) for bank in banks]
        return SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=layers)),
                               _asynchronous=False, _budget=None)

    def mixed(self, bits):
        # Full IDs are odd, packed cold IDs are even and noncontiguous.
        cold = self.bank(bits=bits, ids=range(0, 128, 2))
        lookup = [-1 if i % 2 else i // 2 for i in range(128)]
        return SimpleNamespace(bits=bits, hot=64, cold=64, spans=[cold.spans], lookup=[lookup])

    def check_route(self, bank, route, low_bits=4):
        mx, np = self.mx, self.np
        ids = np.asarray([route], dtype=np.uint32)
        x = np.arange(ids.shape[1] * 2, dtype=np.int32).reshape(1, -1, 2)
        result = bank(mx.array(x), mx.array(ids))
        precision = np.where(ids % 2, 4, low_bits)
        expected = x[:, :, None, :] + (1000 * precision + ids)[..., None]
        np.testing.assert_array_equal(np.asarray(result), expected)

    def test_budget_fits_each_precision_and_caps_hot_working_set(self):
        for hot in (1, 32, 64, 127):
            full_min, low_min = 9 * hot, 7 * (128 - hot)
            minimum = full_min + low_min
            with self.assertRaises(MemoryError):
                self.layout.split_budget(minimum - 1, 9, 7, hot)
            self.assertEqual(self.layout.split_budget(minimum, 9, 7, hot), (full_min, low_min))
            for budget in (minimum + 1, 4000, 100000):
                full, low = self.layout.split_budget(budget, 9, 7, hot)
                self.assertEqual(full + low, budget)
                self.assertGreaterEqual(low, low_min)
                self.assertGreaterEqual(full, full_min)
                self.assertLessEqual(full, 48 * full_min)

    def test_direct_shares_all_read_only_source_planes_including_offsets(self):
        bank = self.bank()
        direct = self.layout.DirectBank(bank)
        self.addCleanup(bank._drop)
        for field, (data, offset, n) in zip(bank.fields, bank.spans):
            proj, key, _, _, shape, dtype, _ = field
            actual = proj[key]
            self.assertEqual(actual.shape, (128, *shape))
            self.assertEqual(actual.dtype, dtype)
            original = self.np.frombuffer(data, self.np.uint8, n * bank.count, offset)
            view = self.np.asarray(actual.view(self.mx.uint8)).reshape(-1)
            self.assertTrue(self.np.shares_memory(original, view))
            self.assertFalse(original.flags.writeable)
            self.np.testing.assert_array_equal(original, view)
        self.check_route(direct, [[127, 2, 0], [1, 2, 1]])
        self.assertEqual(direct.accesses, 6)

    def test_direct_rejects_writable_or_copied_sources(self):
        bank = self.bank()
        data, offset, n = bank.spans[0]
        bank.spans[0] = (bytearray(data), offset, n)
        with self.assertRaises(ValueError):
            self.layout.DirectBank(bank)
        bank.spans[0] = (data, offset, n)
        with patch.object(self.layout.mx, "from_dlpack", side_effect=lambda a, **kw: self.mx.array(a.copy())):
            with self.assertRaises(ValueError):
                self.layout.DirectBank(bank)

    def test_direct_reserves_budget_and_releases_bindings(self):
        first, second = self.bank(), self.bank(layer=1)
        backend = self.backend(first, second)
        layout = self.layout.ExpertLayout(backend, mapped=1)
        with self.assertRaises(MemoryError):
            layout.allocate(backend, 32)
        self.assertIsNone(layout.high)
        with patch.object(self.layout, "snapshot", return_value={"pressure_level": 1}):
            high = layout.allocate(backend, 33)
        try:
            self.assertEqual(high.cache.capacity + first.size * first.count, 33 * self.layout.MIB)
            self.check_route(layout.bound[0], [[7, 17, 8]])
            self.check_route(layout.bound[1], [[7, 17, 8]])
            stats = layout.stats()
            self.assertEqual(stats["hits"], 3)
            self.assertEqual(stats["misses"], 3)
            self.assertEqual(stats["resident_bytes"], first.size * 128 + second.size * 3)
            self.assertEqual(layout.counters()["mapped_routes"], 3)
        finally:
            layout.release()
        self.assertEqual(high.buffers, [])
        self.assertEqual(layout.counters()["mapped_routes"], 3)
        self.assertEqual(layout.stats()["evictions"], 3)
        for layer, bank in zip(layout.layers, (first, second)):
            self.assertIs(layer.mlp.switch_mlp, bank)
            self.assertTrue(all(key not in proj for proj, key, *_ in bank.fields))

    def test_mixed_routes_restore_input_and_expert_order_for_both_precisions(self):
        for bits in (2, 3):
            with self.subTest(bits=bits):
                backend = self.backend(self.bank())
                layout = self.layout.ExpertLayout(backend, mixed=self.mixed(bits))
                layout.allocate(backend, 32)
                try:
                    bank = layout.bound[0]
                    self.assertEqual(bank.full.bank["gate_proj"].bits, 4)
                    self.assertEqual(bank.cold.bank["gate_proj"].bits, bits)
                    for route in ([[9, 1, 127]], [[126, 0, 2]], [[6, 1, 2, 7, 6]],
                                  [[127, 8, 1], [4, 9, 0], [8, 8, 3]]):
                        self.check_route(bank, route, low_bits=bits)
                    self.assertEqual(layout.counters(), dict(mapped_routes=0, mixed_routes=20, low_routes=11))
                    self.assertLessEqual(layout.stats()["peak_bytes"], 32 * self.layout.MIB)
                finally:
                    layout.release()

    def test_mixed_rejects_invalid_routes_and_inconsistent_plane_size(self):
        bank = self.bank()
        backend, mixed = self.backend(bank), self.mixed(3)
        layout = self.layout.ExpertLayout(backend, mixed=mixed)
        layout.allocate(backend, 32)
        try:
            x = self.mx.array([[[0, 1]]])
            for ids in ([], [-1], [0, 128]):
                with self.assertRaises(ValueError):
                    layout.bound[0](x, self.mx.array([[ids]], dtype=self.mx.int32))
            self.assertEqual(layout.stats()["resident_bytes"], 0)
            self.assertEqual(layout.counters()["mixed_routes"], 0)
        finally:
            layout.release()
        data, pos, n = mixed.spans[0][0]
        mixed.spans[0][0] = (data, pos, n + 4)
        with self.assertRaises(ValueError):
            self.layout._cold_layout(bank, mixed)

    def test_release_drains_both_pools_and_preserves_counters_after_resize(self):
        bank = self.bank()
        backend = self.backend(bank)
        layout = self.layout.ExpertLayout(backend, mixed=self.mixed(3))
        layout.allocate(backend, 32)
        pools, cold = (layout.high, layout.low), layout.bound[0].cold
        layout.bound[0](self.mx.array([[[0, 1]]]), self.mx.array([[[3, 4, 3, 8]]]))
        before, routes = layout.stats(), layout.counters()
        layout.release()
        for pool in pools:
            self.assertIsNone(pool.pending)
            self.assertEqual(pool.buffers, [])
            self.assertEqual(pool.tensors, [])
        self.assertTrue(all(key not in proj for proj, key, *_ in cold.fields))
        self.assertIs(layout.layers[0].mlp.switch_mlp, bank)
        layout.allocate(backend, 33)
        try:
            self.assertEqual(layout.counters(), routes)
            after = layout.stats()
            self.assertEqual(after["misses"], before["misses"])
            self.assertEqual(after["evictions"], 3)
            self.assertEqual(after["resident_bytes"], 0)
            self.assertEqual(after["peak_bytes"], before["peak_bytes"])
            self.check_route(layout.bound[0], [[3, 4]], low_bits=3)
            self.assertEqual(layout.stats()["misses"], before["misses"] + 2)
        finally:
            layout.release()
