"""Small synthetic layouts. Exercise real slots without opening a checkpoint."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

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
            with mx.stream(mx.cpu):
                from ramo import _layout, _mlx
        except ImportError as exc:
            raise unittest.SkipTest("Optional MLX dependencies unavailable.") from exc
        cls.mx, cls.np, cls.layout, cls.mlx = mx, np, _layout, _mlx

    def setUp(self):
        # The synthetic switch needs no quantization kernels or GPU dispatch.
        stream = self.mx.stream(self.mx.cpu)
        stream.__enter__()
        self.addCleanup(stream.__exit__, None, None, None)
        generation = patch.object(self.mlx, "generation_stream", self.mx.default_stream(self.mx.cpu))
        generation.start()
        self.addCleanup(generation.stop)

    def bank(self, layer=0, bits=4, ids=range(128)):
        """Only one 64-column row per projection. Each plane has a byte prefix."""
        mx, np = self.mx, self.np
        bank = self.mlx._CachedExperts.__new__(self.mlx._CachedExperts)
        bank.bank = TaggedSwitch()
        bank.layer, bank.count, bank.size = layer, len(ids), 0
        bank.fields, bank.spans = [], []
        bank.fused = bank.native_enabled = False
        bank.advice = bank.kernel = bank.native = bank.observe = bank.predictor = bank.packed_span = None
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

    def packed(self, *banks):
        # Every field gets a different marker, including successive layers.
        blob = bytearray(b"synthetic header")
        offset = len(blob)
        for layer, bank in enumerate(banks):
            for expert in range(bank.count):
                for plane, field in enumerate(bank.fields):
                    tag = (layer * 71 + expert + plane * 13) % 256
                    if plane == 0:
                        blob.extend(expert.to_bytes(4, "little"))
                        blob.extend(bytes([tag]) * (field[3] - 4))
                    else:
                        blob.extend(bytes([tag]) * field[3])
        return SimpleNamespace(data=bytes(blob), offset=offset, size=banks[0].size)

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

    def test_prefill_guard_is_layer_specific_and_keeps_decode_order(self):
        first, second = self.bank(), self.bank(layer=1)
        backend = self.backend(first, second)
        layout = self.layout.ExpertLayout(backend, prefill_guard=True)
        # Scale the budget unit so two tiny banks share only 16 slots.
        with patch.object(self.layout, "MIB", first.size // 2):
            cache = layout.allocate(backend, 32).cache
        try:
            self.assertEqual((cache.slots, cache.prefill_limit), (16, 4))
            seen = []
            cache.observer = lambda layer, hits, misses, prefill, keep: seen.append((layer, prefill, keep))
            self.check_route(first, [[1, 5, 4, 0], [1, 8, 7, 9], [3, 4, 2, 1]])
            self.check_route(second, [[4, 1, 7], [9, 9, 6], [1, 6, 9]])
            self.assertEqual(seen, [(0, True, {1, 4, 2, 3}), (1, True, {9, 1, 6, 7})])
            self.assertEqual(set(cache._hot), {(layer, i) for layer, _, keep in seen for i in keep})
            self.assertEqual(cache.stats()["misses"], 14)
            self.check_route(first, [[5, 1, 5]])
            self.assertEqual(seen[-1], (0, False, None))
            self.assertIn((0, 5), cache._hot)
            self.assertEqual(cache.stats()["hits"], 2)
        finally:
            layout.release()

    def test_python_packed_reads_one_expert_span_and_charges_the_streamed_layers_only(self):
        first, second = self.bank(), self.bank(layer=1)
        backend = self.backend(first, second)
        backend._budget = True
        packed = self.packed(first, second)
        layout = self.layout.ExpertLayout(backend, mapped=1, packed=packed,
                                          reserve_round=True, prefill_guard=True)
        base = packed.offset + 128 * second.size
        expected_span = (packed.data, base, second.size)
        # The first allocation has 16 streamed slots, the second has 32.
        # Both also account for the 128 directly mapped rows.
        for attempt, (target, slots, protected) in enumerate(((288, 16, 8), (320, 32, 24))):
            second.advice = Mock() if not attempt else None
            with (patch.object(self.layout, "MIB", second.size // 2),
                  patch.object(self.layout, "snapshot", return_value={"pressure_level": 1})):
                high = layout.allocate(backend, target)
            try:
                cache = high.cache
                self.assertEqual((cache.slots, cache._protected), (slots, protected))
                self.assertEqual(cache.prefill_limit, slots // 2)
                self.assertIsNone(first.packed_span)
                self.assertEqual(second.packed_span, expected_span)
                self.assertIsNone(second.native)
                # The records must come from the pack, never the source planes.
                second.spans = []
                self.check_route(second, [[127, 3, 127, 0]])
                locations = {i: cache._cold[1, i] for i in (127, 3, 0)}
                for i, slot in locations.items():
                    for table, field in zip(high.buffers, second.fields):
                        start = base + i * packed.size + field[2]
                        self.assertEqual(table[slot].tobytes(), packed.data[start:start + field[3]])
                self.check_route(second, [[3, 0]])
                if second.advice:
                    second.advice.submit.assert_called_once_with([expected_span], locations)
                self.assertEqual(layout.stats()["misses"], 3 * (attempt + 1))
                self.assertEqual(layout.stats()["hits"], 2 * (attempt + 1))
                self.assertEqual(layout.stats()["resident_bytes"], 131 * second.size)
            finally:
                layout.release()
            self.assertIsNone(second.packed_span)
            self.assertEqual(high.buffers, [])
            self.assertEqual(layout.stats()["evictions"], 3 * (attempt + 1))

    def test_packed_group_routes_stop_under_memory_pressure(self):
        first, second = self.bank(), self.bank(layer=1)
        backend, packed = self.backend(first, second), self.packed(first, second)
        layout = self.layout.ExpertLayout(backend, packed=packed, direct_groups=1, dynamic_reserve=True)
        try:
            with (patch.object(self.layout, "MIB", first.size // 2),
                  patch.object(self.layout, "snapshot", return_value={"pressure_level": 2}),
                  self.assertRaisesRegex(MemoryError, "requires normal macOS memory pressure")):
                layout.allocate(backend, 64)
        finally:
            layout.release()

    def test_packed_group_routes_share_bytes_and_charge_their_budget(self):
        first, second = self.bank(), self.bank(layer=1)
        backend, packed = self.backend(first, second), self.packed(first, second)
        layout = self.layout.ExpertLayout(backend, packed=packed, direct_groups=1, dynamic_reserve=True)
        with (patch.object(self.layout, "MIB", first.size // 2),
              patch.object(self.layout, "snapshot", return_value={"pressure_level": 1})):
            with self.assertRaises(MemoryError):
                layout.allocate(backend, 63)
            pool = layout.allocate(backend, 64)
        try:
            self.assertEqual(pool.cache.slots, 16)
            self.assertEqual(layout.stats()["resident_bytes"], 16 * first.size)
            for i, current in enumerate(layout.bound):
                raw = self.np.frombuffer(packed.data, self.np.uint8)
                for _, key, start, n, _, dtype, name in first.fields:
                    field = current.direct[name][key]
                    data = self.np.asarray(field.view(self.mx.uint8))
                    self.assertTrue(self.np.shares_memory(raw, data))
                    for j in (0, 7):
                        at = packed.offset + (128 * i + j) * first.size + start
                        self.assertEqual(data[j].tobytes(), packed.data[at:at + n])
            self.check_route(layout.bound[0], [[0, 7, 0, 2]])
            self.check_route(layout.bound[1], [[7, 8, 127, 0]])
            self.assertEqual(pool.cache.dynamic_stats()["dynamic_rounds"], 1)
            self.assertEqual(layout.counters()["mapped_routes"], 6)
            self.assertEqual(layout.stats()["misses"], 2)
            self.check_route(layout.bound[0], [[3, 5, 9], [127, 2, 1], [4, 17, 0]])
            self.check_route(layout.bound[1], [[15, 16], [9, 21]])
            self.assertEqual(layout.stats()["misses"], 9)
            self.check_route(layout.bound[0], [[0, 1], [1, 23]])
            self.check_route(layout.bound[1], [[0, 1]])
            self.assertEqual(pool.cache.dynamic_stats()["dynamic_rounds"], 1)
            self.assertLessEqual(layout.stats()["peak_bytes"], layout.capacity)
        finally:
            layout.release()

    def test_python_packed_partial_read_and_bad_geometry_are_rejected(self):
        bank = self.bank()
        backend, packed = self.backend(bank), self.packed(bank)
        layout = self.layout.ExpertLayout(backend, packed=packed)
        packed.size += 4
        try:
            with self.assertRaises(ValueError):
                layout.allocate(backend, 32)
        finally:
            layout.release()
        self.assertIsNone(bank.packed_span)
        packed.size -= 4
        packed.data = packed.data[:-1]
        high = layout.allocate(backend, 32)
        try:
            with self.assertRaises(ValueError):
                self.check_route(bank, [[0, 127]])
            self.assertEqual(high.cache.stats()["resident_bytes"], 0)
            self.assertEqual(len(high.cache._free), high.cache.slots)
        finally:
            layout.release()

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

    def test_merge_plan_reuses_only_positions_across_layers_and_repeated_ids(self):
        first, second = self.bank(), self.bank(layer=1)
        backend = self.backend(first, second)
        backend._asynchronous = True
        layout = self.layout.ExpertLayout(backend)
        pool = layout.allocate(backend, 32)
        try:
            for i, bank in enumerate(layout.bound):
                offset = 32 * i
                self.check_route(bank, [[offset, offset + 1]])
                self.check_route(bank, [[offset + n for n in (1, 7, 1, 2, 3, 0, 0, 2)]])
                self.assertEqual(len(pool.split_routes), 1)
                self.check_route(bank, [[offset, offset + 8, offset]])
                self.assertEqual(len(pool.split_routes), 1)
            self.assertEqual(pool.cache.stats()["overlap_batches"], 4)
        finally:
            layout.release()
        self.assertFalse(pool.split_routes)

    def test_repeated_hint_elision_leaves_all_native_copies_and_resets_on_failure(self):
        bank = self.bank()
        backend = self.backend(bank)
        backend._asynchronous = True
        layout = self.layout.ExpertLayout(backend, native=True, hint_window=4096)
        native = Mock()
        bank.advice = Mock()
        with patch("ramo._native.bind", return_value=native):
            cache = layout.allocate(backend, 32).cache
            try:
                bank._read({7: 2})
                bank._read({7: 3})
                bank.advice.submit.assert_called_once_with(bank.spans, {7: 2})
                native.read.assert_called_with({7: 3}, 1, False, False)
                bank._read({7: 4, 8: 5})
                bank.advice.submit.assert_called_with(bank.spans, {8: 5})
                native.read.assert_called_with({7: 4, 8: 5}, 1, False, False)
                native.read.side_effect = ValueError("aborted read")
                with self.assertRaises(ValueError):
                    cache.resolve(0, [7], bank._read)
                native.read.side_effect = None
                slot = cache.resolve(0, [7], bank._read)[7]
                bank.advice.submit.assert_called_with(bank.spans, {7: slot})
            finally:
                layout.release()
            self.assertIsNone(cache.recent_reads)

    def test_resize_reapplies_read_options_and_forgets_per_slot_costs(self):
        bank = self.bank()
        backend = self.backend(bank)
        backend._asynchronous = True
        layout = self.layout.ExpertLayout(backend, native=True, readers=4, split_min=2,
                                          cost_aware=True, read_policy="projections", hint_window=2048)
        native = Mock()
        native.read.return_value = [25]
        with patch("ramo._native.bind", return_value=native):
            for size in (32, 33):
                cache = layout.allocate(backend, size).cache
                try:
                    self.assertEqual((cache.readers, cache.split_min, cache.cost_aware), (4, 2, True))
                    self.assertFalse(any(cache._costs))
                    slot = cache.resolve(0, [7], bank._read)[7]
                    self.assertEqual(cache.read_policy, "projections")
                    self.assertEqual(cache.hint_window, 2048)
                    native.read.assert_called_with({7: slot}, 4, True, True)
                    self.assertEqual(cache._costs[slot], 25)
                finally:
                    layout.release()
                self.assertIsNone(cache._costs)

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
