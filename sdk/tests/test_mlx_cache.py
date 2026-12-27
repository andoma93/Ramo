"""Numerical tests for a shared expert pool with optional local MLX dependencies."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class ExpertPoolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import mlx.core as mx
            import numpy as np
            from mlx_lm.models.switch_layers import SwitchGLU
        except ImportError as exc:
            raise unittest.SkipTest("Optional MLX dependencies unavailable.") from exc
        if not mx.metal.is_available():
            raise unittest.SkipTest("Metal unavailable.")
        cls.mx, cls.np, cls.switch_glu = mx, np, SwitchGLU

    def bank(self, layer, pool, slots, asynchronous):
        from ramo._mlx import _CachedExperts, QuantizedSwitchLinear
        mx, np = self.mx, self.np
        rng = np.random.default_rng(42 + layer)
        reference, cached = self.switch_glu(64, 128, 8), self.switch_glu(64, 128, 8)
        index, size = {}, 0
        for name in ("gate_proj", "up_proj", "down_proj"):
            rows, cols = (64, 128) if name == "down_proj" else (128, 64)
            weights = mx.array(rng.uniform(-0.1, 0.1, (8, rows, cols)), dtype=mx.bfloat16)
            values = mx.quantize(weights, group_size=64, bits=4)
            for bank in (reference, cached):
                proj = QuantizedSwitchLinear(cols, rows, 8, bias=False)
                proj.weight, proj.scales, proj.biases = values
                bank[name] = proj
            for key, tensor in zip(("weight", "scales", "biases"), values):
                data = np.asarray(tensor.view(mx.uint8)).tobytes()
                size += len(data) // 8
                info = dict(shape=list(tensor.shape), data_offsets=[0, len(data)],
                            dtype="U32" if key == "weight" else "BF16")
                index[f"model.layers.{layer}.mlp.switch_mlp.{name}.{key}"] = data, 0, info
        wrapped = _CachedExperts(cached, 8, index, layer, pool, size * slots, 16, asynchronous)
        if pool is None:
            self.addCleanup(wrapped.pool.close)
        return reference, wrapped

    def run_route(self, pair, route):
        mx, np = self.mx, self.np
        x = mx.array(np.random.default_rng(32).normal(size=(1, len(route), 64)), dtype=mx.bfloat16)
        ids = mx.array([route], dtype=mx.uint32)
        return pair[0](x, ids), pair[1](x, ids)

    def test_mixed_decode_repeated_slots_and_layer_eviction(self):
        for asynchronous in (False, True):
            first = self.bank(0, None, 4, asynchronous)
            pool = first[1].pool
            second = self.bank(1, pool, 4, asynchronous)
            # Delay evaluation until after the same slots have been reassigned.
            pairs = [self.run_route(first, [[7, 0, 3, 5]]),
                     self.run_route(first, [[1, 7, 1, 0]]),
                     self.run_route(second, [[1, 7, 0, 2]]),
                     self.run_route(first, [[7, 0, 3, 5]])]
            for reference, actual in pairs:
                self.assertTrue(self.mx.array_equal(reference, actual).item())
            stats = pool.cache.stats()
            self.assertEqual(stats["overlap_batches"], int(asynchronous))
            self.assertEqual(stats["hits"], 2)
            self.assertEqual(stats["peak_bytes"], stats["capacity_bytes"])
            self.assertEqual(stats["evictions"], 9)

    def test_sorted_prefill_and_oversize_fallback(self):
        for slots in (4, 8):
            pair = self.bank(0, None, slots, True)
            self.run_route(pair, [[6, 3]])
            route = [[(i + 3) % 8, i % 8] for i in range(32)]
            reference, actual = self.run_route(pair, route)
            self.assertTrue(self.mx.array_equal(reference, actual).item())
            stats = pair[1].pool.cache.stats()
            self.assertEqual(stats["bypassed"], 8 if slots == 4 else 0)
            self.assertEqual(stats["overlap_batches"], 0)
            reference, actual = self.run_route(pair, [[3, 5, 6, 2]])
            self.assertTrue(self.mx.array_equal(reference, actual).item())

    def test_bad_route_cannot_read_next_tensor(self):
        pair = self.bank(0, None, 4, False)
        with self.assertRaises(ValueError):
            self.run_route(pair, [[8, 1]])
        self.assertEqual(pair[1].pool.cache.stats()["resident_bytes"], 0)
