"""Synthetic, single-token Metal tests. No checkpoint or peer required."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class MetalMoETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import mlx.core as mx
            import numpy as np
            from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU
        except ImportError as error:
            raise unittest.SkipTest("Optional MLX dependencies unavailable.") from error
        if not mx.metal.is_available():
            raise unittest.SkipTest("Metal unavailable.")
        from ramo import _metal_moe
        cls.mx, cls.np, cls.module = mx, np, _metal_moe
        # Nine Q4 experts in random slot order. Build packed data directly to
        # avoid allocating a full-precision bank just for this test.
        rng = np.random.default_rng(42)
        bank = SwitchGLU(64, 64, 1)
        for key in ("gate_proj", "up_proj", "down_proj"):
            rows, width = (2048, 768) if key == "down_proj" else (768, 2048)
            proj = QuantizedSwitchLinear(64, 64, 1, bias=False)
            proj.weight = mx.array(rng.integers(0, 2**32, (9, rows, width // 8), dtype=np.uint32))
            scale = rng.uniform(-0.006, 0.006, (9, rows, width // 64))
            proj.scales = mx.array(scale, dtype=mx.bfloat16)
            proj.biases = mx.array(scale * rng.uniform(-10, -5, scale.shape), dtype=mx.bfloat16)
            bank[key] = proj
        cls.bank = bank
        cls.x = mx.array(rng.normal(size=(1, 1, 2048)), dtype=mx.bfloat16)
        cls.order = np.array([[[8, 0, 6, 1, 7, 2, 4, 3]]], np.uint32)
        mx.eval(bank.parameters(), cls.x)

    @classmethod
    def tearDownClass(cls):
        del cls.x, cls.bank

    def exact(self, actual, expected):
        mx = self.mx
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, mx.bfloat16)
        errors = mx.sum(actual.view(mx.uint16) != expected.view(mx.uint16)).item()
        self.assertEqual(errors, 0, f"{errors} BF16 values differ out of {actual.size}")

    def test_gate_up_activation(self):
        mx, bank = self.mx, self.bank
        indices = mx.array(self.order)
        x = mx.expand_dims(self.x, (-2, -3))
        expected = bank.activation(bank.up_proj(x, indices), bank.gate_proj(x, indices))
        actual, checked = self.module._activate(bank.gate_proj, bank.up_proj, self.x, indices)
        self.assertTrue(mx.array_equal(checked, indices).item())
        self.exact(actual, expected)

    def test_whole_bank(self):
        for k in (8, 1, 2, 3, 4, 5, 6, 7):
            with self.subTest(k=k):
                order = self.order[..., :k]
                indices = self.mx.array(order)
                expected = self.bank(self.x, indices)
                actual = self.module.fused_experts(self.bank, self.x, indices if k % 2 else order)
                self.exact(actual, expected)

    def test_bound_route_order_and_bfloat16_rounding(self):
        mx = self.mx
        run = self.module.bind_experts(self.bank)
        self.assertIsNotNone(run)
        # Repeated, reversed and sparse slots exercise the same hot path as a
        # hit/miss split. Use both signed host arrays and lazy device indices.
        route = self.np.array([[[8, 2, 0, 8, 1, 0, 7, 4]]], self.np.int32)
        ids = mx.array(route)
        for scale in (0.0, 0.0001, 0.4, 8.0, 80.0):
            with self.subTest(scale=scale):
                x = (self.x * scale).astype(mx.bfloat16)
                expected = self.bank(x, ids.astype(mx.uint32))
                parts = (run(x, route[..., :3]), run(x, ids[..., 3:]))
                self.exact(mx.concatenate(parts, axis=-2), expected)

    def test_host_rejects_bad_slots_and_device_bounds_both_projections(self):
        mx, np = self.mx, self.np
        run = self.module.bind_experts(self.bank)
        for bad in (-1, 9):
            with self.assertRaises(ValueError):
                run(self.x, np.array([[[bad]]], dtype=np.int32))
        ids = mx.array([[[-1, 8, 9]]])
        actual = run(self.x, ids)
        self.assertTrue(mx.all(mx.isnan(actual[:, :, 0])).item())
        self.assertTrue(mx.all(mx.isnan(actual[:, :, 2])).item())
        self.exact(actual[:, :, 1:2], self.bank(self.x, mx.array([[[8]]], dtype=mx.uint32)))

    def test_unsupported_layout_device_or_prefill_falls_back(self):
        mx = self.mx
        with patch.object(mx, "default_device", return_value=mx.cpu):
            self.assertIsNone(self.module.bind_experts(self.bank))
        with patch.object(self.bank.gate_proj, "bits", 8):
            self.assertIsNone(self.module.bind_experts(self.bank))
        run = self.module.bind_experts(self.bank)
        self.assertIsNotNone(run)
        with patch.object(self.module, "_kernel", side_effect=AssertionError):
            self.assertIsNone(run(self.x.astype(mx.float16), self.order))
            self.assertIsNone(run(mx.broadcast_to(self.x, (1, 2, 2048)), self.order))
            self.assertIsNone(run(self.x, self.order[..., :0]))
            self.assertIsNone(run(self.x, self.np.zeros((1, 1, 9), self.np.uint32)))
            self.assertIsNone(run(self.x, self.order.astype(self.np.float32)))


if __name__ == "__main__":
    unittest.main()
