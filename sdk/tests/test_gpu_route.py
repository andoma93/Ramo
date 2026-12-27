"""Synthetic tests for speculative Qwen3 routing. No checkpoint or peer."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo._resident import GlobalExpertCache


class SlotMapTests(unittest.TestCase):
    def setUp(self):
        self.cache = GlobalExpertCache(4, 1, 16, round_size=8)
        self.addCleanup(self.cache.close)

    def test_zero_is_a_real_slot_and_a_placeholder(self):
        cache = self.cache
        with self.assertRaises(RuntimeError):
            cache.confirm_hits(0, [0])
        first = cache.resolve(0, [0, 3], lambda fresh: None)
        second = cache.resolve(1, [0, 3], lambda fresh: None)
        cache.resolve(1, [3], self.fail)  # Enable lookup with both queues occupied.
        cache.enable_lookup(2, 8)
        self.assertEqual(first[0], 0)
        self.assertEqual(cache.slot_map[0][0], cache.slot_map[0][1])
        self.assertEqual(cache.slot_map[1][0], second[0])
        self.assertEqual(cache.slot_map[1][3], second[3])
        before = cache.stats()
        self.assertFalse(cache.confirm_hits(0, [0, 1]))
        self.assertEqual(cache.stats(), before)
        # A failed group cannot promote its partial hit. The oldest slot
        # must still be the next eviction victim, including slot zero.
        self.assertEqual(cache.resolve(1, [4], lambda fresh: None)[4], first[0])
        self.assertFalse(cache.confirm_hits(0, [0]))
        self.assertTrue(cache.confirm_hits(1, [4, 0, 4]))
        self.assertEqual(cache.stats()["hits"], before["hits"] + 2)
        self.assertEqual(cache._previous[1], {4, 0})

    def test_evicted_and_partially_read_slots_do_not_confirm(self):
        cache = self.cache
        cache.enable_lookup(2, 8)
        initial = cache.resolve(0, [0, 1, 2, 3], lambda fresh: None)
        self.assertTrue(cache.confirm_hits(0, [0, 1]))

        def partial(fresh):
            self.assertEqual(set(fresh.values()), {initial[2], initial[3]})
            self.assertEqual(cache.slot_map[0][2:4], [0, 0])
            self.assertFalse(cache.confirm_hits(1, [2]))
            raise OSError("Synthetic read failure")

        with self.assertRaises(OSError):
            cache.resolve(1, [2, 3], partial)
        for layer in (0, 1):
            self.assertFalse(cache.confirm_hits(layer, [2, 3]))
        self.assertTrue(cache.confirm_hits(0, [0, 1]))
        recovered = cache.resolve(1, [2, 3], lambda fresh: None)
        self.assertEqual(cache.slot_map[1][2:4], [recovered[2], recovered[3]])
        self.assertTrue(cache.confirm_hits(1, [2, 3]))
        self.assertFalse(cache.confirm_hits(0, [2, 3]))
        cache.close()
        self.assertIsNone(cache.slot_map)
        with self.assertRaises(RuntimeError):
            cache.confirm_hits(1, [2, 3])


class DeviceRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import mlx.core as mx
            from mlx_lm.models.cache import KVCache
        except ImportError as error:
            raise unittest.SkipTest("Optional MLX dependencies unavailable.") from error
        if not mx.metal.is_available():
            raise unittest.SkipTest("Metal unavailable.")
        from ramo import _gpu_route
        cls.mx, cls.cache_type, cls.router = mx, KVCache, _gpu_route

    def test_top_eight_matches_mlx_order_and_rounded_scores(self):
        mx = self.mx
        for logits in ([0] * 128, [0] + [-1000] * 127, [1] * 122 + [2] * 6,
                       [(i * 13) % 17 for i in range(128)], [i / 10000 for i in range(128)]):
            prob = mx.softmax(mx.array([[logits]], dtype=mx.bfloat16), axis=-1, precise=True)
            ids = mx.argpartition(prob, kth=-8, axis=-1)[..., -8:]
            scores = mx.take_along_axis(prob, ids, axis=-1)
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)
            actual, weights = self.router.route(prob)
            self.assertEqual(actual.tolist(), ids.tolist())
            self.assertEqual(weights.dtype, mx.bfloat16)
            self.assertTrue(mx.array_equal(weights.view(mx.uint16), scores.view(mx.uint16)).item())
        for invalid in (mx.zeros((1, 1, 128)), mx.zeros((1, 2, 128), dtype=mx.bfloat16)):
            with self.assertRaises(ValueError):
                self.router.route(invalid)

    def test_group_replay_preserves_kv_and_next_token(self):
        for miss in (None, 6, 8, 11):
            with self.subTest(miss=miss):
                self._exercise(miss)

    def _exercise(self, miss):
        mx = self.mx
        count = 48
        entries = GlobalExpertCache(count * 8, 1, count * 128)
        self.addCleanup(entries.close)
        entries.enable_lookup(count, 128)
        pool = SimpleNamespace(cache=entries, pending=None)
        payload = [0] * entries.slots
        calls = [[] for _ in range(count)]
        observed = []
        predictor = SimpleNamespace(observe=lambda layer, *_: observed.append(layer)) if miss == 8 else None
        logits = mx.zeros((1, 1, 128), dtype=mx.bfloat16)

        class ScalarBank:
            # One scalar per expert. The missing expert's provisional slot
            # zero has a different value, so skipping replay changes the sum.
            def __init__(self, layer):
                self.layer, self.pool, self.predictor = layer, pool, predictor
                self.advice = self.layers = None
                entries.resolve(layer, range(120, 127 if layer == miss else 128), self.read)

            def read(self, fresh):
                for expert, slot in fresh.items():
                    payload[slot] = 8 * self.layer + expert - 119

            def _device_run(self, x, slots):
                return mx.take(mx.array(payload, dtype=mx.float32), slots)[..., None]

            def __call__(self, x, ids):
                selected = ids.tolist()[0][0]
                if self.predictor:
                    self.predictor.observe(self.layer, selected, entries, self.advice, self.layers)
                found = entries.resolve(self.layer, selected, self.read)
                slots = mx.array([[[found[i] for i in selected]]], dtype=mx.uint32)
                return self._device_run(x, slots)

        prefix = 256  # First speculative append grows the real MLX KV buffer.

        def block(layer):
            def attention(x, mask, cache):
                calls[layer].append(cache.offset)
                keys, values = cache.update_and_fetch(x[:, None], x[:, None] + 0.5)
                if cache.offset == prefix + 1:
                    return values[:, 0, -1:] - keys[:, 0, -1:]
                return values[:, 0, prefix:prefix + 1]

            mlp = SimpleNamespace(switch_mlp=ScalarBank(layer), gate=lambda x: logits,
                                  num_experts=128, top_k=8, norm_topk_prob=True, sharding_group=None)
            return SimpleNamespace(mlp=mlp, self_attn=attention, input_layernorm=lambda x: x,
                                   post_attention_layernorm=lambda x: x)

        blocks = [block(i) for i in range(count)]
        core = SimpleNamespace(layers=blocks, embed_tokens=lambda t: t.astype(mx.float32)[..., None],
                               norm=lambda h: h)
        model = SimpleNamespace(model=core, lm_head=lambda h: h)
        router = self.router.DeviceRouter(blocks)
        router.streak = [100] * count
        caches = [self.cache_type() for _ in blocks]
        for cache in caches:
            cache.state = (mx.zeros((1, 1, prefix, 1)), mx.zeros((1, 1, prefix, 1)), prefix)

        before = entries.stats()
        first, second = 2.0, 3.0
        expected = []
        for layer in range(count):
            expected.append([first, second])
            average = 8 * layer + 4.5  # Equal weights on experts 120 through 127.
            second += first + 0.5 + average
            first += 0.5 + average
        self.assertEqual(router(model, mx.array([[2]]), caches).item(), first)
        self.assertEqual(router.stats()["route_retries"], 0 if miss is None else 12 - miss)
        self.assertEqual(entries.stats()["misses"] - before["misses"], int(miss is not None))
        self.assertEqual(entries.stats()["hits"] - before["hits"], count * 8 - int(miss is not None))
        self.assertEqual(router(model, mx.array([[3]]), caches).item(), second)
        if predictor:
            self.assertEqual(observed, list(range(count)) * 2)
        for layer, cache in enumerate(caches):
            replayed = miss is not None and miss < layer < 12
            self.assertEqual(calls[layer], [prefix] * (1 + replayed) + [prefix + 1])
            self.assertEqual(cache.offset, prefix + 2)
        for index, shift in ((0, 0), (1, 0.5)):
            rows = mx.concatenate([c.keys_and_values()[index] for c in caches], axis=1)
            values = rows[0, :, -3:, 0].tolist()
            self.assertEqual(values, [[0, a + shift, b + shift] for a, b in expected])
        router.reset()
        self.assertEqual(router.streak, [0] * count)


if __name__ == "__main__":
    unittest.main()
