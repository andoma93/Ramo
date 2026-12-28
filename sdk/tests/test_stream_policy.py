"""Deterministic streaming policy tests using synthetic expert IDs and slot counts."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo._resident import GlobalExpertCache, prefill_priority


class StreamingPolicyTests(unittest.TestCase):
    def test_only_mixed_decode_at_or_above_the_selected_threshold_splits(self):
        for threshold in range(1, 9):
            cache = GlobalExpertCache(16, 1, 64, asynchronous=True)
            self.addCleanup(cache.close)
            cache.configure_streaming(1, readers=4, split_min=threshold, cost_aware=True)
            calls = []
            def read(fresh):
                return [100 + i for i in fresh]
            hot = cache.resolve(0, [0], read, self.fail)[0]
            for misses in range(1, 8):
                route = [0] + list(range(8 * misses, 8 * misses + misses))
                result = cache.resolve(0, route, read, lambda hits: calls.append(dict(hits)))
                self.assertEqual(result[0], hot)
                self.assertEqual(len(set(result.values())), len(route))
                self.assertEqual(len(calls), max(0, misses + 1 - threshold))
                self.assertLessEqual(cache.stats()["peak_bytes"], 16)
            cache.resolve(0, [0, 1, 2, 3, 4, 5, 6, 7], read)  # Prefill
            self.assertEqual(calls, [{0: hot}] * (8 - threshold))
            self.assertEqual(cache.stats()["overlap_batches"], len(calls))

    def test_slow_load_earns_one_extra_turn_after_reuse_only(self):
        for enabled in (False, True):
            cache = self.cache(4)
            cache.configure_streaming(1, cost_aware=enabled)
            initial = cache.resolve(0, [0, 1, 2, 3], lambda _: [1000, 4, 4, 4])
            self.assertFalse(cache._hot)
            cache.resolve(0, list(initial), self.fail)
            victim = 1 if enabled else 0
            self.assertEqual(list(cache._cold), [(0, victim)])
            self.assertEqual(cache.cost_saves, int(enabled))
            slot = cache.resolve(0, [4], lambda _: [4])[4]
            self.assertEqual(initial[victim], slot)
            if enabled:
                # The old slow slot cannot keep winning against new loads.
                for i in (4, 5, 6):
                    cache.resolve(0, [i], self.fail)
                    cache.resolve(0, [i + 1], lambda _: [4])
                self.assertEqual(cache.cost_saves, 1)
                self.assertNotIn((0, 0), cache._hot)
                self.assertNotIn((0, 0), cache._cold)
                self.assertEqual(cache._costs[initial[0]], 4)
                cache.close()
                self.assertFalse(cache.cost_aware)

    def test_failed_or_malformed_timings_never_publish_partially_loaded_slots(self):
        cache = GlobalExpertCache(3, 1, 8, asynchronous=True)
        self.addCleanup(cache.close)
        cache.configure_streaming(1, cost_aware=True)
        first = cache.resolve(0, [0], lambda _: [20])
        for invalid in (None, [1], [1, 2, 3], [1, 0], [1, True], [1, -2]):
            with self.assertRaises(ValueError):
                cache.resolve(0, [0, 1, 2], lambda _: invalid, lambda hits: self.assertEqual(hits, first))
            self.assertEqual(cache.stats()["resident_bytes"], 1)
            self.assertEqual(len(set(cache._free)), 2)
        final = cache.resolve(0, [0, 1, 2], lambda _: [1, 2])
        self.assertEqual(set(final.values()), {0, 1, 2})
        self.assertEqual([cache._costs[final[i]] for i in range(3)], [20, 1, 2])

    def cache(self, slots, layers=2, *, adaptive=False, count=1024, reserve=False, guard=False):
        # A partial four-byte record cannot be used as an extra slot.
        cache = GlobalExpertCache(slots * 4 + 3, 4, count, round_size=layers * 8, adaptive=adaptive)
        self.addCleanup(cache.close)
        cache.configure_streaming(layers, reserve_round=reserve, prefill_guard=guard)
        return cache

    def test_round_reserve_at_capacity_boundaries(self):
        for slots, protected in ((0, 0), (15, 11), (16, 0), (17, 1), (32, 16), (64, 48), (128, 96)):
            with self.subTest(slots=slots):
                cache = self.cache(slots, reserve=True)
                self.assertEqual(cache._protected, protected)
                self.assertEqual(cache.prefill_limit, 0)
                cache.end_topic()
                self.assertEqual(cache._protected, protected)
        # The number of available experts caps the usable slots too.
        self.assertEqual(self.cache(1000, count=17, reserve=True)._protected, 1)
        self.assertEqual(self.cache(64, adaptive=True)._protected, 54)
        self.assertEqual(self.cache(64, adaptive=True, reserve=True)._protected, 48)
        self.assertEqual(self.cache(128, adaptive=True, reserve=True)._protected, 108)

    def test_round_makes_space_for_every_streamed_layer(self):
        cache = self.cache(20, reserve=True)
        old = cache.resolve(0, list(range(20)), lambda _: None)
        cache.resolve(0, list(range(20)), self.fail)
        self.assertEqual(len(cache._hot), 4)
        kept = {i: old[i] for i in range(16, 20)}
        new = [cache.resolve(layer, list(range(20, 28)), lambda _: None) for layer in (0, 1)]
        replaced = set(new[0].values()) | set(new[1].values())
        self.assertEqual(len(replaced), 16)
        self.assertTrue(replaced.isdisjoint(kept.values()))
        self.assertEqual(cache.resolve(0, list(kept), self.fail), kept)
        self.assertEqual(cache.stats()["evictions"], 16)
        self.assertEqual(cache.stats()["peak_bytes"], 80)

    def test_configuration_rejects_bad_types_live_rows_and_closed_cache(self):
        cache = self.cache(16)
        for layers in (0, -1, True, 2.0):
            with self.assertRaises(ValueError):
                cache.configure_streaming(layers)
        for bad in (dict(reserve_round=1), dict(prefill_guard=0), dict(prefill_guard=None),
                    dict(readers=True), dict(readers=3), dict(split_min=False), dict(split_min=9),
                    dict(cost_aware=1)):
            with self.assertRaises(ValueError):
                cache.configure_streaming(2, **bad)
        cache.resolve(1, [0], lambda _: None)
        with self.assertRaises(ValueError):
            cache.configure_streaming(2, prefill_guard=True)
        cache.close()
        with self.assertRaises(ValueError):
            cache.configure_streaming(2)

    def test_guard_caps_per_layer_and_breaks_frequency_ties_by_latest_use(self):
        for slots, layers, expected in ((1, 2, 1), (7, 2, 1), (8, 2, 2), (11, 2, 2),
                                        (12, 2, 3), (12, 1, 6), (12, 3, 2)):
            with self.subTest(slots=slots, layers=layers):
                self.assertEqual(self.cache(slots, layers, guard=True).prefill_limit, expected)
        route = [7, 0, 7, 3, 0, 1, 3, 7, 6]
        original = route.copy()
        self.assertEqual(prefill_priority(route, 0), set())
        self.assertEqual(prefill_priority(route, 1), {7})
        self.assertEqual(prefill_priority(route, 2), {7, 3})
        self.assertEqual(prefill_priority(route, 4), {7, 3, 0, 6})
        self.assertEqual(prefill_priority(route, 12), set(route))
        self.assertEqual(route, original)

    def test_guard_preserves_existing_recency_and_reclaims_low_priority_first(self):
        cache = self.cache(8, guard=True)
        initial = cache.resolve(0, [0, 1, 2], lambda _: None)
        cache.resolve(0, [0, 1], self.fail)
        cache.resolve(1, [0, 1], lambda _: None)
        selected = cache.resolve(0, [0, 2, 3, 4], lambda _: None, promote={3})
        self.assertEqual(selected[0], initial[0])
        self.assertEqual(selected[2], initial[2])
        self.assertEqual(list(cache._hot), [(0, 0), (0, 1), (0, 3)])
        self.assertEqual(list(cache._cold), [(0, 4), (0, 2), (1, 0), (1, 1)])
        next_batch = cache.resolve(1, [8, 9], lambda _: None)
        self.assertIn(selected[4], next_batch.values())
        self.assertEqual(cache.stats()["evictions"], 1)
        # Single-token decode returns to normal promotion on a demand hit.
        self.assertEqual(cache.resolve(0, [2], self.fail), {2: initial[2]})
        self.assertIn((0, 2), cache._hot)

    def test_guard_cannot_replace_live_slots_or_publish_a_partial_read(self):
        cache = self.cache(4, guard=True)
        cache.enable_lookup(2, 8)
        warm = cache.resolve(0, [0, 1, 2, 3], lambda _: None)
        written = {}

        def fail(fresh):
            written.update(fresh)
            raise OSError("Synthetic read failure")

        with self.assertRaises(OSError):
            cache.resolve(0, [0, 1, 4, 5], fail, promote={4})
        self.assertEqual(set(written.values()), {warm[2], warm[3]})
        self.assertFalse(cache.confirm_hits(0, [4, 5]))
        self.assertEqual(cache.stats()["resident_bytes"], 8)
        retry = cache.resolve(0, [0, 1, 4, 5], lambda _: None, promote={4})
        self.assertEqual((retry[0], retry[1]), (warm[0], warm[1]))
        self.assertEqual(set(cache._hot), {(0, 4)})
        self.assertEqual(len(set(retry.values())), 4)
        self.assertIsNone(cache.resolve(1, [0, 1, 2, 3, 4], self.fail, promote={2}))
        self.assertEqual(cache.stats()["bypassed"], 5)
        self.assertTrue(cache.confirm_hits(0, [0, 1, 4, 5]))


if __name__ == "__main__":
    unittest.main()
