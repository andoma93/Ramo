"""Replay single-position routes using synthetic expert rows and fixed slot budgets."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo._resident import GlobalExpertCache


class DynamicReserveTests(unittest.TestCase):
    def cache(self, slots=20, **options):
        cache = GlobalExpertCache(slots * 4 + 3, 4, 256, round_size=16, adaptive=True)
        self.addCleanup(cache.close)
        cache.configure_streaming(2, **(dict(dynamic_reserve=True) | options))
        return cache

    def warm(self, cache, rows=15):
        # Fill the protected segment, leaving too little room for two fresh layers.
        cache.resolve(3, list(range(rows)), lambda _: None)
        cache.resolve(3, list(range(rows)), self.fail)
        self.assertEqual(len(cache._hot), rows)

    def sweep(self, cache, start=20):
        for layer in (3, 4):
            cache.resolve(layer, list(range(start, start + 8)), lambda _: None, lambda _: None)

    def test_requires_exclusive_boolean_mode(self):
        for bad in (1, "false", None):
            with self.assertRaises(ValueError):
                self.cache(dynamic_reserve=bad)
        with self.assertRaises(ValueError):
            self.cache(reserve_round=True)
        self.assertEqual(self.cache(prefill_guard=True).prefill_limit, 5)
        cache = self.cache(dynamic_reserve=False, reserve_round=True, prefill_guard=True)
        cache.configure_streaming(2, dynamic_reserve=True)
        self.assertEqual((cache._protected, cache.prefill_limit), (15, 0))

    def test_no_tracking_for_disabled_small_or_already_sufficient_pool(self):
        for cache in (self.cache(dynamic_reserve=False), self.cache(15), self.cache(128)):
            before = cache._protected
            for _ in range(5):
                self.sweep(cache)
            self.assertEqual(cache._protected, before)
            self.assertFalse(any(cache.dynamic_stats().values()))
        # An exact fit leaves zero protected rows while the reserve is active.
        cache = self.cache(16)
        self.warm(cache, 12)
        self.sweep(cache)
        self.sweep(cache)
        self.assertEqual(cache._protected, 0)
        self.assertEqual(cache.stats()["peak_bytes"], 64)

    def test_requires_reselection_and_a_complete_pass(self):
        cache = self.cache()
        self.warm(cache)
        for start in (20, 30, 40):
            self.sweep(cache, start)
        self.assertEqual(cache.dynamic_stats()["dynamic_rounds"], 3)
        self.assertEqual(cache.dynamic_stats()["dynamic_reloads"], 0)
        self.assertEqual(cache._protected, 15)
        cache.resolve(3, list(range(40, 48)), lambda _: None, self.fail)
        self.assertEqual(cache.dynamic_stats()["dynamic_activations"], 0)
        cache.resolve(4, list(range(40, 48)), lambda _: None, self.fail)
        self.assertEqual(cache.dynamic_stats()["dynamic_activations"], 1)
        self.assertEqual(cache._protected, 4)
        self.assertEqual(len(cache._hot), 4)
        self.assertEqual(len(cache._cold), 16)

    def test_isolated_reload_does_not_activate_reserve(self):
        cache = self.cache()
        self.warm(cache)
        # Six new rows share five cold slots. Only the first gets reselected
        # after an eviction in the next pass.
        for layer, ids in ((3, [20, 21, 22]), (4, [20, 21, 22]), (3, [20]), (4, [22])):
            cache.resolve(layer, ids, lambda _: None, lambda _: None)
        self.assertEqual(cache.dynamic_stats()["dynamic_rounds"], 2)
        self.assertEqual(cache.dynamic_stats()["dynamic_reloads"], 1)
        self.assertEqual(cache.dynamic_stats()["dynamic_activations"], 0)
        self.assertEqual(cache._protected, 15)

    def test_reserve_breaks_repeated_evictions_and_relaxes_after_recovery(self):
        cache, control = self.cache(), self.cache(dynamic_reserve=False)
        for pool in (cache, control):
            self.warm(pool)
            for _ in range(5):
                self.sweep(pool)
        self.assertEqual(cache._protected, 4)
        self.assertEqual(cache.dynamic_stats()["dynamic_releases"], 0)
        self.sweep(cache)
        self.sweep(control)
        self.assertEqual(cache._protected, 15)
        self.assertLess(cache.stats()["misses"], control.stats()["misses"])
        self.assertEqual(cache.dynamic_stats(), dict(dynamic_rounds=6, dynamic_active_rounds=4,
                                                     dynamic_activations=1, dynamic_releases=1,
                                                     dynamic_reloads=24))
        self.assertEqual(cache.stats()["peak_bytes"], 80)

    def test_boundary_forgets_previous_selection_and_retains_slots(self):
        for boundary in ("request", "prefill"):
            cache = self.cache()
            cache.enable_lookup(5, 64)
            self.warm(cache)
            self.sweep(cache)
            self.sweep(cache)
            stats = cache.stats()
            positions = [layer[:] for layer in cache.slot_map]
            if boundary == "request":
                cache.reset_dynamic()
                self.assertEqual(cache.stats(), stats)
            else:
                # The prefill path has no single-position dispatch callback.
                cache.resolve(4, list(range(20, 28)), self.fail)
            self.assertEqual(cache.slot_map, positions)
            self.assertEqual(cache._protected, 15)
            self.assertFalse(cache._last_routes)
            self.assertEqual(cache.dynamic_stats()["dynamic_releases"], 1)
            self.sweep(cache)
            self.assertEqual(cache.dynamic_stats()["dynamic_reloads"], 16)
            replacement = self.cache(32)
            replacement.inherit_counters(cache.stats())
            self.assertFalse(any(replacement.dynamic_stats().values()))
            self.assertEqual(replacement._protected, 24)

    def test_failed_read_cannot_complete_a_sweep_or_trigger_the_reserve(self):
        cache = self.cache()
        self.warm(cache)
        self.sweep(cache)
        cache.resolve(3, list(range(20, 28)), lambda _: None, self.fail)

        def fail(_):
            raise OSError("Synthetic read failure")

        with self.assertRaises(OSError):
            cache.resolve(4, list(range(20, 28)), fail, self.fail)
        self.assertEqual(cache.dynamic_stats()["dynamic_rounds"], 1)
        self.assertEqual(cache.dynamic_stats()["dynamic_activations"], 0)
        cache.resolve(4, list(range(20, 28)), lambda _: None, self.fail)
        self.assertEqual(cache.dynamic_stats()["dynamic_activations"], 1)
        cache.close()
        self.assertFalse(cache._last_routes)


if __name__ == "__main__":
    unittest.main()
