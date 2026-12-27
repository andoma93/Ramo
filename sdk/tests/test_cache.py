"""Offline simulations of complete expert records. No model or peer required."""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import LeaseEnded
from ramo._cache import ExpertCache


class ExpertCacheTests(unittest.TestCase):
    def setUp(self):
        self.transfers = []

    def load(self, index):
        self.transfers.append(index)
        return bytes([index]) * 4

    def step(self, cache, active):
        for i in active:
            self.assertEqual(cache.read(i, self.load), bytes([i]) * 4)
        boundary = len(self.transfers)
        cache.observe(active, self.load)
        return self.transfers[boundary:]

    def test_strict_limits(self):
        for field, invalid in ((0, [0, 257, True]), (1, [0, 16 * 1024**2 + 1, 1.5]),
                               (2, [-1, 512 * 1024**2 + 1, False]), (3, [-1, 5, "1"])):
            for bad in invalid:
                args = [8, 4, 12, 1]
                args[field] = bad
                with self.subTest(args=args), self.assertRaises(ValueError):
                    ExpertCache(*args)
        cache = ExpertCache(256, 16 * 1024**2, 512 * 1024**2, 4)
        self.assertEqual(cache.stats()["resident_bytes"], 0)

    def test_invalid_ids_never_reach_loader_or_training(self):
        cache = ExpertCache(3, 4, 8, 1)
        for bad in (-1, 3, True, 1.0, "0"):
            with self.assertRaises(ValueError):
                cache.read(bad, self.load)
        for bad in ([2, -1], [1, 3], [True], [1, 1], [0, 1, 2, 3], None):
            with self.assertRaises(ValueError):
                cache.observe(bad, self.load)
        self.assertFalse(self.transfers)
        self.assertEqual(cache.stats()["steps"], 0)

    def test_disabled_or_too_small_matches_uncached_demands(self):
        for capacity in (0, 3):
            cache = ExpertCache(3, 4, capacity, 4)
            self.transfers.clear()
            trace = [0, 1, 2] * 12
            for i in trace:
                self.assertEqual(self.step(cache, [i]), [])
            self.assertEqual(self.transfers, trace)
            self.assertEqual(cache.stats()["misses"], len(trace))
            for key in ("hits", "prefetched", "evictions", "peak_bytes", "resident_bytes"):
                self.assertEqual(cache.stats()[key], 0)

    def test_full_record_capacity_and_eviction(self):
        cache = ExpertCache(3, 4, 11, 0)
        for i in (0, 1, 0, 2, 0, 1):
            self.step(cache, [i])
        self.assertEqual(self.transfers, [0, 1, 2, 1])
        self.assertEqual(cache.stats()["hits"], 2)
        self.assertEqual(cache.stats()["evictions"], 2)
        self.assertEqual(cache.stats()["resident_bytes"], 8)
        self.assertEqual(cache.stats()["peak_bytes"], 8)

    def test_old_hot_set_loses_priority(self):
        cache = ExpertCache(3, 4, 8, 0)
        for i in [0] * 20 + [1, 2] * 28:
            self.step(cache, [i])
        self.transfers.clear()
        for i in (1, 2, 0):
            self.step(cache, [i])
        self.assertEqual(self.transfers, [0])

    def test_no_speculative_io_with_ambiguous_transitions(self):
        cache = ExpertCache(8, 4, 8, 4)
        for i in range(72):
            self.assertEqual(self.step(cache, [0]), [])
            self.assertEqual(self.step(cache, [i % 7 + 1]), [])
            cache.reset_sequence()
        self.assertEqual(cache.stats()["prefetched"], 0)

    def test_trained_cycle_predicts_only_after_observation(self):
        cache = ExpertCache(3, 4, 8, 1)
        for i in [0, 1, 2] * 3:
            self.assertEqual(self.step(cache, [i]), [])
        cache.read(0, self.load)
        self.assertEqual(self.transfers, [0, 1, 2] * 3 + [0])
        cache.observe([0], self.load)
        self.assertEqual(self.transfers[-1], 1)
        self.assertEqual(cache.stats()["useful"], 0)
        for _ in range(2):
            self.assertEqual(cache.read(1, self.fail), b"\x01" * 4)
        self.assertEqual(cache.stats()["hits"], 2)
        self.assertEqual(cache.stats()["useful"], 1)

    def test_multiple_candidates_are_capped_and_deterministic(self):
        groups = [[3, 1, 2, 0], [7, 6, 5, 4], [9, 8, 10, 11]]
        for limit in range(5):
            cache = ExpertCache(12, 4, 32, limit)
            for active in groups * 3:
                self.assertEqual(self.step(cache, active), [])
            self.assertEqual(self.step(cache, groups[0]), [4, 5, 6, 7][:limit])
            self.assertEqual(cache.stats()["prefetched"], limit)
            self.assertEqual(cache.stats()["peak_bytes"], 32)

    def test_hot_demand_is_protected_from_speculation(self):
        cache = ExpertCache(4, 4, 8, 1)
        # Repeated accesses keep record 3 hot while 0 -> 1 is learned.
        cache.read(3, self.load)
        for _ in range(12):
            cache.read(3, self.load)
            for i in (0, 1, 2):
                self.assertEqual(self.step(cache, [i]), [])
        self.assertEqual(self.transfers.count(3), 1)
        self.assertEqual(cache.stats()["prefetched"], 0)

    def test_misprediction_pauses_even_with_spare_bandwidth(self):
        cache = ExpertCache(20, 4, 8, 1)
        for i in range(4, 20):
            self.step(cache, [i])
        for i in [0, 1, 2] * 3:
            self.step(cache, [i])
        self.assertEqual(self.step(cache, [0]), [1])
        for i in [3, 0, 1, 2, 0, 1, 2, 0]:
            self.assertEqual(self.step(cache, [i]), [])
        self.assertEqual(cache.stats()["unused"], 1)
        self.assertEqual(cache.stats()["useful"], 0)

    def test_sequence_boundaries_do_not_train_false_transitions(self):
        cache = ExpertCache(3, 4, 8, 1)
        for i in [0, 1, 2] * 8:
            self.assertEqual(self.step(cache, [i]), [])
            cache.reset_sequence()
        for i in [0, 1, 2] * 3:
            self.assertEqual(self.step(cache, [i]), [])
        cache.reset_sequence()
        self.assertEqual(self.step(cache, [0]), [1])
        cache.reset_sequence()
        cache.read(1, self.fail)
        self.assertEqual(cache.stats()["useful"], 1)

    def test_bad_loader_data_cannot_replace_valid_cache(self):
        cache = ExpertCache(2, 4, 4, 0)
        cache.read(0, self.load)
        for value in (None, b"", b"abc", b"abcde", bytearray(b"abcd")):
            with self.assertRaises(ValueError):
                cache.read(1, lambda _: value)
        self.assertEqual(cache.read(0, self.fail), b"\0" * 4)
        self.assertEqual(cache.stats()["evictions"], 0)

    def test_demand_and_prefetch_propagate_revocation(self):
        def revoked(_):
            raise LeaseEnded("Test grant revoked.")

        cache = ExpertCache(3, 4, 8, 1)
        with self.assertRaises(LeaseEnded):
            cache.read(0, revoked)
        for i in [0, 1, 2] * 3:
            self.step(cache, [i])
        cache.read(0, self.load)
        with self.assertRaises(LeaseEnded):
            cache.observe([0], revoked)
        self.assertEqual(cache.stats()["prefetched"], 0)
        with self.assertRaises(LeaseEnded):
            cache.read(1, revoked)

    def test_clear_drops_data_and_history_but_keeps_counters(self):
        cache = ExpertCache(3, 4, 8, 1)
        for i in [0, 1, 2] * 5:
            self.step(cache, [i])
        stats = cache.stats()
        cache.clear()
        cache.clear()
        self.assertEqual(cache.stats(), dict(stats, resident_bytes=0))
        self.assertEqual(cache.read(0, lambda _: b"new!"), b"new!")
        cache.observe([0], self.fail)

    def test_bounds_hold_during_routing_changes(self):
        rng = random.Random(7)
        cache = ExpertCache(32, 4, 50, 4)
        total = 0
        for n in range(320):
            active = ([n % 3, 3 + n % 3, 6 + n % 3, 9 + n % 3, 12 + n % 3]
                      if n % 80 < 40 else rng.sample(range(32), 5))
            total += len(active)
            self.assertLessEqual(len(self.step(cache, active)), 4)
            stats = cache.stats()
            self.assertLessEqual(stats["resident_bytes"], 48)
            self.assertLessEqual(stats["peak_bytes"], 48)
            self.assertLessEqual(stats["unused"], stats["misses"] // 8)
            self.assertEqual(stats["misses"] + stats["hits"], total)
            self.assertEqual(stats["misses"] + stats["prefetched"], len(self.transfers))
        self.assertGreater(stats["useful"], 0)


if __name__ == "__main__":
    unittest.main()
