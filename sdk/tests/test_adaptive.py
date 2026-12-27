"""Memory admission and cache accounting without applying system pressure."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo._adaptive import AdaptiveBudget, MIB
from ramo._resident import GlobalExpertCache, validate_cache


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        readings = patch("ramo._adaptive.snapshot")
        self.sample = readings.start()
        self.addCleanup(readings.stop)
        self.budget = AdaptiveBudget(6000, 24576)

    def memory(self, available, level=1):
        self.sample.return_value = dict(pressure_level=level, available_bytes=available * MIB)

    def test_operator_and_hardware_ceilings(self):
        self.memory(16000)
        self.assertEqual(self.budget.choose(), 6000)
        self.assertEqual(AdaptiveBudget(65536, 24576).choose(), 6144)
        self.assertEqual(AdaptiveBudget(32, 8192).choose(), 32)
        self.memory(9300)
        self.assertEqual(self.budget.choose(), 5120)

    def test_shrink_is_immediate_and_credits_only_resident_rows(self):
        self.memory(3456)
        self.assertEqual(self.budget.choose(6000, 3200 * MIB), 3584)
        self.assertEqual(self.budget.changes, 1)
        self.memory(2200)
        self.assertEqual(self.budget.choose(3584, 3584 * MIB), 2560)
        self.assertEqual(self.budget.changes, 2)

    def test_growth_requires_sustained_room_and_capacity_misses(self):
        self.memory(7000)
        for evicted in (False, True, False, True):
            self.assertEqual(self.budget.choose(4096, 4096 * MIB, evicted=evicted), 4096)
        self.assertEqual(self.budget.choose(4096, 4096 * MIB, evicted=True), 6000)
        self.assertEqual(self.budget.changes, 1)
        for _ in range(3):
            self.assertEqual(self.budget.choose(5888, 5888 * MIB, evicted=True), 5888)

    def test_cannot_start_without_known_headroom_and_normal_pressure(self):
        for level in (None, 0, 2, 4):
            self.memory(16000, level)
            with self.assertRaises(MemoryError):
                self.budget.choose()
        for available in (None, -1, 0, (4096 + 31) * MIB):
            self.sample.return_value = dict(pressure_level=1, available_bytes=available)
            with self.assertRaises(MemoryError):
                self.budget.choose()

    def test_resize_counters_and_new_cache_miss(self):
        before = GlobalExpertCache(32, 8, 10)
        after = GlobalExpertCache(16, 8, 10)
        self.addCleanup(before.close)
        self.addCleanup(after.close)
        before.resolve(0, [0, 1, 2, 3], lambda fresh: None)
        before.resolve(0, [1], self.fail)
        previous = before.stats()
        before.close()
        after.inherit_counters(previous)
        read = []
        after.resolve(0, [1], read.append)
        self.assertEqual(len(read), 1)
        self.assertEqual(after.stats(), dict(hits=1, misses=5, evictions=4, resident_bytes=8,
                                             capacity_bytes=16, peak_bytes=32, bypassed=0, overlap_batches=0))

    def test_large_adaptive_pool_protects_reused_records_across_a_scan(self):
        for adaptive, width, kept in ((True, 5, 17), (False, 5, 15), (True, 6, 15)):
            pool = GlobalExpertCache(20, 1, 60, round_size=width, adaptive=adaptive)
            self.addCleanup(pool.close)
            for _ in range(2):
                pool.resolve(0, list(range(20)), lambda _: None)
            pool.resolve(1, list(range(5)), lambda _: None)
            # A request larger than the cold queue must still evict
            # unpinned protected slots rather than exceed its budget.
            self.assertEqual(pool.stats()["resident_bytes"], 20)
            self.assertEqual(pool.stats()["evictions"], 5)
            self.assertEqual(pool._protected, kept)

    def test_explicit_option(self):
        for option in (1, "yes", None):
            with self.assertRaises(ValueError):
                validate_cache("mlx", True, None, 512, False, option)
        with self.assertRaises(ValueError):
            validate_cache("mlx", True, None, 0, False, True)
        validate_cache("mlx", True, None, 512, True, True)
