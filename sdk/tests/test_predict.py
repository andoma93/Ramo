"""CPU-only checks of causal advice, independent from Metal and the file cache."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo._predict import Predictor
from ramo._resident import GlobalExpertCache
from ramo import _read_ahead as ahead


class Advice:
    """A read-advice double with a shared submission log and per-reader counters."""

    def __init__(self):
        self.log = []
        self.submissions = 0
        self.enabled = True
        self.fail = False

    def submit(self, spans, selected):
        if self.fail:
            self.enabled = False
            return
        self.submissions += 1
        self.log.append((spans, tuple(selected)))


class PredictorTests(unittest.TestCase):
    def setUp(self):
        self.advice = Advice()
        self.plan = Predictor()
        self.spans = list(range(48))
        self.pool = self.cache()

    def cache(self, slots=12, size=1):
        pool = GlobalExpertCache(slots * size, size, 6144, round_size=384)
        self.addCleanup(pool.close)
        return pool

    def observe(self, layer, ids=(7,)):
        self.plan.observe(layer, ids, self.pool, self.advice, self.spans)

    def step(self, ids=(7,)):
        start = len(self.advice.log)
        for layer in self.spans:
            self.observe(layer, ids)
        return self.advice.log[start:]

    def test_four_prior_observations_and_only_one_layer_ahead(self):
        for _ in range(4):
            self.assertEqual(self.step((5, 1, 4)), [])
        self.observe(0, (6,))
        self.assertEqual(self.advice.log, [(1, (5,))])
        self.assertEqual(self.plan.stats(), dict(prefetch_hints=1, prefetch_matches=0))
        self.observe(1, (1, 5))
        self.assertEqual(self.plan.stats(), dict(prefetch_hints=1, prefetch_matches=1))
        self.assertEqual(self.advice.submissions, 0)
        self.assertEqual(self.pool.stats()["resident_bytes"], 0)

    def test_forecast_filters_residents_and_expires_at_the_next_route(self):
        self.pool = self.cache(2048)
        self.pool.resolve(1, [4], lambda _: None)
        self.plan.forecast = [0, 3, 4]
        self.observe(0)
        self.assertEqual(self.advice.log, [(1, (3,))])
        self.assertIsNone(self.plan.forecast)
        self.observe(1, [3, 4])
        self.assertEqual(self.plan.stats(), dict(prefetch_hints=1, prefetch_matches=1))
        self.plan.forecast = [1]
        self.plan.reset()
        self.assertIsNone(self.plan.forecast)

    def test_longest_streak_first_and_miss_breaks_streak(self):
        # Only layer 1 has a stable selection.
        for n in range(5):
            for layer in self.spans:
                route = (3, 5) if n else (5,)
                self.observe(layer, route if layer == 1 else (n,))
        self.assertEqual(self.advice.log, [(1, (5,))])
        self.observe(0)
        self.assertEqual(self.advice.log[-1], (1, (5,)))
        self.observe(1, (3,))
        self.assertEqual(self.plan.stats(), dict(prefetch_hints=2, prefetch_matches=1))
        for layer in self.spans[2:]:
            self.observe(layer)
        self.observe(0)
        self.assertEqual(self.advice.log[-1], (1, (3,)))

    def test_skip_resident_hot_and_cold_without_changing_lru(self):
        self.pool.resolve(1, [5, 2], lambda _: None)
        self.pool.resolve(1, [2], self.fail)
        before = self.pool.stats(), self.pool._cold.copy(), self.pool._hot.copy()
        for _ in range(4):
            self.step((2, 5, 0))
        self.observe(0)
        self.assertEqual(self.advice.log, [(1, (0,))])
        self.assertEqual((self.pool.stats(), self.pool._cold, self.pool._hot), before)
        # Another operation making it resident before use cannot count as a match.
        self.pool.resolve(1, [0], lambda _: None)
        self.observe(1, [0])
        self.assertEqual(self.plan.stats()["prefetch_matches"], 0)

    def test_request_reset_discards_even_pending_forecasts(self):
        for _ in range(4):
            self.step()
        self.observe(0)
        self.plan.reset()
        self.assertEqual(self.plan.stats(), dict(prefetch_hints=1, prefetch_matches=0))
        self.assertIsNone(self.plan._reader)
        self.assertFalse(self.plan._runs)
        for _ in range(4):
            self.assertEqual(self.step(), [])
        self.assertEqual(self.plan.stats(), dict(prefetch_hints=1, prefetch_matches=0))

    def test_token_quota_grows_after_hits_and_backs_off_after_misses(self):
        counts = [len(self.step()) for _ in range(8)]
        self.assertEqual(counts, [0, 0, 0, 0, 4, 4, 8, 8])
        wrong = self.step((1,))
        self.assertEqual(len(wrong), 8)
        self.assertEqual(len(set(layer for layer, _ in wrong)), 8)
        self.assertTrue(all(layer != 0 and ids == (7,) for layer, ids in wrong))
        for _ in range(3):
            self.assertEqual(self.step((1,)), [])
        self.assertEqual(len(self.step((1,))), 1)

    def test_byte_budget_and_large_or_unsupported_pools(self):
        for size, slots, expected in ((10 * 1024**2, 12, 2), (25 * 1024**2, 12, 0),
                                      (1, 2048, 0), (1, 7, 0)):
            with self.subTest(size=size, slots=slots):
                self.plan.reset()
                self.pool = self.cache(slots, size)
                for _ in range(5):
                    log = self.step()
                self.assertEqual(len(log), expected)

    def test_unavailable_or_failed_advice_leaves_demand_reader_usable(self):
        self.advice.enabled = False
        for _ in range(5):
            self.assertEqual(self.step(), [])
        self.advice.enabled = True
        self.advice.fail = True
        for _ in range(5):
            self.assertEqual(self.step(), [])
        self.assertEqual(self.plan.stats(), dict(prefetch_hints=0, prefetch_matches=0))
        self.assertTrue(self.advice.enabled)
        self.advice.fail = False
        self.advice.submit(2, (4,))
        self.assertEqual(self.advice.log, [(2, (4,))])

    def test_native_advisor_borrows_descriptors_and_isolates_errors(self):
        advisor = ahead.ReadAhead()
        self.addCleanup(advisor.close)
        mapping, source = object(), Mock()
        advisor.enabled = True
        advisor.files[id(mapping)] = source
        spans = [[(mapping, i * 128, 16) for i in range(9)]] * 48
        submit = Mock(side_effect=[OSError("unsupported"), 0])
        with patch.object(ahead, "fcntl", SimpleNamespace(fcntl=submit)):
            for _ in range(6):
                for layer in self.spans:
                    self.plan.observe(layer, [0], self.pool, advisor, spans)
            self.plan.reset()
            self.assertEqual(submit.call_count, 1)
            self.assertTrue(advisor.enabled)
            self.assertEqual(advisor.submissions, 0)
            self.assertEqual(self.plan.stats()["prefetch_hints"], 0)
            source.close.assert_not_called()
            advisor.submit(spans[0], [1])
            self.assertEqual(advisor.submissions, 1)

    def test_discontinuous_input_cannot_extend_a_streak(self):
        for _ in range(3):
            self.step()
        self.observe(0)
        self.observe(2)
        self.assertFalse(self.plan._runs)
        self.observe(0, range(9))
        self.assertFalse(self.plan._runs)
        self.assertEqual(self.step(), [])

    def test_identical_assignments_and_stats_with_real_evictions(self):
        reference = self.cache()
        for n in range(16):
            for layer in self.spans:
                ids = [9, 0, 1, 4, 10 + n, 30 + n, 5, 6]
                expected, actual = {}, {}
                baseline = reference.resolve(layer, ids, expected.update)
                self.observe(layer, ids)
                slots = self.pool.resolve(layer, ids, actual.update)
                self.assertEqual(slots, baseline)
                self.assertEqual(expected, actual)
        self.assertGreater(self.pool.stats()["evictions"], 0)
        self.assertEqual(self.pool.stats(), reference.stats())
        self.assertEqual(self.pool._hot, reference._hot)
        self.assertEqual(self.pool._cold, reference._cold)
        self.assertGreater(self.plan.stats()["prefetch_matches"], 0)


if __name__ == "__main__":
    unittest.main()
