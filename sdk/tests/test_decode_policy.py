"""Causal proposals, prefix acceptance and online scheduling without a model."""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo._decode_policy import DecodePolicy, PromptLookup, verify


class PromptLookupTests(unittest.TestCase):
    def test_longest_match_known_continuation_and_limit(self):
        lookup = PromptLookup([1, 2, 3, 4, 5, 6, 7, 8, 9, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(lookup.propose(4), [7, 8, 9])
        self.assertEqual(lookup.propose(2), [7])
        self.assertEqual(lookup.propose(1), [])
        self.assertEqual(PromptLookup([1, 2, 3, 4]).propose(4), [])

    def test_failure_pauses_proposals_without_losing_context(self):
        lookup = PromptLookup([1, 2, 3, 4] * 2)
        lookup.feedback(3, 0)
        for token in [1, 2, 3, 4, 1, 2]:
            self.assertEqual(lookup.propose(4), [])
            lookup.append(token)
        self.assertEqual(lookup.propose(4), [3, 4, 1])
        self.assertEqual(PromptLookup([1, 2, 3, 4, 1, 2, 3]).propose(4), [])

    def test_long_history_is_bounded_and_new_request_starts_empty(self):
        lookup = PromptLookup(list(range(5000)))
        for i in range(5000, 10000):
            lookup.append(i)
        self.assertLessEqual(len(lookup.ids), 4096)
        self.assertLessEqual(len(lookup.positions), 4096 * 5)
        self.assertEqual(PromptLookup([8000, 8001]).propose(4), [])


class VerifyTests(unittest.TestCase):
    def test_commit_only_through_first_mismatch_and_trim_every_layer(self):
        for matched in range(4):
            with self.subTest(matched=matched):
                draft = [1, 2, 3]
                predictions = draft[:matched] + [4] * (4 - matched)
                cache = [Mock() for _ in range(3)]
                for layer in cache:
                    layer.trim.return_value = 3 - matched
                self.assertEqual(verify(draft, predictions, set(), cache), draft[:matched] + [4])
                for layer in cache:
                    if matched == 3:
                        layer.trim.assert_not_called()
                    else:
                        layer.trim.assert_called_once_with(3 - matched)

    def test_stop_token_discards_suffix_even_on_a_match(self):
        layer = Mock()
        layer.trim.return_value = 2
        self.assertEqual(verify([2, 9, 4], [2, 9, 4, 1], {9}, [layer]), [2, 9])
        layer.trim.assert_called_once_with(2)

    def test_incomplete_target_or_rollback_fails_closed(self):
        with self.assertRaises(RuntimeError):
            verify([1], [1], set(), [])
        layer = Mock()
        layer.trim.return_value = 1
        with self.assertRaises(RuntimeError):
            verify([1, 2], [4, 2, 8], set(), [layer])


class AutomaticTests(unittest.TestCase):
    def window(self, policy, misses, latency=0.04, advice=True):
        for _ in range(6):
            policy.observe(latency, misses, advice)
        return policy.mode

    def test_group_only_on_sustained_hits_with_hysteresis(self):
        p = DecodePolicy()
        self.assertEqual(self.window(p, 0), "group")
        self.assertEqual(self.window(p, 18), "group")
        self.assertEqual(self.window(p, 32), "fused")
        self.assertEqual(p.counts["auto_routed"], 12)
        self.assertEqual(p.counts["auto_switches"], 2)

    def test_forecast_requires_slow_misses_and_observed_benefit(self):
        p = DecodePolicy()
        self.assertEqual(self.window(p, 80, advice=False), "fused")
        self.assertEqual(self.window(p, 80, 0.02), "fused")
        self.assertEqual(self.window(p, 80), "forecast")
        self.assertEqual(self.window(p, 80, 0.032), "forecast")
        self.assertEqual(self.window(p, 80, 0.046), "fused")
        self.assertEqual(self.window(p, 80), "fused")
        self.assertEqual(p.counts["auto_prefetched"], 12)
        p.reset()
        self.assertEqual(p.backoff, 0)
        self.assertIsNone(p.trial)
        self.assertEqual(p.counts["auto_prefetched"], 12)

    def test_disabled_scheduler_preserves_manual_choice(self):
        p = DecodePolicy(automatic=False)
        self.assertEqual(self.window(p, 0), "fused")
        self.assertEqual(sum(p.counts.values()), 0)
        p.record(3, 1)
        self.assertEqual(p.counts["spec_proposed"], 3)
        self.assertEqual(p.counts["spec_rejected"], 2)
