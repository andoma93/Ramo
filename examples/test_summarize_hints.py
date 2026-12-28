"""Synthetic timing and reference checks for the hint profile report."""

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_hints import ROW_BYTES, summarize


class HintSummaryTests(unittest.TestCase):
    def setUp(self):
        self.reference = [dict(step=str(i), prompt=str(i), prompt_tokens="5", tokens="32",
                               case="first" if not i else "switch", token_sha256=f"{i:064x}",
                               comparable="1") for i in range(12)]
        self.batches = [
            ["first", 9, "none", 1, 0, 9, 1000, 2000],
            ["first", 12, "none", 2, 0, 24, 5000, 10000],
            ["decode", 1, "all", 4, 4, 0, 0, 40000],
            ["decode", 2, "some", 2, 2, 2, 3000, 8000],
        ]
        config = dict(sdk="fixture", policy="adaptive_async-5120", active_mib="5120", native="1",
                      mapped_layers="3", packed="0", direct_groups="0", dynamic_reserve="0",
                      reserve_round="0", prefill_guard="0", bypassed="0", pressure_before="1",
                      pressure_after="1", readers="4", split_min="1", cost_aware="0", read_policy="rows",
                      hint_window="4096", hints="7", misses="41", prefill_loads="33", decode_loads="8",
                      copied_bytes=str(41 * ROW_BYTES), decode_copy_bytes=str(8 * ROW_BYTES),
                      decode_copy_calls="6", decode_advice_calls="2", decode_advice_ns="3000",
                      decode_copy_ns="48000", first_gather_ms="0.03", decode_gather_ms="0.08",
                      hint_batches=json.dumps(self.batches))
        self.rows = [{k: v for k, v in (r | config).items() if k != "comparable"} for r in self.reference]

    def test_weighted_times_by_phase_and_reuse(self):
        first, all_recent, some = summarize(self.rows, self.reference)
        self.assertEqual((first["phase"], first["misses"], first["calls"], first["loads"]),
                         ("first", "9+", 36, 396))
        self.assertEqual((first["advice_us"], first["copy_us"]), (2, 4))
        self.assertEqual((all_recent["advice_us"], all_recent["copy_us"], all_recent["advice_calls"]),
                         (0, 10, 0))
        self.assertEqual((some["reuse"], some["misses"], some["recent"], some["advised"], some["advice_us"]),
                         ("some", 2, 24, 24, 1.5))

    def test_control_advises_all_rows_including_repeats(self):
        self.batches[2][5:7] = [4, 8000]
        self.batches[3][5] = 4
        for row in self.rows:
            row.update(hint_window="0", hints="9", hint_batches=json.dumps(self.batches),
                       decode_advice_calls="6", decode_advice_ns="11000")
        for group in summarize(self.rows, self.reference):
            self.assertEqual(group["loads"], group["advised"])
            self.assertEqual(group["calls"], group["advice_calls"])

    def test_rejects_bad_buckets(self):
        for invalid in ("{}", "null", "[]", "[", json.dumps(self.batches * 2), "[[1,2]]"):
            self.reject(hint_batches=invalid)
        for i, j, value in ((0, 0, "prefill"), (0, 1, 129), (0, 2, "rare"), (0, 3, 0),
                            (0, 3, True), (0, 4, 1), (0, 6, 0), (0, 7, -1), (2, 1, 9), (2, 4, 3),
                            (2, 5, 1), (2, 6, 2), (3, 2, "all"), (3, 3, 2.0), (3, 4, 1), (3, 4, 3)):
            with self.subTest(bucket=i, field=j, value=value):
                batches = [b.copy() for b in self.batches]
                batches[i][j] = value
                self.reject(hint_batches=json.dumps(batches))

    def reject(self, **changes):
        with self.assertRaises(ValueError):
            summarize(self.rows[:-1] + [self.rows[-1] | changes], self.reference)

    def test_refuses_changed_answers_budgets_and_inconsistent_totals(self):
        with self.assertRaises(ValueError):
            summarize(self.rows[:-1], self.reference)
        with self.assertRaises(ValueError):
            summarize([r | {"active_mib": "4096"} for r in self.rows], self.reference)
        self.reject(token_sha256="b" * 64)
        self.reject(hint_window="2048")
        self.reject(pressure_after="2")
        self.reject(bypassed="1")
        for field in ("prompt_tokens", "tokens", "active_mib", "hints", "misses", "prefill_loads",
                      "decode_loads", "copied_bytes", "decode_copy_bytes", "decode_advice_ns", "decode_copy_ns",
                      "decode_advice_calls", "decode_copy_calls", "first_gather_ms", "decode_gather_ms"):
            with self.subTest(field=field):
                self.reject(**{field: "0"})


if __name__ == "__main__":
    unittest.main()
