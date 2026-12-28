"""Offline placement comparisons. No peer, model or optional SDK required."""

import json
import unittest

from summarize_placement import HERE, compare, schedules, work


class PlacementSummaryTests(unittest.TestCase):
    def test_selective_placement_skips_single_position_prefill(self):
        self.assertEqual(work(dict(prompt_tokens=2, tokens=32), True), (0, 0))
        self.assertEqual(work(dict(prompt_tokens=2, tokens=32), False), (33, 33))
        self.assertEqual(work(dict(prompt_tokens=34, tokens=32), True), (2, 33))

    def test_break_even_excludes_upload_and_keeps_non_exchange_time(self):
        local = [dict(elapsed_ms=90), dict(elapsed_ms=110)]
        remote = [dict(elapsed_ms=85), dict(elapsed_ms=145)]
        info = dict(calls=10, upload_ms=700, round_trip_ms=40)
        summary = compare("streamed", [(local, remote, info)])
        self.assertEqual((summary["replies"], summary["wins"]), (2, 1))
        self.assertEqual((summary["local_s"], summary["generation_s"], summary["with_upload_s"]),
                         (0.2, 0.23, 0.93))
        self.assertEqual((summary["exchange_ms_per_call"], summary["break_even_ms_per_call"]), (4, 1))
        for value in (30, 20):
            info["round_trip_ms"] = value
            self.assertIsNone(compare("peer", [(local, remote, info)])["break_even_ms_per_call"])
        info["round_trip_ms"] = 231
        with self.assertRaises(ValueError):
            compare("prefill", [(local, remote, info)])

    def test_checked_in_pairs_match_reference_and_each_transfer(self):
        paths = {name: HERE / f"latency-{name}-m5.csv" for name in ("changes", "held")}
        transfers = json.loads((HERE / "latency-usb-m5-m2pro.json").read_text())
        groups = schedules(paths, transfers)
        self.assertEqual({name: compare(name, pairs)["calls"] for name, pairs in groups.items()},
                         dict(peer=792, streamed=792, prefill=24))
        for change in (dict(released=False), dict(bank_bytes=1), dict(calls=0), dict(route=dict(selected=False)),
                       dict(sent_bytes=1), dict(received_bytes=1),
                       dict(upload_ms=float("nan")), dict(decode_tps=100), dict(round_trip_ms=-1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                schedules(paths, [transfers[0] | change] + transfers[1:])
        with self.assertRaises(ValueError):
            schedules(paths, transfers[1:] + [transfers[1]])
