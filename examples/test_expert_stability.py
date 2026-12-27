"""Run with python -m unittest discover -s examples. No checkpoint required."""

import unittest
from unittest.mock import patch

from compare_stability import combine
from expert_stability import CHANGES, HELD_OUT, decode_stats, measure, options, percentile, schedule


class StabilityTests(unittest.TestCase):
    def test_prefill_first_reuse_excludes_reloads_and_duplicate_hits(self):
        from expert_stability import StreamCounters
        counts = StreamCounters()
        counts(2, {3: 0}, [4, 5], True, {4})
        counts(3, {}, [5], True, None)
        counts(2, {3: 0}, [4], False, None)
        counts(2, {3: 0, 4: 2, 5: 1}, [], False, None)
        counts(3, {5: 1}, [], False, None)
        self.assertEqual(counts.stats(10), dict(prefill_rows=4, prefill_reused=3, prefill_preferred=1,
                                                prefill_loads=3, decode_loads=1, copied_bytes=40))

    def test_distinct_prompt_workload_and_policy(self):
        self.assertEqual(len(CHANGES), 12)
        self.assertEqual(len(set(CHANGES)), len(CHANGES))
        self.assertEqual(len(HELD_OUT), 12)
        self.assertEqual(len(set(CHANGES + HELD_OUT)), 24)
        self.assertEqual(options("adaptive-6000"),
                         dict(stream=True, expert_cache_mib=6000, async_experts=False, adaptive_cache=True))

    def test_decode_counters_include_controls(self):
        from types import SimpleNamespace
        self.assertEqual(sum(decode_stats(object()).values()), 0)
        model = SimpleNamespace(_router=SimpleNamespace(stats=lambda: dict(route_groups=2)),
                                _predictor=SimpleNamespace(stats=lambda: dict(prefetch_hints=1)))
        self.assertEqual(decode_stats(model), dict(route_groups=2, route_hits=0, route_retries=0,
                                                  prefetch_hints=1, prefetch_matches=0))

    def test_adaptive_counters_keep_the_control_schema(self):
        from types import SimpleNamespace
        control = decode_stats(object(), True)
        self.assertEqual(sum(control.values()), 0)
        model = SimpleNamespace(decode_stats=lambda: dict(spec_attempts=2, spec_accepted=4, topic_requests=1))
        adaptive = decode_stats(model, True)
        self.assertEqual(control.keys(), adaptive.keys())
        self.assertEqual(adaptive["spec_attempts"], 2)
        self.assertEqual(adaptive["topic_requests"], 1)
        self.assertEqual(adaptive["auto_switches"], 0)

    def test_schedule(self):
        steps = list(schedule(4, 512))
        self.assertEqual(len(steps), 21)
        self.assertEqual(steps[:6], [("first", 0)] + [("repeat", 0)] * 4 + [("switch", 1)])
        self.assertEqual(steps[-6:], [("return", i) for i in range(3)] + [("new", 3), ("new", 4), ("long", 5)])
        self.assertEqual(list(schedule(4, 0)), steps[:-1])
        self.assertEqual(options("sync-3240"), options("plain-3240"))
        self.assertTrue(options("async-3240")["async_experts"])
        self.assertEqual(options("fixed-10")["resident_layers"], 10)
        for policy in ("fixed-49", "sync-31", "async--10", "fixed", "unknown"):
            with self.assertRaises(ValueError):
                options(policy)

    def test_token_intervals(self):
        class Fake:
            def tokens(self, prompt, limit):
                yield from [1, 2, 3]

            def expert_cache_stats(self):
                return {}

            def peak_bytes(self):
                return 0

        def sample(ms, read):
            return dict(monotonic_ns=ms * 10**6, disk_read_bytes=read,
                        pressure_level=1, system_file_backed_bytes=None, footprint_bytes=None)

        samples = [sample(0, 0), sample(1000, 1000), sample(1200, 1500)]
        ticks = [ms * 10**6 for ms in (1000, 1020, 1080)]
        with (patch("expert_stability.snapshot", side_effect=samples),
              patch("expert_stability.time.monotonic_ns", side_effect=ticks)):
            row = measure(Fake(), [10], 3, [0])
        self.assertEqual(row["decode_tps"], 25)
        self.assertEqual(row["ttft_ms"], 1000)
        self.assertEqual(row["elapsed_ms"], 1200)
        self.assertEqual(row["gap_p95_ms"], 60)
        self.assertEqual(row["late_gaps"], 1)
        self.assertEqual(row["decode_read_bytes"], 500)
        self.assertEqual(row["first_read_bytes"], 1000)
        self.assertEqual(percentile(range(1, 32), 0.95), 30)

    def test_output_equivalence_and_schedule_checks(self):
        row = dict(step="0", case="first", prompt="0", prompt_tokens="5", tokens="32", sdk="1.0",
                   policy="sync-3240", token_sha256="a" * 64, pressure_before="1", pressure_after="1")

        def compared(**changes):
            return list(combine([("old", [row]), ("new", [dict(row, **changes)])]))[-1]["comparable"]

        self.assertEqual(compared(policy="fixed-10"), 1)
        self.assertEqual(compared(token_sha256="b" * 64), 0)
        self.assertEqual(compared(tokens="31"), 0)
        for bad in [dict(pressure_after="2"), dict(prompt_tokens="6"), dict(step="10"),
                    dict(prompt="1"), dict(token_sha256="")]:
            with self.assertRaises(ValueError):
                compared(**bad)


if __name__ == "__main__":
    unittest.main()
