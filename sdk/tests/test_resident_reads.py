"""Check resident copy timings with fake clocks and no native dependencies."""

from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
import resident_reads as probe


class ResidentReadTests(unittest.TestCase):
    def test_handoff_excludes_the_same_workers_native_call(self):
        for queued_first in (True, False):
            with self.subTest(queued_first=queued_first):
                pool, read = Mock(), Mock()
                pool.submit.return_value.result.return_value = 120
                ticks = [10, 190, 210, 260] if queued_first else [10, 60, 110, 290]
                request = (read, {3: 0}, 4, True)
                with patch.object(probe, "perf_counter_ns", side_effect=ticks):
                    times = probe.sample(pool, request, queued_first)
                self.assertEqual(times, (50, 120, 60, 180))
                read.assert_called_once_with({3: 0}, 4, False, True)
                pool.submit.assert_called_once_with(probe.native_time, *request)

    def test_percentiles_use_individual_handoffs(self):
        samples = [(1000 * n, 1000 * n, 1000 * (21 - n), 21000) for n in range(1, 21)]
        samples[-1] = (20000, 20000, 60000, 80000)
        result = probe.summary(samples)
        self.assertEqual(result["inline_p50_us"], 10.5)
        self.assertEqual(result["queued_native_p95_us"], 19)
        self.assertEqual(result["handoff_p50_us"], 11.5)
        self.assertEqual(result["handoff_p95_us"], 20)
        self.assertEqual(result["queued_p95_us"], 21)


if __name__ == "__main__":
    unittest.main()
