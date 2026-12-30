"""Checks for the separate 12-task throughput test."""

from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time
import unittest
from unittest.mock import patch

import coder_queue as queue
import coder_trials as trials


class QueueTests(unittest.TestCase):
    def test_fill_then_refill(self):
        for mode, n in (("LOCAL", 4), ("CLUSTER", 6)):
            batch = queue.Batch(mode, "LOCAL")
            barrier = threading.Barrier(n, timeout=5)

            def task(job):
                node = batch.acquire(*job)
                if job in batch.initial:
                    barrier.wait()
                # Use a fixed common interval for the first wave.
                batch.release(node)
                return job, node

            jobs = [(cap, i) for cap in reversed(queue.CAPS) for i in range(4)]
            with ThreadPoolExecutor(max_workers=12) as pool:
                results = dict(pool.map(task, jobs))
            self.assertEqual(len(results), 12)
            self.assertEqual({k: results[k] for k in batch.initial}, batch.initial)
            self.assertEqual(sum(batch.initial.values()), n - 4)
            self.assertFalse(batch.waiting)
            with self.assertRaises(ValueError):
                batch.acquire(256, 1)
            batch.origin, batch.end = 1, 200
            runs = {cap: dict(placements=[dict(remote=str(bool(results[cap, i])).lower(),
                         end_ms=10 if (cap, i) in batch.initial else 20+i,
                         run_ms=3) for i in range(4)]) for cap in queue.CAPS}
            batch.verify(runs)
            for i, cap in enumerate(queue.CAPS):
                for j, p in enumerate(runs[cap]["placements"]):
                    p["end_ms"] = 20*i + 4*j
            with self.assertRaises(ValueError):
                batch.verify(runs)

    def test_overlap_uses_batch_elapsed_time_and_rejects_quality_loss(self):
        def fake_measure(workers, suite, cap, first, mode, *, queue):
            origin = queue.begin()
            def job(i):
                node = queue.acquire(suite, i)
                barrier_jobs[mode].wait(timeout=5)
                queue.release(node)
                return dict(prompt=str(10+i), slots="2" if node else "4", remote=str(bool(node)).lower(),
                            parallel="true", hedge="false", recovered="false", run_ms=20,
                            end_ms=20 if (suite, i) in queue.initial else 50)
            with ThreadPoolExecutor(max_workers=4) as pool:
                placements = list(pool.map(job, range(4)))
            queue.finish()
            return dict(local_pair_available=True, remote_jobs=sum(p["remote"]=="true" for p in placements),
                        placements=placements, elapsed_ms=max(1, (time.monotonic_ns()-origin)//1_000_000),
                        results=[dict(text="code", prompt_tokens=i+10, completion_tokens=60, finish="stop")
                                 for i in range(4)])
        barrier_jobs = {"LOCAL": threading.Barrier(4), "CLUSTER": threading.Barrier(6)}
        batches = queue.run([], fake_measure)
        for _, sides in batches:
            for mode in ("LOCAL", "CLUSTER"):
                sides[mode] = (60000 if mode == "LOCAL" else 40000, sides[mode][1])
        with patch.object(trials.quality_trials, "check", return_value=("pass", True, 7)):
            report = queue.grade(batches, trials.score, "image", "test")
            self.assertEqual(report["summary"]["local"]["solved_per_minute"], 12)
            self.assertEqual(report["summary"]["gain_percent"], 50)
            self.assertTrue(report["both_orders_over_target"])
            self.assertNotIn('"text"', json.dumps(report))
            batches[0][1]["CLUSTER"][1][512]["results"][1]["finish"] = "length"
            failed = queue.grade(batches, trials.score, "image", "test")
            self.assertTrue(failed["rows"][0]["regressions"])
            self.assertFalse(failed["both_orders_over_target"])


if __name__ == "__main__":
    unittest.main()
