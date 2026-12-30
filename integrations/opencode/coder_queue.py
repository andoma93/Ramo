"""Supplemental throughput test for independent OpenCode work arriving together.

One timed batch has three parents and twelve distinct tasks. No input, output
or grade is used for scheduling beyond the public prompt length and budget.
"""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import sys
import threading
import time

import quality_rates
import quality_trials


CAPS = (512, 256, 128)


class Batch:
    def __init__(self, mode, first):
        self.cluster = mode == "CLUSTER"
        self.lock = threading.Lock()
        self.parents = threading.Barrier(len(CAPS), action=self._start, timeout=60)
        self.end = 0
        self.jobs = {}
        # Put the two longest-budget pairs on different devices. Swap them
        # on reversal. Release all later jobs to whichever slot finishes.
        order = []
        for cap in CAPS:
            prompts = quality_trials.workload(cap)
            order.extend((cap, i) for i in sorted(range(4), key=lambda i: -len(prompts[i].encode())))
        self.initial = {job: 0 for job in order[:4]}
        if self.cluster:
            peer_indices = (0, 3) if first == "LOCAL" else (1, 2)
            self.initial.update({order[i]: 1 for i in peer_indices})
            self.initial.update({job: 0 for job in order[4:6]})
        self.waiting = deque(order[len(self.initial):])

    def _start(self):
        self.origin = time.monotonic_ns()

    def begin(self):
        self.parents.wait()
        return self.origin

    def finish(self):
        with self.lock:
            self.end = max(self.end, time.monotonic_ns())

    def acquire(self, suite, index):
        key = suite, index
        with self.lock:
            if key in self.jobs or suite not in CAPS or index not in range(4):
                raise ValueError("Unexpected or duplicate queued task.")
            future = self.jobs[key] = Future()
            if len(self.jobs) == 12:
                for job, node in self.initial.items():
                    self.jobs[job].set_result(node)
        return future.result(timeout=300)

    def release(self, node):
        with self.lock:
            if self.waiting:
                self.jobs[self.waiting.popleft()].set_result(node)

    def verify(self, runs):
        """Check concurrent admissions across the three overlapping groups."""
        rows = [p for cap in CAPS for p in runs[cap]["placements"]]
        expected = 6 if self.cluster else 4
        if len(rows) != 12 or self.waiting or len(self.jobs) != 12 or self.end <= self.origin:
            raise ValueError("Incomplete queue.")
        intervals = [(p["end_ms"] - p["run_ms"], p["end_ms"], p["remote"] == "true") for p in rows]
        # A concurrent slot can belong to a different OpenCode parent.
        for i, (start, end, node) in enumerate(intervals):
            overlap = any(j != i and peer == node and max(a, start) < min(b, end)
                          for j, (a, b, peer) in enumerate(intervals))
            rows[i]["parallel"] = str(overlap).lower()
        for t, _, _ in intervals:
            active = [remote for start, end, remote in intervals if start <= t < end]
            if len(active) == expected and sum(active) == expected - 4:
                return
        raise ValueError("Queued trial did not reach the requested concurrency.")


def run(workers, measure):
    batches = []
    for first in ("LOCAL", "CLUSTER"):
        sides = {}
        for mode in (first, "CLUSTER" if first == "LOCAL" else "LOCAL"):
            queue = Batch(mode, first)
            with ThreadPoolExecutor(max_workers=3) as pool:
                tasks = {n: pool.submit(measure, workers, n, n, first, mode, queue=queue) for n in CAPS}
                groups = {n: f.result() for n, f in tasks.items()}
            queue.verify(groups)
            elapsed = round((queue.end - queue.origin) / 1e6)
            print("Queue", mode, elapsed, "ms", file=sys.stderr, flush=True)
            sides[mode] = (elapsed, groups)
        batches.append((first, sides))
    return batches


def grade(batches, score, image, build):
    if [first for first, _ in batches] != ["LOCAL", "CLUSTER"]:
        raise ValueError("Both orders are required for the queued comparison.")
    rows = []
    for first, sides in batches:
        groups = [(n, n, first, {mode: sides[mode][1][n] for mode in ("LOCAL", "CLUSTER")}) for n in CAPS]
        details = score(groups, image, build, local_slots=4)
        # Group timings overlap. Always count wall time once per side.
        totals = []
        for key in ("local", "cluster"):
            total = {field: sum(row[key][field] for row in details["rows"])
                     for field in ("tasks", "solved", "passed", "cases", "truncated", "remote_completions")}
            total["elapsed_ms"] = sides[key.upper()][0]
            totals.append(total)
        if totals[0]["remote_completions"] or not 0 < totals[1]["remote_completions"] < 12:
            raise ValueError("Missing or unexpected remote work.")
        regressions = [task for row in details["rows"] for task in row["regressions"]]
        rows.append(dict(first=first, regressions=regressions, scores=details["scores"],
                         identical_texts=sum(row["identical_texts"] for row in details["rows"]),
                         **quality_rates.compare_rates(*totals)))
    totals = [{field: sum(row[key][field] for row in rows)
               for field in rows[0][key] if field != "solved_per_minute"} for key in ("local", "cluster")]
    summary = quality_rates.compare_rates(*totals)
    return dict(build=build, scope="12 queued tasks", rows=rows, summary=summary,
                both_orders_over_target=summary["over_40_percent"] and all(
                    row["over_40_percent"] and not row["regressions"] for row in rows))
