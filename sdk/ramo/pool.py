"""Measured scheduling for independent completions on approved model workers."""

import math
import os
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass
from statistics import median

from .client import RamoError, _integer
from .model import Generation


@dataclass(frozen=True)
class BatchResult:
    outputs: tuple[Generation, ...]
    workers: tuple[str, ...]
    elapsed_ms: float

    @property
    def tokens_per_second(self):
        return sum(len(v.token_ids) for v in self.outputs) * 1000 / self.elapsed_ms


def _prompt_size(prompt):
    if isinstance(prompt, str):
        size = len(prompt.encode("utf-8"))
        if 1 <= size <= 32768:
            return size
    elif isinstance(prompt, (list, tuple)) and 1 <= len(prompt) <= 8191:
        for i in prompt:
            _integer(i, 0, 2**31 - 1)
        return len(prompt)
    raise ValueError("Supply nonempty text or token IDs.")


class _Worker:
    """One interpreter thread owns the model, its client and any leases."""

    def __init__(self, factory):
        self.stack = ExitStack()
        self.thread = ThreadPoolExecutor(max_workers=1)
        self.factory = factory
        self.cost = 0.0

    def open(self):
        self.model = self.stack.enter_context(self.factory())

    def run(self, prompt, limit):
        start = time.perf_counter()
        result = self.model.generate(prompt, max_tokens=limit)
        cost = time.perf_counter() - start
        if (not isinstance(result, Generation) or cost <= 0 or not math.isfinite(cost)
                or type(result.token_ids) is not tuple or len(result.token_ids) > limit
                or any(type(i) is not int or not 0 <= i < 2**31 for i in result.token_ids)):
            raise RamoError("Invalid inference worker result.")
        return result, cost

    def close(self):
        try:
            self.thread.submit(self.stack.close).result()
        finally:
            self.thread.shutdown(wait=True, cancel_futures=True)


class GenerationPool:
    """Open one to eight explicit, trusted model factories in private threads.

    Factories must open the same model and tokenizer with comparable settings.
    Each yields a LocalModel, optionally inside an approved expert context.
    budget() returns the live maximum shareable MiB on the requesting machine.
    Each worker estimate covers its local memory, including runtime overhead.
    """

    def __init__(self, factories, *, required_mib, budget):
        if (not isinstance(factories, dict) or not 1 <= len(factories) <= 8
                or not isinstance(required_mib, dict) or factories.keys() != required_mib.keys()
                or not callable(budget)):
            raise ValueError("Specify trusted factories, matching memory estimates and a live budget.")
        for name, factory in factories.items():
            if not isinstance(name, str) or not name or not name.isprintable() or len(name) > 64 or not callable(factory):
                raise ValueError("Invalid generation worker.")
            _integer(required_mib[name], 1, 65536)
        self._factories = factories.copy()
        self._required = required_mib.copy()
        self._budget = budget
        self._workers = {}
        self._owner = None
        self._ready = False
        self._choice = None

    def __enter__(self):
        if self._owner is not None:
            raise RamoError("This generation pool is already open.")
        self._owner = (os.getpid(), threading.get_ident())
        self._stack = ExitStack()
        try:
            remaining = sum(self._required.values())
            for name, factory in self._factories.items():
                if remaining > _integer(self._budget(), 0, 65536):
                    raise RamoError("The estimated model memory exceeds the live budget.")
                worker = self._workers[name] = _Worker(factory)
                self._stack.callback(worker.close)
                worker.thread.submit(worker.open).result()
                remaining -= self._required[name]
            return self
        except BaseException:
            self.close()
            raise

    def _check(self):
        if self._owner != (os.getpid(), threading.get_ident()):
            raise RamoError("Use the open pool from its owner thread.")

    def close(self):
        if self._owner is not None:
            self._check()
            self._owner = None
            self._ready = False
            self._workers.clear()
            self._stack.close()

    def __exit__(self, *exc):
        self.close()

    def calibrate(self, prompt, *, max_tokens=8, repetitions=3):
        """Use a public calibration prompt. Require identical nonempty generated IDs."""
        self._check()
        _prompt_size(prompt)
        limit = _integer(max_tokens, 1, 128)
        n = _integer(repetitions, 1, 10)
        reference = None
        self._ready = False
        self._choice = None
        try:
            for worker in self._workers.values():
                samples = []
                for i in range(n + 1):
                    self._headroom()
                    result, cost = worker.thread.submit(worker.run, prompt, limit).result()
                    if reference is None:
                        reference = result.token_ids
                    if not reference or result.token_ids != reference:
                        raise RamoError("Worker token IDs disagree. Do not mix these configurations.")
                    if i:
                        samples.append(cost)
                worker.cost = median(samples)
            self._ready = True
            return {name: worker.cost * 1000 for name, worker in self._workers.items()}
        except BaseException:
            self.close()
            raise

    def _headroom(self):
        if not _integer(self._budget(), 0, 65536):
            raise RamoError("Host headroom exhausted. Stopping generation workers.")

    def generate_batch(self, prompts, *, max_tokens=64, goal="throughput"):
        """Schedule independent generations, restore input order, never replay failed jobs."""
        self._check()
        if not self._ready:
            raise RamoError("Calibrate the pool before sending prompts.")
        if goal == "auto":
            goal = self._choice.get((len(prompts), max_tokens), "speed") if self._choice and isinstance(prompts, (list, tuple)) else "speed"
        if goal not in ("speed", "throughput") or not isinstance(prompts, (list, tuple)) or not 1 <= len(prompts) <= 64:
            raise ValueError("Choose speed or throughput and provide 1 to 64 prompts.")
        limit = _integer(max_tokens, 1, 1024)
        inputs = [tuple(p) if isinstance(p, list) else p for p in prompts]
        todo = sorted(range(len(inputs)), key=lambda i: _prompt_size(inputs[i]))
        output, routes = [None] * len(todo), [None] * len(todo)
        start = time.perf_counter()
        # Freeze the single-worker control for the entire batch.
        fastest = min(self._workers, key=lambda key: self._workers[key].cost)
        inflight = {}
        try:
            while todo or inflight:
                ordered = sorted(self._workers.items(), key=lambda item: item[1].cost)
                if goal == "speed":
                    ordered = [(fastest, self._workers[fastest])]
                for name, worker in ordered:
                    if not todo:
                        break
                    if any(w is worker for _, _, w in inflight.values()):
                        continue
                    # Avoid a slow tail if the fastest worker can finish all
                    # remaining jobs before a second worker returns its first.
                    if inflight and worker.cost > ordered[0][1].cost * (len(todo) + 1):
                        continue
                    self._headroom()
                    index = todo.pop()
                    future = worker.thread.submit(worker.run, inputs[index], limit)
                    inflight[future] = (index, name, worker)
                done, _ = wait(inflight, return_when=FIRST_COMPLETED)
                for future in done:
                    index, name, worker = inflight.pop(future)
                    result, elapsed = future.result()
                    worker.cost = (worker.cost * 3 + elapsed) / 4
                    output[index], routes[index] = result, name
        except BaseException:
            for job in inflight:
                job.cancel()
            self.close()
            raise
        return BatchResult(tuple(output), tuple(routes), (time.perf_counter() - start) * 1000)

    def compare(self, prompts, *, max_tokens=8, repetitions=5):
        """Alternate single-worker and concurrent controls and verify every ID.

        The caller explicitly authorizes repeated evaluation of these prompts.
        Automatic mode reuses a decision only for the same batch size and limit
        in this open pool. Calibration invalidates that decision.
        """
        self._check()
        trials = _integer(repetitions, 3, 10)
        _integer(max_tokens, 1, 1024)
        if not isinstance(prompts, (list, tuple)) or not 2 <= len(prompts) <= 64:
            raise ValueError("Compare 2 to 64 independent prompts.")
        measurements = {"speed": [], "throughput": []}
        allocations = []
        reference = None
        self._choice = None
        for index in range(trials):
            for mode in (("speed", "throughput") if index % 2 == 0 else ("throughput", "speed")):
                batch = self.generate_batch(prompts, max_tokens=max_tokens, goal=mode)
                ids = tuple(item.token_ids for item in batch.outputs)
                if reference is None:
                    reference = ids
                if not all(ids) or ids != reference:
                    self.close()
                    raise RamoError("Batch token IDs disagree. Stopping the comparison.")
                measurements[mode].append(batch.tokens_per_second)
                allocations.append(dict(mode=mode, jobs={k: batch.workers.count(k) for k in self._workers}))
        single = median(measurements["speed"])
        parallel = median(measurements["throughput"])
        wins = sum(p > s for p, s in zip(measurements["throughput"], measurements["speed"]))
        decision = "throughput" if parallel >= single * 1.05 and wins * 5 >= trials * 4 else "speed"
        self._choice = {(len(prompts), max_tokens): decision}
        return dict(single_tps=single, parallel_tps=parallel, paired_wins=wins,
                    trials=trials, identical_ids=True, selected=decision,
                    allocations=allocations, tokens_per_second=measurements)
