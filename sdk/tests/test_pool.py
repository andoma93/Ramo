"""Offline generation scheduling with deterministic clocks and real owner threads."""

import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import BatchResult, Generation, GenerationPool, LeaseEnded, RamoError
from ramo import pool as pool_module


def answer(prompt, ids=(1,)):
    return Generation(str(prompt), ids, len(prompt), 1.0, None, 1.0, None)


class Clock:
    """Workers spend scripted seconds. The caller measures a one-second batch."""

    def __init__(self):
        self.owner = threading.current_thread()
        self.local = threading.local()

    def spend(self, seconds):
        self.local.now = getattr(self.local, "now", 0.0) + seconds

    def perf_counter(self):
        if threading.current_thread() is self.owner:
            self.spend(1)
        return getattr(self.local, "now", 0.0)


class Model:
    """A factory and single-use handle that rejects cross-thread or overlapping calls."""

    def __init__(self, clock, cost=1):
        self.clock, self.cost = clock, cost
        self.owner = None
        self.busy = threading.Lock()
        self.calls = []
        self.closed = 0
        self.on_open = self.on_close = lambda: None
        self.reply = answer

    def __call__(self):
        if self.owner is not None or threading.current_thread() is self.clock.owner:
            raise AssertionError("Factory must run once on a private thread.")
        self.owner = threading.current_thread()
        return self

    def check_owner(self):
        if threading.current_thread() is not self.owner or self.closed or self.busy.locked():
            raise AssertionError("Handle used outside its owner thread or lifetime.")

    def __enter__(self):
        self.check_owner()
        self.on_open()
        return self

    def generate(self, prompt, *, max_tokens):
        self.check_owner()
        with self.busy:
            self.calls.append((prompt, max_tokens))
            self.clock.spend(self.cost)
            return self.reply(prompt)

    def __exit__(self, *exc):
        self.check_owner()
        self.closed += 1
        self.on_close()


class PoolTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        timer = patch.object(pool_module, "time", self.clock)
        timer.start()
        self.addCleanup(timer.stop)
        self.fast = Model(self.clock, cost=2)
        self.other = Model(self.clock, cost=3)
        self.available = 100

    def pool(self):
        return GenerationPool({"first": self.fast, "second": self.other},
                              required_mib={"first": 60, "second": 40}, budget=lambda: self.available)

    def assert_released(self, *models):
        for model in models or (self.fast, self.other):
            self.assertEqual(model.closed, 1)
            self.assertFalse(model.owner.is_alive())

    def test_explicit_worker_names_factories_and_memory_bounds(self):
        for names in ([], [str(i) for i in range(9)], [""], ["a\nb"], ["x" * 65], [1]):
            with self.subTest(names=names), self.assertRaises(ValueError):
                GenerationPool(dict.fromkeys(names, self.fast), required_mib=dict.fromkeys(names, 1),
                               budget=lambda: 65536)
        for required in ({}, {"other": 1}, {"a": 0}, {"a": -1}, {"a": True}, {"a": 1.0}, {"a": 65537}):
            with self.subTest(required=required), self.assertRaises(ValueError):
                GenerationPool({"a": self.fast}, required_mib=required, budget=lambda: 65536)
        with self.assertRaises(ValueError):
            GenerationPool({"a": None}, required_mib={"a": 1}, budget=lambda: 10)
        with self.assertRaises(ValueError):
            GenerationPool({"a": self.fast}, required_mib={"a": 1}, budget=None)
        self.assertIsNone(self.fast.owner)

    def test_combined_estimate_checked_before_any_open(self):
        for available in (0, 99, -1, 65537, True, 100.0, None):
            self.available = available
            with self.subTest(available=available), self.assertRaises((ValueError, RamoError)), self.pool():
                self.fail("An invalid or insufficient budget opened a pool.")
            self.assertIsNone(self.fast.owner)
            self.assertIsNone(self.other.owner)

    def test_exact_protocol_ceiling_and_copied_configuration(self):
        factories, estimates = {"a": self.fast}, {"a": 65536}
        pool = GenerationPool(factories, required_mib=estimates, budget=lambda: 65536)
        factories.clear()
        estimates.clear()
        with pool:
            self.assertEqual(pool.calibrate("test", repetitions=1), {"a": 2000})
        self.assert_released(self.fast)

    def test_memory_drop_between_opens_releases_first_handle(self):
        self.fast.on_open = lambda: setattr(self, "available", 39)
        with self.assertRaises(RamoError), self.pool():
            self.fail("A worker opened after its budget was lost.")
        self.assert_released(self.fast)
        self.assertIsNone(self.other.owner)

    def test_exact_remaining_memory_suffices_for_second_open(self):
        self.fast.on_open = lambda: setattr(self, "available", 40)
        with self.pool():
            self.assertIsNotNone(self.other.owner)
        self.assert_released()

    def test_failed_open_and_failed_close_release_other_handles(self):
        def error():
            raise RuntimeError("model error")

        self.other.on_open = error
        with self.assertRaisesRegex(RuntimeError, "model error"), self.pool():
            self.fail("Unexpected pool entry")
        self.assert_released(self.fast)
        self.assertFalse(self.other.owner.is_alive())
        self.assertEqual(self.other.closed, 0)
        self.fast, self.other = Model(self.clock), Model(self.clock)
        self.other.on_close = error
        with self.assertRaisesRegex(RuntimeError, "model error"), self.pool():
            pass
        self.assert_released()

    def test_owner_only_and_calibration_required(self):
        pool = self.pool()
        with self.assertRaises(RamoError):
            pool.calibrate("public")
        with pool, ThreadPoolExecutor(max_workers=1) as stranger:
            with self.assertRaises(RamoError):
                pool.__enter__()
            with self.assertRaises(RamoError):
                pool.generate_batch(["private"])
            self.assertFalse(self.fast.calls or self.other.calls)
            pool.calibrate("public", repetitions=1)
            for fn, args in ((pool.close, ()), (pool.calibrate, ("wrong",)),
                             (pool.generate_batch, (["wrong"],))):
                with self.assertRaises(RamoError):
                    stranger.submit(fn, *args).result(timeout=10)
            self.assertEqual(self.fast.calls, [("public", 8)] * 2)
            self.assertEqual(self.other.calls, self.fast.calls)
        pool.close()
        with self.assertRaises(RamoError):
            pool.generate_batch(["closed"])
        self.assert_released()

    def test_calibration_excludes_warmup_and_uses_median_elapsed_time(self):
        costs = iter([1, 20, 2, 1])
        self.fast.cost = 99

        def replay(prompt):
            self.fast.cost = next(costs)
            return answer(prompt)

        self.fast.reply = replay
        with self.pool() as pool:
            self.assertEqual(pool.calibrate("public", max_tokens=4), {"first": 2000, "second": 3000})
            self.assertEqual(self.fast.calls, [("public", 4)] * 4)
            self.assertEqual(self.other.calls, self.fast.calls)

    def test_calibration_rejects_empty_changed_or_reordered_ids_even_on_warmup(self):
        for worker, trial, ids in ((0, 1, ()), (0, 2, (2, 1)), (1, 1, (1, 3)), (1, 3, (1,))):
            with self.subTest(worker=worker, trial=trial, ids=ids):
                self.fast, self.other = Model(self.clock), Model(self.clock)
                chosen = (self.fast, self.other)[worker]
                self.fast.reply = self.other.reply = lambda prompt: answer(prompt, (1, 2))
                chosen.reply = lambda prompt: answer(prompt, ids if len(chosen.calls) == trial else (1, 2))
                with self.pool() as pool:
                    with self.assertRaises(RamoError):
                        pool.calibrate("identical text", repetitions=2)
                    self.assertEqual(len(chosen.calls), trial)
                    self.assert_released()
                    with self.assertRaises(RamoError):
                        pool.generate_batch(["never"])

    def test_invalid_result_or_duration_closes_pool(self):
        for duration, reply in ((0, answer), (-1, answer), (float("nan"), answer),
                                (float("inf"), answer), (1, lambda _: object())):
            self.fast, self.other = Model(self.clock, duration), Model(self.clock)
            self.fast.reply = reply
            with self.subTest(duration=duration), self.pool() as pool:
                with self.assertRaises(RamoError):
                    pool.calibrate("test", repetitions=1)
                self.assert_released()

    def test_numeric_equality_cannot_mask_malformed_or_oversized_ids(self):
        for ids in ((True,), (1.0,), [1], None, ("1",), (-1,), (2**31,), (1, 2)):
            self.fast, self.other = Model(self.clock), Model(self.clock)
            self.other.reply = lambda prompt: answer(prompt, ids)
            with self.subTest(ids=ids), self.pool() as pool:
                with self.assertRaisesRegex(RamoError, "Invalid inference worker result"):
                    pool.calibrate("public", max_tokens=1, repetitions=1)
                self.assertEqual(self.other.calls, [("public", 1)])
                self.assert_released()

    def test_invalid_batch_output_is_not_replayed_on_idle_worker(self):
        with self.pool() as pool:
            self.fast.reply = self.other.reply = lambda prompt: answer(prompt, (0, 2**31 - 1))
            pool.calibrate("public", max_tokens=2, repetitions=1)
            self.fast.reply = lambda prompt: answer(prompt, (False,))
            with self.assertRaises(RamoError):
                pool.generate_batch(["single"])
            self.assertEqual(self.fast.calls[2:], [("single", 64)])
            self.assertEqual(len(self.other.calls), 2)
            self.assert_released()

    def test_headroom_loss_during_calibration_and_during_batch(self):
        def exhaust(prompt):
            self.available = 0
            return answer(prompt)

        for phase in ("calibration", "batch"):
            self.available = 100
            self.fast, self.other = Model(self.clock), Model(self.clock)
            with self.subTest(phase=phase), self.pool() as pool:
                if phase == "batch":
                    pool.calibrate("public", repetitions=1)
                self.fast.reply = exhaust
                with self.assertRaises(RamoError):
                    if phase == "batch":
                        pool.generate_batch(["next", "longest"], goal="speed")
                    else:
                        pool.calibrate("public", repetitions=1)
                self.assertEqual(len(self.fast.calls), 3 if phase == "batch" else 1)
                self.assertEqual(len(self.other.calls), 2 if phase == "batch" else 0)
                self.assert_released()

    def test_private_threads_overlap_and_return_inputs_in_original_order(self):
        running, last_started = threading.Event(), threading.Event()

        def first(prompt):
            running.set()
            self.assertTrue(last_started.wait(10), "The second worker never accepted another job.")
            return answer(prompt)

        def second(prompt):
            self.assertTrue(running.wait(10), "The first worker did not overlap this job.")
            if prompt == "x":
                last_started.set()
            return answer(prompt)

        with self.pool() as pool:
            self.assertIsNot(self.fast.owner, self.other.owner)
            pool.calibrate("public", repetitions=1)
            self.fast.reply, self.other.reply = first, second
            result = pool.generate_batch(["longest", "x", [3, 5]], max_tokens=4, goal="throughput")
            self.assertIsInstance(result, BatchResult)
            self.assertEqual(result.outputs, (answer("longest"), answer("x"), answer((3, 5))))
            self.assertEqual(result.workers, ("first", "second", "second"))
            self.assertEqual(self.other.calls[2:], [((3, 5), 4), ("x", 4)])
            self.assertEqual(result.elapsed_ms, 1000)
            self.assertEqual(result.tokens_per_second, 3)
        self.assert_released()

    def test_speed_and_slow_tail_avoidance(self):
        for goal, cost in (("speed", 3), ("throughput", 20)):
            self.fast, self.other = Model(self.clock, cost), Model(self.clock, 2)
            with self.subTest(goal=goal), self.pool() as pool:
                pool.calibrate("public", repetitions=1)
                result = pool.generate_batch(("a", "bbb", "cc"), goal=goal)
                self.assertEqual(result.workers, ("second",) * 3)
                self.assertEqual(len(self.fast.calls), 2)
                self.assertEqual(self.other.calls[2:], [("bbb", 64), ("cc", 64), ("a", 64)])

    def test_speed_keeps_one_worker_for_the_batch_then_adapts(self):
        with self.pool() as pool:
            pool.calibrate("public", repetitions=1)
            self.fast.cost = 20
            batch = pool.generate_batch(["a"] * 64, goal="speed")
            self.assertEqual(batch.workers, ("first",) * 64)
            self.assertEqual(pool.generate_batch(["b"], goal="speed").workers, ("second",))

    def test_failed_inflight_generation_never_replayed_on_other_worker(self):
        both = threading.Barrier(2, timeout=10)

        def fail(prompt):
            both.wait()
            raise LeaseEnded("Revoked")

        def complete(prompt):
            both.wait()
            return answer(prompt)

        with self.pool() as pool:
            pool.calibrate("public", repetitions=1)
            self.fast.reply, self.other.reply = fail, complete
            with self.assertRaisesRegex(LeaseEnded, "Revoked"):
                pool.generate_batch(["long", "a"], max_tokens=6, goal="throughput")
            self.assertEqual(self.fast.calls[2:], [("long", 6)])
            self.assertEqual(self.other.calls[2:], [("a", 6)])
            self.assert_released()
            with self.assertRaises(RamoError):
                pool.generate_batch(["long"])

    def test_invalid_inputs_never_reach_handles(self):
        with self.pool() as pool:
            for kwargs in (dict(max_tokens=0), dict(max_tokens=129), dict(repetitions=True),
                           dict(repetitions=0), dict(repetitions=11)):
                with self.assertRaises(ValueError):
                    pool.calibrate("public", **kwargs)
            self.assertFalse(self.fast.calls or self.other.calls)
            pool.calibrate("public", repetitions=1)
            for inputs in ("one", [], ["x"] * 65, ["valid", ""], ["é" * 16385], [[0] * 8192],
                           [[]], [[True]], [[-1]], [[2**31]], [[1.0]], [b"raw"]):
                with self.assertRaises(ValueError):
                    pool.generate_batch(inputs)
            for kwargs in (dict(max_tokens=0), dict(max_tokens=1025), dict(goal="anything")):
                with self.assertRaises(ValueError):
                    pool.generate_batch(["valid"], **kwargs)
            self.assertEqual(self.fast.calls, [("public", 8)] * 2)
            self.assertEqual(self.other.calls, self.fast.calls)


if __name__ == "__main__":
    unittest.main()
