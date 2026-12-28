"""Local expert slots and worker protocol, using only fake records and in-memory pipes."""

import io
import json
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import MIB, Lease, LocalModel, ProtocolError, RamoError, Terms, Unavailable
from ramo._resident import GlobalExpertCache, read_plan


class GlobalCacheTests(unittest.TestCase):
    def cache(self, capacity=35, size=8, count=64, asynchronous=False):
        cache = GlobalExpertCache(capacity, size, count, asynchronous=asynchronous)
        self.addCleanup(cache.close)
        return cache

    def test_read_plans_bind_only_one_parallel_dimension(self):
        for readers in (2, 4):
            for count in range(1, 129):
                self.assertEqual(read_plan(readers, "rows", count), (readers, False))
                self.assertEqual(read_plan(readers, "projections", count), (readers, count == 1))
                cap = 1 if count <= 2 else 2 if count <= 4 else 4
                self.assertEqual(read_plan(readers, "adaptive", count), (min(cap, readers), False))
        cache = self.cache(asynchronous=True)
        for policy in ("auto", None, True, [], 1):
            with self.assertRaises(ValueError):
                cache.configure_streaming(1, readers=4, read_policy=policy)
        with self.assertRaises(ValueError):
            cache.configure_streaming(1, readers=1, read_policy="adaptive")
        with self.assertRaises(ValueError):
            self.cache().configure_streaming(1, readers=4, read_policy="projections")

    def test_global_capacity_and_layer_identity(self):
        cache = self.cache()
        self.assertEqual(cache.slots, 4)
        self.assertEqual(self.cache(capacity=1000, count=3).slots, 3)
        first = cache.resolve(0, [2, 5], lambda slots: None)
        other = cache.resolve(1, [2, 5], lambda slots: None)
        self.assertEqual(set(first.values()) | set(other.values()), set(range(4)))
        self.assertEqual(cache.resolve(0, [5, 2], self.fail), first)
        # A miss in any layer draws on the same budget. Cold records go first.
        replacement = cache.resolve(2, [6, 7], lambda slots: None)
        self.assertEqual(set(replacement.values()), set(other.values()))
        self.assertEqual(cache.resolve(0, [2, 5], self.fail), first)
        self.assertEqual(cache.stats(), dict(capacity_bytes=35, resident_bytes=32, peak_bytes=32,
                                             hits=4, misses=6, evictions=2, bypassed=0, overlap_batches=0))

    def test_large_topic_window_delays_protection_but_never_forces_a_reload(self):
        cache = GlobalExpertCache(20, 1, 128, round_size=4, adaptive=True)
        self.addCleanup(cache.close)
        self.assertEqual(cache._protected, 17)
        cache.begin_topic()
        self.assertEqual(cache._protected, 15)
        slots = cache.resolve(0, [0], lambda _: None)
        self.assertEqual(cache.resolve(0, [0], self.fail), slots)
        self.assertIn((0, 0), cache._cold)
        cache.resolve(1, list(range(5)), lambda _: None)
        self.assertEqual(cache.resolve(0, [0], self.fail), slots)
        self.assertIn((0, 0), cache._hot)
        cache.end_topic()
        self.assertEqual(cache._protected, 17)

    def test_topic_keeps_older_hot_rows_without_changing_slots_or_lookup(self):
        cache = self.cache()
        cache.enable_lookup(2, 8)
        cache.begin_topic()
        original = cache.resolve(0, [0, 1], lambda fresh: None)
        cache.resolve(0, [0, 1], self.fail)
        cache.resolve(0, [2, 3], lambda fresh: None)
        recent = cache.resolve(1, [0, 1], lambda fresh: None)
        cache.resolve(1, [0], self.fail)
        cache.end_topic()
        before = cache.stats()
        lookup = [row[:] for row in cache.slot_map]
        cache.begin_topic()
        self.assertEqual(cache.stats(), before)
        self.assertEqual(cache.slot_map, lookup)
        self.assertEqual(cache.topic_stats(), dict(topic_requests=2, topic_demotions=1, topic_promotions=0))
        # A cold row goes first, then the recently loaded protected row.
        self.assertEqual(cache.resolve(1, [4], lambda fresh: None)[4], recent[1])
        self.assertEqual(cache.resolve(1, [5], lambda fresh: None)[5], recent[0])
        self.assertTrue(cache.confirm_hits(0, [0, 1]))
        self.assertFalse(cache.confirm_hits(1, [0]))
        self.assertEqual(cache.resolve(0, [0, 1], self.fail), original)

    def test_topic_gives_older_cold_row_a_second_chance_without_pinning_it(self):
        cache = self.cache()
        cache.begin_topic()
        old = cache.resolve(0, [0, 1], lambda fresh: None)
        cache.resolve(0, [0, 1], self.fail)
        cache.resolve(0, [2, 3], lambda fresh: None)
        cache.resolve(1, [0, 1], lambda fresh: None)
        cache.resolve(1, [0, 1], self.fail)
        self.assertIn((0, 0), cache._cold)
        cache.end_topic()
        cache.begin_topic()
        self.assertIn((0, 0), cache._hot)
        cache.resolve(1, [2, 3], lambda fresh: None)
        self.assertEqual(cache.resolve(0, [0, 1], self.fail), old)
        replacement = cache.resolve(2, [0, 1, 2, 3], lambda fresh: None)
        self.assertEqual(set(replacement.values()), set(range(4)))
        self.assertFalse(cache._hot)

    def test_topic_promotes_reloaded_prefill_row_only_once_after_a_scan(self):
        baseline, topic = self.cache(), self.cache()
        topic.begin_topic()
        for cache in (baseline, topic):
            memory = {}
            for layer, ids in ((0, [0, 1]), (1, [0, 1, 2, 3]), (0, [0]),
                               (1, [4, 5, 6]), (1, [7]), (0, [0])):
                def read(fresh):
                    for i, slot in fresh.items():
                        memory[slot] = (layer, i)

                slots = cache.resolve(layer, ids, read)
                self.assertEqual([memory[slots[i]] for i in ids], [(layer, i) for i in ids])
                self.assertLessEqual(cache.stats()["peak_bytes"], 32)
        # The first reactivation was a real miss. Only the next one is saved.
        self.assertEqual(baseline.stats()["misses"], 12)
        self.assertEqual(topic.stats()["misses"], 11)
        self.assertEqual(topic.stats()["hits"], 1)
        self.assertEqual(baseline.topic_stats(), dict(topic_requests=0, topic_demotions=0, topic_promotions=0))
        self.assertEqual(topic.topic_stats()["topic_promotions"], 1)
        topic.resolve(2, [0, 1, 2, 3], lambda fresh: None)
        topic.resolve(0, [0], lambda fresh: None)
        self.assertEqual(topic.topic_stats()["topic_promotions"], 1)
        self.assertIn((0, 0), topic._cold)

    def test_topic_ignores_rejected_routes_and_failed_reads(self):
        cache = self.cache(asynchronous=True)
        cache.enable_lookup(2, 8)
        warm = cache.resolve(0, [0], lambda fresh: None)
        cache.begin_topic()
        self.assertFalse(cache.confirm_hits(0, [0, 1]))
        self.assertIsNone(cache.resolve(0, [0, 1, 2, 3, 4], self.fail))

        def partial(fresh):
            self.assertNotIn(warm[0], fresh.values())
            raise OSError("read failed")

        with self.assertRaisesRegex(OSError, "read failed"):
            cache.resolve(0, [0, 1], partial, lambda hits: self.assertEqual(hits, warm))
        self.assertFalse(cache.confirm_hits(0, [1]))
        cache.resolve(0, [1], lambda fresh: None)
        self.assertEqual(cache.topic_stats()["topic_promotions"], 0)
        self.assertTrue(cache.confirm_hits(0, [0, 1]))
        cache.resolve(1, [0, 1, 2, 3], lambda fresh: None)
        cache.resolve(0, [1], lambda fresh: None)
        self.assertEqual(cache.topic_stats()["topic_promotions"], 1)

    def test_topic_does_not_inherit_previous_short_pool_selection(self):
        cache = GlobalExpertCache(2, 1, 12, round_size=4)
        self.addCleanup(cache.close)
        cache.resolve(0, [0], lambda fresh: None)
        cache.resolve(1, [1, 2], lambda fresh: None)
        cache.begin_topic()
        cache.resolve(0, [0], lambda fresh: None)
        self.assertIn((0, 0), cache._cold)
        self.assertEqual(cache._previous[0], {0})
        cache.end_topic()
        self.assertFalse(cache._previous)
        self.assertIsNone(cache._topic)

    def test_topic_lifetime_and_counter_inheritance(self):
        cache = self.cache(count=5)
        cache.begin_topic()
        with self.assertRaises(RuntimeError):
            cache.begin_topic()
        for layer in range(12):
            cache.resolve(layer, [0, 1], lambda fresh: None)
        self.assertLessEqual(sum(map(len, cache._topic.values())), 5)
        cache.end_topic()
        self.assertIsNone(cache._topic)
        cache.begin_topic()
        cache.resolve(0, [0, 1], lambda fresh: None)
        self.assertEqual(cache.topic_stats()["topic_promotions"], 0)
        self.assertEqual(cache.topic_stats()["topic_requests"], 2)
        replacement = self.cache()
        replacement.inherit_counters(cache.stats() | cache.topic_stats())
        self.assertEqual(replacement.topic_stats(), cache.topic_stats())
        self.assertIsNone(replacement._topic)
        self.assertEqual(replacement.stats()["resident_bytes"], 0)
        cache.close()
        self.assertIsNone(cache._topic)
        self.assertIsNone(cache._loaded_at)
        with self.assertRaises(RuntimeError):
            cache.begin_topic()

    def test_short_pool_remembers_reuse_after_eviction_without_claiming_false_hits(self):
        cache = GlobalExpertCache(32, 8, 24, round_size=6)
        self.addCleanup(cache.close)
        memory = {}
        for step in range(4):
            for layer in range(3):
                def read(fresh):
                    for i, slot in fresh.items():
                        memory[slot] = (layer, i)

                slots = cache.resolve(layer, [0, step + 1], read)
                self.assertEqual([memory[slots[i]] for i in [0, step + 1]], [(layer, 0), (layer, step + 1)])
            if step == 0:
                self.assertEqual(cache.stats()["hits"], 0)
        stats = cache.stats()
        self.assertGreater(stats["hits"], 0)
        self.assertEqual(stats["hits"] + stats["misses"], 24)
        self.assertEqual(stats["peak_bytes"], 32)

    def test_protect_hits_and_recycle_cold_then_least_recent_hot(self):
        cache = self.cache()
        records = cache.resolve(0, [0, 1, 2, 3], lambda slots: None)
        cache.resolve(0, [0, 1, 2], self.fail)
        # Slot 3 is cold, slot 1 is the oldest hot record after touching 0.
        fresh = {}
        mixed = cache.resolve(0, [0, 4, 5], fresh.update, self.fail)
        self.assertEqual(set(fresh), {4, 5})
        self.assertEqual(set(fresh.values()), {records[3], records[1]})
        self.assertEqual(mixed[0], records[0])
        self.assertEqual(cache.resolve(0, [2], self.fail), {2: records[2]})
        self.assertEqual(cache.stats()["evictions"], 2)
        self.assertEqual(cache.stats()["overlap_batches"], 0)

    def test_oversized_batch_bypasses_without_polluting_warm_slots(self):
        cache = self.cache(capacity=17, asynchronous=True)
        warm = cache.resolve(0, [0, 1], lambda slots: None)
        self.assertIsNone(cache.resolve(0, [0, 1, 2], self.fail, self.fail))
        self.assertEqual(cache.resolve(0, [1, 0], self.fail, self.fail), warm)
        self.assertEqual(cache.stats(), dict(capacity_bytes=17, resident_bytes=16, peak_bytes=16,
                                             hits=2, misses=2, evictions=0, bypassed=3, overlap_batches=0))
        empty = self.cache(capacity=7)
        self.assertIsNone(empty.resolve(0, [0], self.fail))
        self.assertEqual(empty.stats()["peak_bytes"], 0)
        cache.close()
        self.assertEqual(cache.stats()["resident_bytes"], 0)
        with self.assertRaises(RuntimeError):
            cache.resolve(0, [0], self.fail)

    def test_mixed_batch_overlaps_reader_with_owner_hits(self):
        cache = self.cache(asynchronous=True)
        owner = threading.get_ident()
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()
        warm = cache.resolve(2, [5, 1], lambda slots: None, self.fail)
        fresh = {}

        def read(slots):
            self.assertNotEqual(threading.get_ident(), owner)
            fresh.update(slots)
            entered.set()
            self.assertTrue(release.wait(5), "Hit computation never released the reader")
            finished.set()

        def on_hits(slots):
            try:
                self.assertEqual(threading.get_ident(), owner)
                self.assertTrue(entered.wait(5), "Reader did not start while processing hits")
                self.assertFalse(finished.is_set())
                self.assertEqual(slots, warm)
                self.assertEqual(set(fresh), {7, 9})
                self.assertTrue(set(fresh.values()).isdisjoint(slots.values()))
                self.assertEqual(cache.stats()["resident_bytes"], 16)
            finally:
                release.set()

        result = cache.resolve(2, [1, 7, 5, 9], read, on_hits)
        self.assertTrue(finished.is_set())
        self.assertEqual(result, warm | fresh)
        self.assertEqual(cache.resolve(2, [9, 5, 7, 1], self.fail, self.fail), result)
        self.assertEqual(cache.stats()["overlap_batches"], 1)

    def test_failed_hit_drains_reader_and_discards_fresh_slots(self):
        cache = self.cache(asynchronous=True)
        warm = cache.resolve(1, [2], lambda slots: None)
        started, failing, finished = threading.Event(), threading.Event(), threading.Event()

        def read(slots):
            started.set()
            self.assertTrue(failing.wait(5), "Expected concurrent hit error")
            finished.set()

        def reject(slots):
            self.assertTrue(started.wait(5))
            failing.set()
            raise RuntimeError("hit failed")

        with self.assertRaisesRegex(RuntimeError, "hit failed"):
            cache.resolve(1, [2, 3, 4, 5], read, reject)
        self.assertTrue(finished.is_set(), "The reader must finish before slots can be reused")
        self.assertEqual(cache.stats()["resident_bytes"], 8)
        self.assertEqual(cache.resolve(1, [2], self.fail), warm)
        retry = {}
        all_slots = cache.resolve(1, [2, 3, 4, 5], retry.update)
        self.assertEqual(set(retry), {3, 4, 5})
        self.assertEqual(set(all_slots.values()), set(range(4)))

    def test_partial_read_failure_admits_nothing_and_never_resurrects_evictions(self):
        for asynchronous in (False, True):
            with self.subTest(asynchronous=asynchronous):
                cache = self.cache(asynchronous=asynchronous)
                original = cache.resolve(0, [1, 2, 3, 4], lambda slots: None)
                written = {}

                def partial(slots):
                    written[slots[5]] = "partial"
                    raise OSError("read failed")

                with self.assertRaisesRegex(OSError, "read failed"):
                    cache.resolve(0, [1, 5, 6, 7], partial, lambda hits: None)
                self.assertEqual(cache.stats()["resident_bytes"], 8)
                self.assertEqual(cache.stats()["evictions"], 3)
                self.assertNotIn(original[1], written)
                retry = {}
                slots = cache.resolve(0, [1, 5, 6, 7], retry.update)
                self.assertEqual(set(retry), {5, 6, 7})
                self.assertEqual(slots[1], original[1])
                self.assertEqual(set(slots.values()), set(range(4)))
                self.assertEqual(cache.stats()["peak_bytes"], 32)


def frame(**fields):
    return json.dumps(fields).encode() + b"\n"


def counters(**changes):
    values = dict(capacity_bytes=32 * MIB, resident_bytes=8 * MIB, peak_bytes=16 * MIB,
                  hits=2, misses=3, evictions=1, bypassed=0, overlap_batches=0)
    return values | changes


class LocalCacheProtocolTests(unittest.TestCase):
    def setUp(self):
        process = patch("ramo.model.subprocess.Popen")
        self.launch = process.start()
        self.addCleanup(process.stop)

    def script(self, *replies):
        child = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(frame(done=True) + b"".join(replies)))
        self.launch.return_value = child
        return child

    def mlx(self, **options):
        settings = dict(cpu=True, gpu=True, stream=True, expert_cache_mib=32)
        return LocalModel("mlx", Path(__file__).parent, **(settings | options))

    def test_requires_explicit_streamed_mlx_and_valid_budget(self):
        for invalid in (dict(cpu=False), dict(gpu=False), dict(stream=False), dict(stream=1),
                        dict(resident_layers=1), dict(async_experts=True, expert_cache_mib=0),
                        dict(async_experts=1), dict(async_experts=None)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.mlx(**invalid)
        for size in (-1, 1, 31, 65537, 32.0, False, True, None, "32"):
            with self.subTest(size=size), self.assertRaises(ValueError):
                self.mlx(expert_cache_mib=size)
        with self.assertRaises(ValueError):
            LocalModel("llama", __file__, cpu=True, expert_cache_mib=32)
        self.launch.assert_not_called()

    def test_disabled_cache_does_not_change_the_protocol(self):
        child = self.script()
        with self.mlx(expert_cache_mib=0) as model:
            self.assertEqual(model.expert_cache_stats(), {})
            load = json.loads(child.stdin.getvalue())
            self.assertNotIn("expert_cache_mib", load)
            self.assertNotIn("async_experts", load)
            self.assertNotIn("experimental_metal", load)
            self.assertNotIn("adaptive_metal", load)
            for key in ("mapped_layers", "native_metal", "mixed_experts", "reserve_round",
                        "prefill_guard", "packed_experts"):
                self.assertNotIn(key, load)
        with self.assertRaises(Unavailable):
            model.expert_cache_stats()

    def test_acceleration_requires_local_cached_mlx_and_valid_budget(self):
        for mode in (dict(native_metal=True), dict(mapped_layers=1), dict(mixed_experts=__file__),
                     dict(reserve_round=True), dict(prefill_guard=True), dict(packed_experts=__file__)):
            for invalid in (dict(cpu=False), dict(gpu=False), dict(stream=False), dict(resident_layers=1),
                            dict(expert_cache_mib=0), dict(experimental_metal=True), dict(adaptive_metal=True)):
                with self.subTest(mode=mode, invalid=invalid), self.assertRaises(ValueError):
                    self.mlx(**(dict(expert_cache_mib=1024) | mode | invalid))
        for invalid in (dict(mapped_layers=-1), dict(mapped_layers=True), dict(mapped_layers=48),
                        dict(mapped_layers=1.0), dict(mapped_layers="1"), dict(native_metal=1),
                        dict(mapped_layers=1, expert_cache_mib=355), dict(mapped_layers=2, expert_cache_mib=679),
                        dict(mixed_experts=__file__, expert_cache_mib=323), dict(mixed_experts=False),
                        dict(mixed_experts=Path(__file__).parent), dict(mixed_experts=""),
                        dict(mixed_experts=__file__, mapped_layers=1), dict(mixed_experts=__file__, native_metal=True),
                        dict(mixed_experts=__file__, reserve_round=True), dict(mixed_experts=__file__, prefill_guard=True),
                        dict(mixed_experts=__file__, packed_experts=__file__),
                        dict(reserve_round=1), dict(prefill_guard=0), dict(reserve_round="true"), dict(prefill_guard=None),
                        dict(packed_experts=False), dict(packed_experts=""), dict(packed_experts=Path(__file__).parent),
                        dict(packed_experts=Path(__file__) / "missing.ramopack")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.mlx(**(dict(expert_cache_mib=1024) | invalid))
        self.launch.assert_not_called()

    def test_local_acceleration_wire_omits_defaults_and_rejects_peer_attachment(self):
        path = Path(__file__).resolve()
        for options in (dict(mapped_layers=1), dict(native_metal=True),
                        dict(mapped_layers=1, native_metal=True), dict(mixed_experts=path),
                        dict(prefill_guard=True), dict(reserve_round=True), dict(packed_experts=path),
                        dict(mapped_layers=1, native_metal=True, reserve_round=True, prefill_guard=True,
                             packed_experts=path)):
            child = self.script()
            with self.mlx(expert_cache_mib=356, **options) as model:
                frame = json.loads(child.stdin.getvalue())
                keys = ("mapped_layers", "native_metal", "mixed_experts", "reserve_round",
                        "prefill_guard", "packed_experts")
                self.assertEqual({k: frame[k] for k in keys if k in frame},
                                 {k: str(v) if isinstance(v, Path) else v for k, v in options.items()})
                args = self.launch.call_args.args[0]
                self.assertNotIn(str(path), args)
                with self.assertRaisesRegex(RamoError, "local expert caching"), model.remote_experts(
                        Mock(), layer=0, share_weights=True, share_activations=True):
                    self.fail("A local session accepted a peer attachment.")

    def test_metal_modes_require_cached_local_mlx_and_explicit_consent(self):
        for flag in ("experimental_metal", "adaptive_metal"):
            for invalid in (dict(cpu=False), dict(gpu=False), dict(stream=False), dict(resident_layers=1),
                            dict(expert_cache_mib=0), {flag: 1}, {flag: "true"}, {flag: None},
                            dict(experimental_metal=True, adaptive_metal=True)):
                with self.subTest(flag=flag, invalid=invalid), self.assertRaises(ValueError):
                    self.mlx(**({flag: True} | invalid))
            with self.assertRaises(ValueError):
                LocalModel("llama", __file__, cpu=True, gpu=True, gpu_layers=-1, **{flag: True})
        self.launch.assert_not_called()
        for flag in ("experimental_metal", "adaptive_metal"):
            child = self.script(frame(done=counters()))
            with self.mlx(**{flag: True}) as model:
                self.assertEqual(model.expert_cache_stats(), counters())
                load, stats = map(json.loads, child.stdin.getvalue().splitlines())
                self.assertEqual({k: v for k, v in load.items() if k.endswith("_metal")}, {flag: True})
                self.assertIs(load[flag], True)
                self.assertEqual(stats, dict(op="expert_cache_stats"))
                with self.assertRaisesRegex(RamoError, "local expert caching"), model.remote_experts(
                        Mock(), layer=0, share_weights=True, share_activations=True):
                    self.fail("Local Metal decoding cannot delegate experts.")

    def test_cache_configuration_and_reports_remain_on_the_owner_thread(self):
        for size, asynchronous in ((32, False), (65536, True)):
            with self.subTest(size=size):
                stats = counters(capacity_bytes=size * MIB, overlap_batches=int(asynchronous))
                child = self.script(frame(done=stats))
                with self.mlx(expert_cache_mib=size, async_experts=asynchronous) as model:
                    with ThreadPoolExecutor(1) as pool, self.assertRaises(Unavailable):
                        pool.submit(model.expert_cache_stats).result(timeout=5)
                    self.assertEqual(model.expert_cache_stats(), stats)
                    load, report = map(json.loads, child.stdin.getvalue().splitlines())
                    self.assertEqual(load["op"], "load")
                    self.assertTrue(load["stream"])
                    self.assertEqual(load["expert_cache_mib"], size)
                    self.assertIs(load["async_experts"], asynchronous)
                    self.assertEqual(report, dict(op="expert_cache_stats"))

    def test_adaptive_ceiling_and_live_capacity_are_both_validated(self):
        stats = counters(capacity_bytes=128 * MIB, active_bytes=64 * MIB, resizes=3)
        child = self.script(frame(done=stats))
        with self.mlx(expert_cache_mib=128, adaptive_cache=True) as model:
            self.assertEqual(model.expert_cache_stats(), stats)
            self.assertIs(json.loads(child.stdin.getvalue().splitlines()[0])["adaptive_cache"], True)
        for value in (0, 31 * MIB, 129 * MIB, 64 * MIB + 1, True):
            self.script(frame(done=dict(stats, active_bytes=value)))
            with self.mlx(expert_cache_mib=128, adaptive_cache=True) as model:
                with self.assertRaises(ProtocolError):
                    model.expert_cache_stats()

    def test_unsplit_worker_cannot_claim_asynchronous_batches(self):
        self.script(frame(done=counters(overlap_batches=1)))
        with self.mlx(async_experts=True, native_metal=True, split_min=8) as model:
            with self.assertRaises(ProtocolError):
                model.expert_cache_stats()

    def test_invalid_worker_counters_close_the_worker(self):
        missing = counters()
        del missing["evictions"]
        for malformed in (None, [], True, missing, counters(extra=0), counters(hits=True), counters(misses=-1),
                          counters(bypassed=0.0), counters(capacity_bytes=31 * MIB), counters(peak_bytes=33 * MIB),
                          counters(resident_bytes=17 * MIB), counters(overlap_batches=1)):
            with self.subTest(reply=malformed):
                child = self.script(frame(done=malformed))
                with self.mlx() as model:
                    with self.assertRaises(ProtocolError):
                        model.expert_cache_stats()
                    with self.assertRaises(Unavailable):
                        model.expert_cache_stats()
                child.kill.assert_called_once()
                child.wait.assert_called_once_with()
                self.assertTrue(child.stdout.closed and child.stdin.closed)

    def test_local_cache_blocks_all_peer_attachments_even_with_consent(self):
        child = self.script()
        consent = dict(model=True, cpu=True, gpu=True)
        storage = Mock(spec=Lease, terms=Terms(384))
        compute = Mock(spec=Lease, terms=Terms(384, 600, "qwen", **consent))
        stage = Mock(spec=Lease, terms=Terms(448, 600, "stage", **consent))
        with self.mlx() as model:
            before = child.stdin.getvalue()
            for operation in (model.experts(storage, layer=0, share_weights=True),
                              model.remote_experts(compute, layer=0, share_weights=True, share_activations=True),
                              model.remote_stage(stage, layer=0, layers=1, share_weights=True, share_activations=True)):
                with self.assertRaisesRegex(RamoError, "local expert caching"), operation:
                    self.fail("A cached local model accepted a peer attachment")
            self.assertEqual(child.stdin.getvalue(), before)
            for lease in (storage, compute, stage):
                self.assertEqual(lease.mock_calls, [])


if __name__ == "__main__":
    unittest.main()
