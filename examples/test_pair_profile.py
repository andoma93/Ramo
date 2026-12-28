"""Offline route and storage accounting for the paired benchmark."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pair_profile as pair
from _resident import GlobalExpertCache


def attention(positions):
    # Two four-head, 128-wide, BF16 buffers with 256 reserved positions.
    tensor = SimpleNamespace(shape=(1, 4, 256, 128), nbytes=262144)
    return [SimpleNamespace(keys=tensor, values=tensor, offset=positions) for _ in range(3)]


class PairTests(unittest.TestCase):
    def setUp(self):
        def sample(n):
            return dict(minor_faults=n, major_faults=n * 2, pageins=n * 3, disk_read_bytes=n * 4, cpu_ns=n * 5)

        snapshots = patch.object(pair, "snapshot", side_effect=[sample(10), sample(13)] * 8)
        snapshots.start()
        self.addCleanup(snapshots.stop)

    def model(self):
        cache = GlobalExpertCache(16 * 20, 20, 256)
        self.addCleanup(cache.close)
        layout = SimpleNamespace(layers=range(3), mapped=1, mixed=None, direct_groups=0)
        return SimpleNamespace(_layout=layout, _pool=SimpleNamespace(cache=cache))

    def test_same_shared_experts_with_serial_interleaved_and_grouped_calls(self):
        for mode in ("serial", "interleaved", "grouped"):
            model = self.model()
            cache = model._pool.cache

            def load(layer, ids, single=False):
                cache.resolve(layer, ids, lambda rows: None, (lambda hits: None) if single else None)

            def prefill(lane):
                stats.prefill()
                for layer in (1, 2):
                    load(layer, [99 + lane])

            def step(lane, index):
                stats.step(lane, index)
                for layer in (1, 2):
                    shift = 2 if layer == 1 else 8
                    routes = [range(8), range(shift, 8 + shift)]
                    load(layer, list(dict.fromkeys([*routes[0], *routes[1]])) if lane is None else routes[lane],
                         lane is not None)

            load(1, [98])  # A previous pair's entries are outside this interval.
            with pair.observe(model) as stats:
                with self.assertRaises(ValueError):
                    stats.report()
                if mode == "serial":
                    for lane in (0, 1):
                        prefill(lane)
                        for i in range(32):
                            step(lane, i)
                        stats.kv(attention(40 + lane))
                else:
                    prefill(0)
                    prefill(1)
                    for i in range(32):
                        if mode == "interleaved":
                            step(0, i)
                            step(1, i)
                        else:
                            step(None, i)
                    stats.kv(attention(40), attention(41))
            self.assertIsNone(cache.observer)
            self.assertNotIn("observer", vars(cache))
            row = json.loads(json.dumps(stats.report(), allow_nan=False))
            self.assertEqual(row["shared_by_layer"], [32 * 6, 0])
            self.assertEqual(row["shared_ids"], 32 * 6)
            self.assertEqual(row["decode_routes"], 32 * 2 * 2 * 8)
            self.assertEqual(row["kv_caches"], 1 if mode == "serial" else 2)
            self.assertEqual(row["kv_bytes"], row["kv_caches"] * 3 * 2 * 262144)
            self.assertEqual(row["kv_used_bytes"], (41 if mode == "serial" else 81) * 3 * 2 * 1024)
            self.assertEqual(row["prefill_loads"], 4)
            self.assertEqual(row["copied_bytes"], row["misses"] * 20)
            self.assertEqual(row["decode_copy_bytes"], row["copied_bytes"] - 80)
            self.assertGreater(row["evictions"], 0)
            self.assertEqual([row[k] for k in ("minor_faults", "major_faults", "pageins", "disk_read_bytes", "cpu_ns")],
                             [3, 6, 9, 12, 15])

    def test_incomplete_or_duplicate_routes_and_resize_restore_observer(self):
        model = self.model()
        cache = model._pool.cache
        for fail in ("partial", "duplicate", "resize"):
            with self.subTest(fail=fail), self.assertRaises(ValueError), pair.observe(model) as stats:
                stats.kv(attention(40))
                stats.step(0, 0)
                cache.resolve(1, list(range(8)), lambda rows: None)
                if fail == "duplicate":
                    cache.resolve(1, list(range(8)), lambda rows: None)
                elif fail == "resize":
                    model._pool = self.model()._pool
            self.assertIsNone(cache.observer)
            with self.assertRaises(ValueError):
                stats.report()

    def test_reject_incomplete_kv_and_duplicate_buffers(self):
        model = self.model()
        cache = attention(4)
        for args in ((cache, cache), (cache[:1],), (attention(257),)):
            with self.assertRaisesRegex(ValueError, "cache"), pair.observe(model) as stats:
                stats.kv(*args)
        self.assertIsNone(model._pool.cache.observer)


if __name__ == "__main__":
    unittest.main()
