"""Offline checks for the native streaming profiler."""

from contextlib import redirect_stderr
import io
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import profile_streaming as profile


class Cached:
    def __init__(self):
        self.advice = Mock()
        self.spans = [(b"a" * 256, 1, 16)]
        self.native = Mock()
        self.packed_span = None
        self.size = 16
        self.loads = 0

    def _read(self, fresh):
        self.advice.submit(self.spans, fresh)
        self.native.read(fresh)

    def __call__(self, value, indices):
        if indices:
            self._read(indices)
            self.loads += len(indices)
        return value


class Direct:
    def __call__(self, value, indices):
        return value


class Model:
    def __init__(self):
        self.bank = Cached()

    def expert_cache_stats(self):
        return dict(misses=self.bank.loads, bypassed=0)

    def tokens(self, prompt, limit):
        for i, ids in enumerate(({0: 1, 1: 2}, {2: 3}, {})):
            self.bank(1, ids)
            for _ in range(47):
                Direct()(1, {})
            yield i


def sample(ms):
    return dict(monotonic_ns=ms*1_000_000, thread_ns=ms*250_000, cpu_ns=ms*500_000,
                pressure_level=1, disk_read_bytes=ms*100, pageins=ms//10, footprint_bytes=1024)


class StreamProfileTests(unittest.TestCase):
    def test_strided_reads_cover_unaligned_end_pages_and_selected_ids_only(self):
        pages = set()

        class Mapping:
            def __getitem__(self, item):
                offsets = range(item.start, item.stop, item.step) if isinstance(item, slice) else [item]
                pages.update(i // 8 for i in offsets)
        profile.touch([(Mapping(), 3, 16)], {0: 1, 3: 2}, page=8)
        self.assertEqual(pages, {0, 1, 2, 6, 7, 8})

    def test_reader_and_barriers_follow_token_intervals(self):
        saved = Cached._read, Cached.__call__, Direct.__call__
        for probe in (False, True):
            with self.subTest(probe=probe):
                trace = profile.Trace(probe)
                mx, model = Mock(), Model()
                times = [sample(ms) for ms in (0, 300, 330, 355, 360)]
                with (trace.install(Cached, Direct, mx), patch.object(profile, "sample", side_effect=times),
                      patch.object(profile, "touch", wraps=profile.touch) as touch):
                    rows = profile.measure(model, [], 3, trace, profile.digest([0, 1, 2]))
                self.assertEqual(saved, (Cached._read, Cached.__call__, Direct.__call__))
                self.assertEqual([r["wall_ns"] for r in rows], [300_000_000, 30_000_000, 25_000_000])
                self.assertEqual([r["phase"] for r in rows], ["ttft", "decode", "decode"])
                self.assertEqual([r["copied_bytes"] for r in rows], [32, 16, 0])
                self.assertEqual(model.bank.advice.submit.call_count, 2)
                self.assertEqual(model.bank.native.read.call_count, 2)
                self.assertEqual(touch.call_count, 2 if probe else 0)
                self.assertEqual(mx.eval.call_count, 288 if probe else 0)
                self.assertEqual(rows[1]["disk_read_bytes"], 3000)
                if probe:
                    self.assertTrue(all(r["layers"] == 48 for r in rows))
                    self.assertTrue(all(r["reader_ns"] >= r["copy_ns"] + r["touch_ns"] for r in rows))
                    self.assertEqual(rows[-1]["copy_ns"], 0)
                else:
                    self.assertTrue(set(rows[0]).isdisjoint(profile.PROBE))

    def test_fail_closed_and_restore(self):
        original = Cached._read
        for limit, digest in ((3, "bad"), (4, profile.digest([0, 1, 2]))):
            trace = profile.Trace(False)
            with (self.assertRaisesRegex(RuntimeError, "token IDs"), trace.install(Cached, Direct, Mock()),
                  patch.object(profile, "sample", return_value=sample(1))):
                profile.measure(Model(), [], limit, trace, digest)
        with self.assertRaises(RuntimeError), profile.Trace(True).install(Cached, Direct, Mock()):
            bank = Cached()
            bank.native = None
            bank._read({1: 2})
        self.assertIs(Cached._read, original)
        with (self.assertRaisesRegex(RuntimeError, "accounting"),
              patch.object(profile, "sample", return_value=sample(1))):
            profile.measure(Model(), [], 3, profile.Trace(False), profile.digest([0, 1, 2]))

    def test_permissions_schedules_and_reference(self):
        required = ["--model", "unused", "--mode", "native", "--cpu", "--gpu"]
        args = profile.parse(required)
        self.assertEqual((args.expert_cache_mib, args.mapped_layers, args.tokens), (6000, 3, 32))
        for held, length in ((False, 32), (True, 32), (False, 128)):
            refs = profile.reference(held, length)
            self.assertEqual(len(refs), 12)
            self.assertTrue(all(len(x) == 64 for x in refs))
        for argv in (required[:-1], required[:-2] + ["--gpu"], required + ["--tokens", "128", "--held-out"],
                     required + ["--expert-cache-mib", "1003"], required + ["--prompts", "0", "0"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                profile.parse(argv)

    def test_gpu_span_deduplication_and_overlap(self):
        rows = [("route", (40, 60)), ("output", (65, 80)), ("route", (40, 60)),
                ("output", (58, 68)), ("route", (0, 0)), ("output", (80, 78))]
        self.assertEqual(profile.gpu_stats(rows), {
            "gpu_route_ns": 20, "gpu_output_ns": 25, "gpu_covered_ns": 40,
            "gpu_route_buffers": 1, "gpu_output_buffers": 2,
            "gpu_missing": 2, "gpu_duplicates": 1,
        })

    def test_metal_uses_native_reader_and_resets_sample_ownership(self):
        clock = iter((i, i + 1) for i in range(1, 289))
        trace = profile.Trace(False, lambda _: next(clock))
        mx, model = Mock(), Model()
        times = [sample(ms) for ms in (0, 300, 330, 355, 360)]
        with (trace.install(Cached, Direct, mx), patch.object(profile, "sample", side_effect=times),
              patch.object(profile, "touch") as touch):
            rows = profile.measure(model, [], 3, trace, profile.digest([0, 1, 2]))
        self.assertEqual([r["gpu_covered_ns"] for r in rows], [96, 96, 96])
        self.assertEqual([r["gpu_route_buffers"] for r in rows], [48, 48, 48])
        self.assertEqual([r["gpu_output_buffers"] for r in rows], [48, 48, 48])
        self.assertEqual(model.bank.native.read.call_count, 2)
        mx.eval.assert_not_called()
        touch.assert_not_called()
        self.assertFalse(trace.spans)
        with self.assertRaisesRegex(RuntimeError, "No valid GPU"):
            trace.finish()

    def test_metal_explicit_build_and_sample_bound(self):
        args = ["--model", "unused", "--cpu", "--gpu", "--mode"]
        for extra in (["metal"], ["native", "--metal-module", "unused"],
                      ["metal", "--metal-module", "wrong.so"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                profile.parse(args + extra)
        trace = profile.Trace(False, lambda _: (5, 6))
        with trace.install(Cached, Direct, Mock()):
            for _ in range(96):
                Direct()(1, {})
            with self.assertRaisesRegex(RuntimeError, "number of Metal samples"):
                Direct()(1, {})
