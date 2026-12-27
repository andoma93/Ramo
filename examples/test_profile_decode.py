"""Offline profiler checks. No MLX import, Metal device or checkpoint required."""

import contextlib
import csv
import io
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import profile_decode as profile
from _resident import GlobalExpertCache


class Mapped:
    def _select(self, active):
        return list(active)


class Cached(Mapped):
    def __init__(self, layer, cache):
        self.layer, self.cache, self.size = layer, cache, 16

    def _read(self, fresh):
        pass

    def _run(self, x, mapping):
        return x

    def __call__(self, x, indices):
        ids = indices.ids
        records = self.cache.resolve(self.layer, ids, self._read, lambda hits: self._run(x, hits))
        if records is None:
            self._select(ids)
            return x
        return self._run(x, records)


def sample(ms):
    return dict(monotonic_ns=ms*1_000_000, thread_ns=ms*250_000, cpu_ns=ms*500_000,
                pressure_level=1, disk_read_bytes=ms*100, pageins=ms//10, footprint_bytes=1024)


def indices(*ids, prefill=False):
    return SimpleNamespace(ids=ids, size=len(ids), shape=(len(ids)//2 if prefill else len(ids),))


class Model:
    def __init__(self, cache):
        self.bank = Cached(7, cache)

    def peak_bytes(self):
        return 65536

    def tokens(self, prompt, limit):
        self.bank(1, indices(1, 2, 3, 4, prefill=True))
        self.bank(2, indices(1, 3))
        yield 10
        self.bank(3, indices(2, 5))
        yield 11
        self.bank(4, indices(2, 5))
        yield 12


class ProfileTests(unittest.TestCase):
    def test_natural_and_interval_boundaries(self):
        model = Model(GlobalExpertCache(128, 16, 8))
        points = [sample(ms) for ms in (0, 100, 120, 150, 155)]
        with patch.object(profile, "sample", side_effect=points):
            digest, rows = profile.measure(model, [10, 20], 3)
        self.assertEqual(digest, profile.digest([10, 11, 12]))
        summary = {r["phase"]: r for r in rows if r["kind"] == "phase"}
        self.assertEqual(summary["ttft"]["wall_ns"], 100_000_000)
        self.assertEqual(summary["decode"]["thread_ns"], 12_500_000)
        self.assertEqual(summary["decode"]["process_ns"], 25_000_000)
        self.assertEqual(summary["decode"]["disk_read_bytes"], 5000)
        self.assertEqual(summary["tail"]["wall_ns"], 5_000_000)
        self.assertEqual(summary["total"]["mlx_peak_bytes"], 65536)
        self.assertEqual([r["wall_ns"] for r in rows if r["kind"] == "interval"],
                         [100_000_000, 20_000_000, 30_000_000])
        self.assertFalse(any("route_ns" in row for row in rows))

    def test_phase_and_reader_attribution(self):
        original = Cached.__call__
        for sync in (False, True):
            with self.subTest(sync=sync):
                cache = GlobalExpertCache(128, 16, 8, asynchronous=True)
                self.addCleanup(cache.close)
                runtime = Mock()
                trace = profile.Trace(runtime, sync)
                points = [sample(ms) for ms in (0, 100, 120, 150, 155)]
                with (trace.install(Cached, GlobalExpertCache, Mapped),
                      patch.object(profile, "sample", side_effect=points)):
                    _, rows = profile.measure(Model(cache), [10, 20], 3, trace)
                self.assertIs(Cached.__call__, original)
                self.assertEqual(runtime.eval.call_count, 8 if sync else 0)
                detail = {r["phase"]: r for r in rows if r["kind"] == "layer"}
                self.assertEqual(detail["prefill"]["layer"], 7)
                self.assertEqual(detail["prefill"]["logical_bytes"], 64)
                self.assertEqual(detail["first"]["gathers"], 0)
                self.assertEqual(detail["decode"]["calls"], 2)
                self.assertEqual(detail["decode"]["misses"], 1)
                self.assertEqual(detail["decode"]["submits"], 3)
                self.assertEqual(detail["decode"]["logical_bytes"], 16)
                self.assertEqual(sum(r["misses"] for r in detail.values()), cache.stats()["misses"])
                self.assertTrue(all(r["layer_ns"] >= r["route_ns"] for r in detail.values()))

    def test_bypass_and_restore_on_failure(self):
        cache = GlobalExpertCache(16, 16, 8)
        trace = profile.Trace(Mock(), False)
        original = GlobalExpertCache.resolve
        with self.assertRaises(RuntimeError), trace.install(Cached, GlobalExpertCache, Mapped):
            Cached(0, cache)(1, indices(2, 3))
            raise RuntimeError("interrupted")
        self.assertIs(GlobalExpertCache.resolve, original)
        counts = trace.aggregate()[1][0]
        self.assertEqual((counts["bypassed"], counts["logical_bytes"], counts["misses"]), (2, 32, 0))

    def test_digest_and_pressure_guards(self):
        with patch.object(profile, "snapshot", return_value={"pressure_level": 2}):
            with self.assertRaises(RuntimeError):
                profile.sample()
        with patch.object(profile, "sample", return_value=sample(0)):
            with self.assertRaises(RuntimeError):
                profile.measure(Model(GlobalExpertCache(128, 16, 8)), [], 4)
        rows = [dict(mode=mode, kind="interval", repetition="0", interval="1",
                     wall_ns=wall, token_sha256="hash")
                for mode, wall in (("natural", "10"), ("traced", "11"), ("sync", "16"))]
        profile.compare(rows)
        self.assertEqual(rows[1]["natural_wall_ns"], 10)
        self.assertEqual(rows[2]["delta_wall_ns"], 6)
        rows[-1]["token_sha256"] = "changed"
        with self.assertRaises(RuntimeError):
            profile.compare(rows)

    def test_capture_is_bounded_and_stopped(self):
        events = []
        runtime = SimpleNamespace(generation_stream=1,
                                  mx=SimpleNamespace(metal=SimpleNamespace(
                                      start_capture=lambda _: events.append("start"),
                                      stop_capture=lambda: events.append("stop")),
                                      synchronize=lambda _: events.append("sync")))
        output = Mock()
        output.exists.return_value = True
        model = Model(GlobalExpertCache(128, 16, 8))
        result = profile.capture_step(model, [11], 3, runtime, output)
        self.assertEqual(result, profile.digest([10, 11, 12]))
        self.assertEqual(events, ["sync", "start", "sync", "stop"])
        with self.assertRaises(StopIteration):
            profile.capture_step(SimpleNamespace(tokens=lambda *_: (i for i in [1])),
                                 [11], 3, runtime, output)
        self.assertEqual(events[-1], "stop")

    def test_capture_space_preflight(self):
        destination = Path("example.gputrace")
        with patch.object(profile.shutil, "disk_usage", return_value=SimpleNamespace(free=32 * 1024**3)):
            profile.check_space(destination, 32, 48)
            with self.assertRaises(RuntimeError):
                profile.check_space(destination, 512, 48)

    def test_explicit_permissions_and_capture_destination(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stderr(io.StringIO()):
            target = Path(folder).resolve() / "step.gputrace"
            required = ["--model", folder, "--cpu", "--gpu"]
            self.assertEqual(profile.parse(required + ["--capture", str(target)]).capture, target)
            target.touch()
            for extra in (["--capture", str(target)], ["--capture", "data.gputrace"],
                          ["--tokens", "1"], ["--diagnostic", "--mode", "sync"]):
                with self.assertRaises(SystemExit):
                    profile.parse(required + extra)
            with self.assertRaises(SystemExit):
                profile.parse(required[:-1])
            with self.assertRaises(SystemExit):
                profile.parse(required[:-2] + ["--gpu"])

    def test_one_worker_at_a_time_and_safe_csv(self):
        modes = []

        def child(command, **kwargs):
            mode = command[command.index("--mode")+1]
            modes.append(mode)
            stream = io.StringIO()
            writer = csv.DictWriter(stream, profile.FIELDS)
            writer.writeheader()
            writer.writerow(dict(mode=mode, kind="interval", interval=0, repetition=0,
                                 wall_ns=100, token_sha256="a"*64))
            return SimpleNamespace(stdout=stream.getvalue())

        args = profile.parse(["--model", "private-location", "--cpu", "--gpu", "--diagnostic"])
        with patch.object(profile.subprocess, "run", side_effect=child):
            rows = profile.diagnostic(args)
        self.assertEqual(modes, list(profile.MODES))
        self.assertNotIn("private-location", str(rows))
        self.assertNotIn(profile.PROMPTS[0], str(rows))
        self.assertNotIn("token_ids", profile.FIELDS)
