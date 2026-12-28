"""Owner-thread behavior, interleaving, placement and timing integrity."""

import base64
from contextlib import contextmanager, redirect_stderr
import io
from pathlib import Path
import struct
import sys
import threading
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sdk"))
sys.path.insert(0, str(ROOT / "examples"))
from ramo import ProtocolError, RemoteExperts
from ramo._bank_pipeline import BankQueue, overlap_ns, pipeline
from ramo._expert_wire import LAYOUTS
import parallel_banks as bench
from summarize_pipeline import compare


class PipelineTests(unittest.TestCase):
    def test_round_robin_independent_stop_and_bound(self):
        starts, stops = [], []
        left = [3, 1]

        def begin(i):
            starts.append(i)
            return left[i]

        def finish(i, state):
            self.assertEqual(state, left[i])
            stops.append(i)
            left[i] -= 1
            return not left[i]

        pipeline([0, 1], begin, finish)
        self.assertEqual(starts, [0, 1, 0, 0])
        self.assertEqual(stops, starts)
        for group in ([], [0, 1, 2]):
            with self.assertRaises(ValueError):
                pipeline(group, begin, finish)

    def test_owner_thread_and_pending_work_drains_on_failure(self):
        start, release = threading.Event(), threading.Event()
        actions = []

        @contextmanager
        def factory():
            worker = threading.current_thread()
            self.assertIsNot(worker, threading.main_thread())
            lease = Mock()

            def record(*args, **kwargs):
                self.assertIs(threading.current_thread(), worker)
                actions.append(args[0])

            lease._call.side_effect = record
            try:
                yield lease
            finally:
                record("closed")

        with self.assertRaisesRegex(ValueError, "timing"), BankQueue.open(factory) as queue:
            def evaluate(*args):
                queue._call("evaluated")
                start.set()
                if not release.wait(5):
                    raise AssertionError("Owner stalled.")
                raise ValueError("timing")

            queue._call("upload")
            one = queue.submit(evaluate, ())
            self.assertTrue(start.wait(5))
            two = queue.submit(evaluate, ())
            release.set()
            queue.drain()
            with self.assertRaises(RuntimeError):
                two.result()
            one.result()
        self.assertEqual(actions, ["upload", "evaluated", "closed"])

    def test_overlap_only_counts_simultaneous_intervals_once(self):
        self.assertEqual(overlap_ns([(1, 4), (6, 8), (9, 15)], [(0, 2), (3, 10), (12, 17)]), 8)
        self.assertEqual(overlap_ns([], [(0, 100)]), 0)

    def test_timing_header_is_optional_and_cannot_mask_bad_output(self):
        lease = Mock()
        remote = RemoteExperts(lease)
        remote._layout = LAYOUTS[1]
        remote.bytes_written = remote._layout.bank_bytes
        tensor = bytes(256)

        def evaluate(head, output=tensor):
            lease._call.return_value = {"data": base64.b64encode(b"\x01" + head + output).decode()}
            return remote._evaluate(io.BytesIO(bytes(262)), 1, timed=True)

        self.assertEqual(evaluate(struct.pack(">QQ", 500, 700)), tensor)
        self.assertEqual(base64.b64decode(lease._call.call_args.kwargs["data"])[:2], bytes([7, 1]))
        for a, b in ((0, 1), (12, 11), (26_000_000_000, 28_000_000_000), (1, 35_000_000_000)):
            with self.assertRaises(ProtocolError):
                evaluate(struct.pack(">QQ", a, b))
        with self.assertRaises(ProtocolError):
            evaluate(b"")
        with self.assertRaises(ProtocolError):
            evaluate(struct.pack(">QQ", 500, 700), b"\x80\x7f" + bytes(254))
        self.assertEqual((remote.calls, remote.provider_ns, remote.socket_ns, remote.received_bytes),
                         (1, 500, 700, 256))

    def test_no_implicit_access_or_permission_fallback(self):
        common = ["--model", "fixture", "--cpu", "--gpu", "--mode", "overlap"]
        for flags in ([], ["--agent", "mock"], ["--helper", "fixture", "--link", "test"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                bench.options(common + flags)
        args = bench.options(common + ["--helper", "fixture"])
        self.assertTrue(args.timed_provider)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            bench.options(common[:-1] + ["local", "--timed-provider"])

    @patch.object(bench, "version", return_value="test")
    def test_local_unless_both_sets_pay_back_the_upload(self, _):
        rows = [dict(token_sha256=r["token_sha256"], tokens=32, elapsed_ms=2500, first_ms=500,
                     decode_ns=2000000000, case=r["case"], step=int(r["step"]), prompt_tokens=int(r["prompt_tokens"]))
                for group in bench.schedules() for _, r in group]
        control = dict(name="local", kind="local", sdk="test", cache_mib=5120, results=rows,
                       set_seconds=[30, 30], released=True, calls=0, answers=24, tokens=768, upload_s=0,
                       overlap_ms=0, exchange_ms=0, wall_s=60, aggregate_tps=768/60)
        other = dict(control, name="overlap", kind="peer", calls=792, upload_s=10, set_seconds=[23, 24],
                     wall_s=47, aggregate_tps=768/47, overlap_ms=800, exchange_ms=1000)
        report = compare(control, other)
        self.assertAlmostEqual(report["including_upload_tps"], 768 / 57)
        self.assertAlmostEqual(report["median_decode_tps"], 31 / 2)
        self.assertEqual((report["throughput_choice"], report["latency_choice"]), ("overlap", "local"))
        with self.assertRaises(ValueError):
            compare(control, dict(other, cache_mib=4096))
        self.assertEqual(bench.choose(control, other, 5120), "overlap")
        self.assertEqual(bench.choose(control, other, 5120, goal="latency"), "local")
        short = dict(other, results=[dict(r, elapsed_ms=1900, decode_ns=1400000000) for r in rows])
        self.assertEqual(bench.choose(control, short, 5120, goal="latency"), "overlap")
        for diff in (dict(set_seconds=[22, 25]), dict(released=False), dict(cache_mib=4096),
                     dict(wall_s=1), dict(calls=24), dict(overlap_ms=1001), dict(tokens=4096),
                     dict(results=[dict(rows[0], step=2)] + rows[1:]),
                     dict(results=[dict(rows[0], decode_ns=1)] + rows[1:]),
                     dict(kind="helper"), dict(results=rows[:-1]), dict(upload_s=float("nan")),
                     dict(results=[dict(rows[0], token_sha256="bad")] + rows[1:])):
            self.assertEqual(bench.choose(control, other | diff, 5120), "local")


if __name__ == "__main__":
    unittest.main()
