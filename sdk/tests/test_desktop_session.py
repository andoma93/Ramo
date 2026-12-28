"""Exercise the desktop pipe protocol with fake model and pressure readings."""

import io
import json
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import _desktop as desktop


MODEL = Path(__file__).resolve().parent
REQUEST = dict(backend="mlx", path=str(MODEL), stream=True, expert_cache_mib=64,
               async_experts=True, prompt="sample", limit=1)
STATS = dict(hits=5, misses=4, peak_bytes=64 * 1024**2, overlap_batches=1)


def frame(request):
    return json.dumps(request).encode() + b"\n"


class Output(io.BytesIO):
    def __init__(self):
        super().__init__()
        self.flushes = []

    def flush(self):
        self.flushes.append(self.tell())

    def records(self):
        return [json.loads(line) for line in self.getvalue().splitlines()]


class DesktopSessionTests(unittest.TestCase):
    def setUp(self):
        for name in ("load", "snapshot", "select.select"):
            replace = patch("ramo._desktop." + name)
            setattr(self, name.split(".")[-1], replace.start())
            self.addCleanup(replace.stop)
        self.select.side_effect = lambda readers, writers, errors, timeout: (readers, writers, [])
        self.snapshot.return_value = dict(pressure_level=1)
        self.model = self.load.return_value
        self.model.encode.return_value = [1]
        self.model.tokens.return_value = [2]
        self.model.decode.return_value = "answer"
        self.model.peak_bytes.return_value = 120
        self.model.active_cache_mib = 32
        self.model.expert_cache_stats.return_value = STATS
        self.channel = Output()

    def run_main(self, data, *args):
        # Keep the real test process descriptors and environment untouched.
        runtime = SimpleNamespace(argv=["ramo._desktop", *args], stdin=SimpleNamespace(buffer=io.BytesIO(data)),
                                  platform="darwin", maxsize=sys.maxsize)
        host = SimpleNamespace(environ={}, dup=Mock(return_value=4), dup2=Mock(),
                               fdopen=Mock(return_value=nullcontext(self.channel)))
        with patch.object(desktop, "sys", runtime), patch.object(desktop, "os", host):
            return desktop.main()

    def test_reuses_weights_and_reports_per_request_deltas(self):
        requests = [REQUEST | dict(prompt=prompt, limit=limit, adaptive_cache=True)
                    for prompt, limit in (("one", 1), ("two", 2), ("three", 1))]
        self.model.tokens.side_effect = [[2], [3, 4], [5]]
        self.model.decode.side_effect = ["hello", "line\nbreak", "é"]
        self.model.expert_cache_stats.side_effect = [
            STATS, dict(hits=17, misses=6, peak_bytes=32 * 1024**2, overlap_batches=3),
            dict(hits=18, misses=8, peak_bytes=48 * 1024**2, overlap_batches=3)]
        self.snapshot.side_effect = [dict(pressure_level=1, disk_read_bytes=n) for n in (1, 10, 20, 25, 40, 70, 100)]
        self.assertEqual(self.run_main(b"".join(map(frame, requests)), "--session"), 0)
        self.load.assert_called_once_with("mlx", MODEL, 2048, True, expert_cache_mib=64,
                                          async_experts=True, adaptive_cache=True)
        self.model.close.assert_called_once_with()
        self.assertEqual(self.model.encode.call_args_list, [call(r["prompt"]) for r in requests])
        self.assertEqual(self.model.tokens.call_args_list, [call([1], r["limit"]) for r in requests])
        replies = self.channel.records()
        self.assertEqual([r["request_index"] for r in replies], [1, 2, 3])
        self.assertEqual([r["text"] for r in replies], ["hello", "line\nbreak", "é"])
        self.assertEqual([r["count"] for r in replies], [1, 2, 1])
        self.assertEqual([r["generation_read_bytes"] for r in replies], [10, 15, 30])
        self.assertEqual([r["expert_cache"] for r in replies],
                         [STATS, dict(STATS, hits=12, misses=2, overlap_batches=2),
                          dict(STATS, hits=1, misses=2, overlap_batches=0)])
        self.assertEqual(["gap_p95_ms" in r for r in replies], [False, True, False])
        self.assertEqual([r["active_cache_mib"] for r in replies], [32] * 3)
        self.assertTrue(all(not {"prompt", "token_ids", "path", "prompt_tokens"} & r.keys() for r in replies))
        wire = self.channel.getvalue()
        self.assertEqual(self.channel.flushes, [i + 1 for i, b in enumerate(wire) if b == 10])

    def test_one_shot_still_reads_only_one_request(self):
        request = dict(REQUEST, adaptive_cache=True)
        self.assertEqual(self.run_main(frame(request) * 2), 0)
        reply, = self.channel.records()
        self.assertEqual(reply["active_cache_mib"], 32)
        self.assertNotIn("request_index", reply)
        self.model.close.assert_called_once_with()
        self.select.assert_not_called()
        self.assertEqual(self.run_main(frame(request), "--other"), 1)
        self.load.assert_called_once()

    def test_local_modes_are_fixed_and_the_sidecar_path_stays_private(self):
        base = dict(REQUEST, expert_cache_mib=512)
        path = str(Path(__file__).resolve())
        for options in (dict(native_metal=True), dict(mapped_layers=1),
                        dict(mapped_layers=1, native_metal=True), dict(mixed_experts=path),
                        dict(reserve_round=True), dict(prefill_guard=True), dict(packed_experts=path),
                        dict(mapped_layers=1, native_metal=True, reserve_round=True, prefill_guard=True,
                             packed_experts=path)):
            self.load.reset_mock()
            self.channel = Output()
            session = frame(base | options) * 2 + frame(base)
            self.assertEqual(self.run_main(session, "--session"), 1)
            self.load.assert_called_once_with("mlx", MODEL, 2048, True, expert_cache_mib=512,
                                              async_experts=True, **options)
            self.assertEqual(self.model.tokens.call_count, 2)
            self.assertNotIn(path.encode(), self.channel.getvalue())
            self.model.close.assert_called_once()
        self.load.reset_mock()
        for bad in (dict(native_metal=False), dict(native_metal=1), dict(mapped_layers=0),
                    dict(mapped_layers=2), dict(mapped_layers=True), dict(mixed_experts=None),
                    dict(mixed_experts="sidecar"), dict(mixed_experts=path, native_metal=True),
                    dict(native_metal=True, adaptive_metal=True), dict(mapped_layers=1, experimental_metal=True),
                    dict(reserve_round=False), dict(prefill_guard=1), dict(packed_experts=None),
                    dict(packed_experts="relative.ramopack"), dict(packed_experts=path, mixed_experts=path),
                    dict(reserve_round=True, adaptive_metal=True), dict(prefill_guard=True, experimental_metal=True)):
            self.assertEqual(self.run_main(frame(base | bad), "--session"), 1)
        self.load.assert_not_called()

    def test_metal_mode_is_opt_in_and_fixed_for_the_entire_session(self):
        experimental = dict(REQUEST, experimental_metal=True)
        adaptive = dict(REQUEST, adaptive_metal=True)
        for flag in ("experimental_metal", "adaptive_metal"):
            self.load.reset_mock()
            self.channel = Output()
            self.assertEqual(self.run_main(frame(REQUEST | {flag: True})), 0)
            self.load.assert_called_once_with("mlx", MODEL, 2048, True, expert_cache_mib=64,
                                              async_experts=True, **{flag: True})
            self.assertNotIn(flag, self.channel.records()[0])
        for first, changed in ((experimental, REQUEST), (REQUEST, experimental),
                               (adaptive, REQUEST), (REQUEST, adaptive),
                               (experimental, adaptive), (adaptive, experimental)):
            self.load.reset_mock()
            self.channel = Output()
            self.assertEqual(self.run_main(frame(first) * 2 + frame(changed), "--session"), 1)
            self.load.assert_called_once()
            self.assertEqual(self.model.tokens.call_count, 2)
            self.model.close.assert_called_once()
            self.assertEqual(len(self.channel.records()), 2)

    def test_session_requires_cached_local_mlx(self):
        base = dict(backend="mlx", path=str(MODEL), prompt="sample", limit=1)
        for request in (base, dict(base, stream=True), dict(base, backend="llama"),
                        dict(base, stream=True, adaptive_cache=True), dict(REQUEST, stream=False),
                        dict(REQUEST, expert_cache_mib=True), dict(REQUEST, lease="peer"),
                        dict(REQUEST, adaptive_cache=1), dict(REQUEST, adaptive_cache="true"),
                        dict(base, stream=True, experimental_metal=True),
                        dict(REQUEST, experimental_metal=False), dict(REQUEST, experimental_metal=1),
                        dict(REQUEST, experimental_metal="true"), dict(REQUEST, experimental_metal=None),
                        dict(base, stream=True, adaptive_metal=True),
                        dict(REQUEST, adaptive_metal=False), dict(REQUEST, adaptive_metal=1),
                        dict(REQUEST, adaptive_metal="true"), dict(REQUEST, adaptive_metal=None),
                        dict(REQUEST, experimental_metal=True, adaptive_metal=True)):
            with self.subTest(request=request):
                self.assertEqual(self.run_main(frame(request), "--session"), 1)
        self.load.assert_not_called()
        self.assertEqual(self.channel.getvalue(), b"")

    def test_configuration_change_stops_before_generation_or_reload(self):
        for change in (dict(path=str(MODEL.parent)), dict(expert_cache_mib=32),
                       dict(async_experts=False), dict(adaptive_cache=True), dict(limit=129), dict(op="load")):
            with self.subTest(change=change):
                self.load.reset_mock()
                self.channel = Output()
                frames = frame(REQUEST) + frame(REQUEST | change) + frame(REQUEST)
                self.assertEqual(self.run_main(frames, "--session"), 1)
                self.load.assert_called_once()
                self.model.tokens.assert_called_once()
                self.model.close.assert_called_once()
                reply, = self.channel.records()
                self.assertNotIn("active_cache_mib", reply)

    def test_native_read_settings_stay_fixed_across_prompts(self):
        settings = dict(native_metal=True, readers=2, split_min=8, cost_aware=True, read_policy="adaptive",
                        hint_window=2048)
        first = REQUEST | settings
        self.assertEqual(self.run_main(frame(first), "--session"), 1)
        self.assertFalse(self.channel.getvalue())  # An unsplit layer cannot report overlap.
        self.model.expert_cache_stats.return_value = dict(STATS, overlap_batches=0)
        for change in (dict(readers=4), dict(split_min=3), dict(cost_aware=False), dict(read_policy="projections"),
                       dict(hint_window=8192)):
            self.load.reset_mock()
            self.channel = Output()
            self.assertEqual(self.run_main(frame(first) + frame(first | change), "--session"), 1)
            self.assertEqual(len(self.channel.records()), 1)
            self.load.assert_called_once_with("mlx", MODEL, 2048, True, expert_cache_mib=64,
                                              async_experts=True, **settings)
            self.model.tokens.assert_called_once()
            self.model.close.assert_called_once()

    def test_rejects_bad_active_budget_or_regressing_counters(self):
        for active in (None, 0, 65, True, 32.0):
            with self.subTest(active=active):
                self.model.active_cache_mib = active
                self.model.close.reset_mock()
                self.assertEqual(self.run_main(frame(dict(REQUEST, adaptive_cache=True)), "--session"), 1)
                self.assertFalse(self.channel.getvalue())
                self.model.close.assert_called_once()
        for key in ("hits", "misses", "overlap_batches"):
            with self.subTest(key=key):
                self.model.expert_cache_stats.side_effect = [STATS, STATS | {key: 0}]
                self.channel = Output()
                self.assertEqual(self.run_main(frame(REQUEST) * 2, "--session"), 1)
                self.assertEqual(len(self.channel.records()), 1)

    def test_memory_warning_fails_before_load_after_load_or_before_reply(self):
        for levels in ([2], [4], [None], [1, 2], [1, 1, 4]):
            with self.subTest(levels=levels):
                self.load.reset_mock()
                self.snapshot.side_effect = [dict(pressure_level=level) for level in levels]
                self.assertEqual(self.run_main(frame(REQUEST), "--session"), 1)
                self.assertEqual(self.load.call_count, int(len(levels) > 1))
                self.assertEqual(self.model.close.call_count, self.load.call_count)
                self.assertEqual(self.model.tokens.call_count, int(len(levels) == 3))
                self.assertFalse(self.channel.getvalue())

    def test_memory_warning_while_idle_closes_the_worker(self):
        self.select.side_effect = [([1], [], []), ([], [1], []), ([], [], [])]
        self.snapshot.side_effect = [dict(pressure_level=level) for level in (1, 1, 1, 2)]
        self.assertEqual(self.run_main(frame(REQUEST), "--session"), 1)
        self.assertEqual(len(self.channel.records()), 1)
        self.model.close.assert_called_once()

    def test_bounded_frames_and_fragmented_input(self):
        for data in (b"null\n", b"[]\n", b"\xff\n", b"bad\n", frame(REQUEST)[:-1],
                     b" " * desktop._MAX_REQUEST + frame(REQUEST)):
            self.assertEqual(self.run_main(data, "--session"), 1)
        self.load.assert_not_called()
        packet = frame(REQUEST).rjust(desktop._MAX_REQUEST)
        source = Mock(read1=Mock(side_effect=[packet[:10], packet[10:], b""]))
        desktop.session(source, self.channel)
        self.assertEqual(len(self.channel.records()), 1)
        self.model.close.assert_called_once()

    def test_idle_deadline_also_bounds_truncated_input_and_blocked_output(self):
        for blocked, suffix, status in (("read", b"", 0), ("read", b"{", 1), ("write", b"", 1)):
            with self.subTest(blocked=blocked, suffix=suffix):
                self.channel = Output()
                self.model.close.reset_mock()
                clock = Mock()
                clock.monotonic.return_value = 0

                def wait(readers, writers, errors, timeout):
                    if (blocked == "write" and writers) or (blocked == "read" and self.channel.flushes):
                        clock.monotonic.return_value += timeout
                        return [], [], []
                    return readers, writers, []

                self.select.side_effect = wait
                with patch.object(desktop, "time", clock):
                    self.assertEqual(self.run_main(frame(REQUEST) + suffix, "--session"), status)
                self.assertEqual(clock.monotonic.return_value, 150)
                self.assertEqual(len(self.channel.records()), int(blocked == "read"))
                self.model.close.assert_called_once()

    def test_generation_or_output_failure_aborts_without_leaking_details(self):
        for fail in ("generation", "oversize", "pipe"):
            with self.subTest(fail=fail):
                self.channel = Output()
                self.model.close.reset_mock()
                self.model.tokens.side_effect = RuntimeError("unpublished") if fail == "generation" else None
                self.model.decode.return_value = "x" * desktop._MAX_REPLY if fail == "oversize" else "answer"
                if fail == "pipe":
                    self.channel.write = Mock(side_effect=BrokenPipeError)
                self.assertEqual(self.run_main(frame(REQUEST) * 2, "--session"), 1)
                self.assertFalse(self.channel.getvalue())
                self.model.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
