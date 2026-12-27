"""Desktop and CLI boundaries, without starting a runtime or opening a socket."""

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import Generation
from ramo.__main__ import main
from ramo._desktop import generate
from ramo._model_worker import complete, load, run


class ExperimentalWorkerTest(unittest.TestCase):
    def setUp(self):
        self.path = Path(__file__).resolve().parent
        self.backend = Mock()
        self.model = self.backend.return_value
        self.model.offloaded = 0
        fake = patch.dict(sys.modules, {"ramo._mlx": SimpleNamespace(MLXBackend=self.backend)})
        fake.start()
        self.addCleanup(fake.stop)

    def test_worker_validates_the_cache_before_load(self):
        for flag in ("experimental_metal", "adaptive_metal"):
            for options in (dict(expert_cache_mib=0), {flag: 1}, dict(resident_layers=1),
                            dict(experimental_metal=True, adaptive_metal=True)):
                with self.subTest(flag=flag, options=options), self.assertRaises(ValueError):
                    load("mlx", self.path, 2048, True, **({"expert_cache_mib": 32, flag: True} | options))
            with self.assertRaises(ValueError):
                load("mlx", self.path, 2048, False, expert_cache_mib=32, **{flag: True})
        self.backend.assert_not_called()
        self.assertIs(load("mlx", self.path, 2048, True, expert_cache_mib=32), self.model)
        self.model.experimental_decode.assert_not_called()
        self.model.adaptive_decode.assert_not_called()

    def test_setup_failure_closes_without_falling_back(self):
        for options, setup in ((dict(experimental_metal=True), self.model.experimental_decode),
                               (dict(adaptive_metal=True), self.model.adaptive_decode),
                               (dict(native_metal=True, mapped_layers=1), self.model.accelerate),
                               (dict(packed_experts=__file__, reserve_round=True, prefill_guard=True),
                                self.model.accelerate),
                               (dict(mixed_experts=__file__), self.model.mixed_decode)):
            self.backend.reset_mock(side_effect=True)
            setup.side_effect = ValueError("unavailable")
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "unavailable"):
                load("mlx", self.path, 2048, True, expert_cache_mib=512, **options)
            self.model.close.assert_called_once_with()
            self.backend.assert_called_once()

    def test_worker_starts_only_the_selected_expert_mode(self):
        for layers, native in ((0, True), (1, False), (47, True)):
            self.backend.reset_mock()
            load("mlx", self.path, 2048, True, expert_cache_mib=324 * layers + 32,
                 mapped_layers=layers, native_metal=native)
            self.model.accelerate.assert_called_once_with(mapped_layers=layers, native=native)
            self.model.mixed_decode.assert_not_called()
        self.backend.reset_mock()
        load("mlx", self.path, 2048, True, expert_cache_mib=324, mixed_experts=__file__)
        self.model.mixed_decode.assert_called_once_with(Path(__file__).resolve())
        self.model.accelerate.assert_not_called()
        self.model.adaptive_decode.assert_not_called()
        self.model.experimental_decode.assert_not_called()

    def test_worker_accelerates_with_each_option_and_the_combined_configuration(self):
        path = Path(__file__).resolve()
        for extra in (dict(reserve_round=True), dict(prefill_guard=True), dict(packed_experts=path),
                      dict(reserve_round=True, prefill_guard=True, packed_experts=path)):
            self.backend.reset_mock()
            together = len(extra) == 3
            layers = 1 if together else 0
            request = dict(op="load", backend="mlx", path=str(self.path), context=2048, stream=True,
                           expert_cache_mib=356 if together else 32, **extra)
            if together:
                request.update(mapped_layers=1, native_metal=True)
            if "packed_experts" in request:
                request["packed_experts"] = str(path)
            channel = io.BytesIO()
            run(channel, io.BytesIO(json.dumps(request).encode() + b"\n"))
            self.assertTrue(json.loads(channel.getvalue())["done"])
            self.model.accelerate.assert_called_once_with(mapped_layers=layers, native=together, **extra)
            self.model.experimental_decode.assert_not_called()
            self.model.adaptive_decode.assert_not_called()
            self.model.mixed_decode.assert_not_called()
            self.model.close.assert_called_once()

    def test_worker_rejects_noncanonical_local_options_and_runtime_edits(self):
        start = dict(op="load", backend="mlx", path=str(self.path), context=2048, stream=True,
                     expert_cache_mib=512)

        def commands(*requests):
            output = io.BytesIO()
            run(output, io.BytesIO(b"".join(json.dumps(r).encode() + b"\n" for r in requests)))
            return list(map(json.loads, output.getvalue().splitlines()))

        for invalid in (dict(native_metal=1), dict(native_metal=False), dict(mapped_layers=0),
                        dict(mapped_layers=True), dict(mapped_layers=2), dict(mixed_experts=None),
                        dict(mixed_experts="relative.bin"), dict(mixed_experts=str(self.path)),
                        dict(mixed_experts=__file__, native_metal=True),
                        dict(reserve_round=False), dict(reserve_round=1), dict(prefill_guard=None),
                        dict(prefill_guard=0), dict(packed_experts=None), dict(packed_experts="relative.ramopack"),
                        dict(packed_experts=str(self.path)), dict(packed_experts=__file__, adaptive_metal=True)):
            self.assertIn("error", commands(start | invalid)[0])
        self.backend.assert_not_called()
        for mode in (dict(mapped_layers=1), dict(native_metal=True), dict(mixed_experts=__file__),
                     dict(reserve_round=True), dict(prefill_guard=True), dict(packed_experts=__file__)):
            for change in (dict(op="stage"), dict(op="attach"), dict(op="remote"), dict(op="placement"),
                           dict(op="generate", mapped_layers=0), dict(op="generate", native_metal=False),
                           dict(op="generate", mixed_experts=__file__), dict(op="generate", reserve_round=True),
                           dict(op="generate", prefill_guard=False), dict(op="generate", packed_experts=__file__)):
                self.backend.reset_mock()
                payload = dict(layer=0, layers=1, mode="remote", prompt=[1], limit=2)
                opened, denied = commands(start | mode, payload | change)
                self.assertIs(opened["done"], True)
                self.assertIn("error", denied)
                self.model.close.assert_called_once()
                for operation in (self.model.remote, self.model.attach, self.model.stage,
                                  self.model.placement, self.model.tokens):
                    operation.assert_not_called()

    def test_worker_configures_once_and_blocks_reconfiguration_and_peer_operations(self):
        start = dict(op="load", backend="mlx", path=str(self.path), context=2048, stream=True,
                     expert_cache_mib=32)
        self.model.expert_cache_stats.return_value = {"hits": 2}
        for flag in ("experimental_metal", "adaptive_metal"):
            for change in (dict(op="generate", experimental_metal=False, prompt=[1], limit=2),
                           dict(op="generate", adaptive_metal=True, prompt=[1], limit=2),
                           dict(op="remote", layer=0), dict(op="stage", layer=0, layers=1), dict(op="attach", layer=0)):
                self.backend.reset_mock()
                channel = io.BytesIO()
                requests = [start | {flag: True}, dict(op="expert_cache_stats"), change]
                run(channel, io.BytesIO(b"".join(json.dumps(r).encode() + b"\n" for r in requests)))
                opened, stats, denied = map(json.loads, channel.getvalue().splitlines())
                self.assertIs(opened["done"], True)
                self.assertEqual(stats, {"done": {"hits": 2}})
                self.assertIn("error", denied)
                if flag == "adaptive_metal":
                    self.model.adaptive_decode.assert_called_once_with()
                    self.model.experimental_decode.assert_not_called()
                else:
                    self.model.experimental_decode.assert_called_once_with(device=True, prefetch=True, fused=True)
                    self.model.adaptive_decode.assert_not_called()
                self.model.close.assert_called_once_with()
                for operation in (self.model.remote, self.model.attach, self.model.stage, self.model.tokens):
                    operation.assert_not_called()


class GenerationTest(unittest.TestCase):
    @patch("ramo._desktop.load")
    def test_single_desktop_query(self, load):
        backend = load.return_value
        backend.encode.return_value = [1]
        backend.tokens.return_value = [3]
        backend.decode.return_value = "answer"
        backend.peak_bytes.return_value = 120
        path = Path(__file__).resolve().parent
        request = dict(backend="mlx", path=str(path), prompt="hello", limit=1, stream=True)
        result = generate(request)
        load.assert_called_once_with("mlx", path, 2048, True)
        backend.close.assert_called_once()
        self.assertEqual(result["text"], "answer")
        self.assertEqual(result["count"], 1)
        self.assertNotIn("token_ids", result)
        self.assertNotIn("expert_cache", result)
        self.assertNotIn("generation_read_bytes", result)
        self.assertNotIn("gap_p95_ms", result)
        backend.expert_cache_stats.assert_not_called()
        self.assertIsNone(result["decode_tps"])
        self.assertIsNotNone(result["ttft_ms"])

    @patch("ramo._desktop.load")
    def test_desktop_expert_cache_options_and_counters(self, load):
        backend = load.return_value
        backend.encode.return_value = [1]
        backend.tokens.return_value = [2]
        backend.decode.return_value = "answer"
        backend.peak_bytes.return_value = 120
        path = Path(__file__).resolve().parent
        request = dict(backend="mlx", path=str(path), prompt="hello", limit=1, stream=True)
        for size, asynchronous, overlaps in ((32, False, 0), (512, True, 0), (65536, True, 3)):
            with self.subTest(size=size):
                load.reset_mock()
                stats = dict(hits=16, misses=8, peak_bytes=size * 1024**2, overlap_batches=overlaps)
                backend.expert_cache_stats.return_value = stats | {"extra": "omit"}
                options = {"expert_cache_mib": size}
                if asynchronous:
                    options["async_experts"] = True
                result = generate(request | options)
                load.assert_called_once_with("mlx", path, 2048, True, expert_cache_mib=size, async_experts=asynchronous)
                backend.expert_cache_stats.assert_called_once_with()
                backend.close.assert_called_once_with()
                self.assertEqual(result["expert_cache"], stats)
                self.assertNotIn("gap_p95_ms", result)
                self.assertEqual(result["peak_bytes"], 120)
                self.assertNotIn("offloaded", result)

    @patch("ramo._desktop.load")
    def test_cache_disk_reads_and_nearest_rank_exclude_first_token_latency(self, load):
        backend = load.return_value
        backend.encode.return_value = [1]
        backend.tokens.return_value = list(range(21))
        backend.decode.return_value = "answer"
        backend.expert_cache_stats.return_value = dict(hits=1, misses=1, peak_bytes=10, overlap_batches=0)
        path = Path(__file__).resolve().parent
        request = dict(backend="mlx", path=str(path), prompt="hello", limit=21, stream=True, expert_cache_mib=512)
        times = [0, *range(10, 29), 30, 34, 36]
        for start, end, expected in ((7, 37, 30), (7, 7, 0), (None, None, None)):
            samples = [dict(disk_read_bytes=value) for value in (start, end)]
            with patch("ramo._desktop.snapshot", side_effect=samples), \
                    patch("ramo._model_worker.time.perf_counter", side_effect=times):
                result = generate(request)
            self.assertEqual(result.get("generation_read_bytes"), expected)
            self.assertEqual(result["gap_p95_ms"], 2000)

    @patch("ramo._desktop.load")
    def test_cache_requires_streamed_mlx_and_explicit_budget(self, load):
        request = dict(backend="mlx", path=str(Path(__file__).resolve().parent), prompt="hi", limit=1, stream=True)
        with self.assertRaises(ValueError):
            generate(request | dict(async_experts=True))
        for extra in (dict(backend="llama", stream=False), dict(stream=False), dict(stream=1),
                      dict(gpu_layers=-1), dict(resident_layers=1), dict(async_experts=1),
                      dict(async_experts="true"), dict(async_experts=None)):
            with self.assertRaises(ValueError):
                generate(request | dict(expert_cache_mib=512) | extra)
        for value in (0, 31, 65537, -1, True, "128", 256.0, None):
            with self.assertRaises(ValueError):
                generate(request | dict(expert_cache_mib=value))
        load.assert_not_called()

    @patch("ramo._desktop.load")
    def test_cache_rejects_missing_or_inconsistent_stats(self, load):
        backend = load.return_value
        backend.encode.return_value = [1]
        backend.tokens.return_value = []
        backend.decode.return_value = ""
        backend.peak_bytes.return_value = 0
        request = dict(backend="mlx", path=str(Path(__file__).resolve().parent),
                       prompt="hi", limit=1, stream=True, expert_cache_mib=32)
        stats = dict(hits=0, misses=0, peak_bytes=0, overlap_batches=0)
        for data in (None, {}, stats | dict(hits=-1), stats | dict(misses=True),
                     stats | dict(peak_bytes=32 * 1024**2 + 1), stats | dict(overlap_batches=1)):
            backend.expert_cache_stats.return_value = data
            with self.assertRaises(ValueError):
                generate(request)
            backend.close.assert_called_once_with()
            backend.close.reset_mock()
        del backend.expert_cache_stats
        with self.assertRaises(ValueError):
            generate(request)
        backend.close.assert_called_once_with()

    @patch("ramo._desktop.load")
    def test_desktop_refuses_invalid_or_remote_requests(self, load):
        request = dict(backend="llama", path=str(Path(__file__).resolve()), prompt="hello", limit=1)
        for override in (dict(lease="remote"), dict(stream=True), dict(backend="other"), dict(limit=True),
                         dict(limit=129), dict(path="model.gguf"), dict(prompt="  "), dict(prompt="a"*32769)):
            with self.assertRaises(ValueError):
                generate(request | override)
        load.assert_not_called()

    @patch("ramo._desktop.load")
    def test_no_tokens_and_fresh_timing(self, load):
        backend = load.return_value
        backend.tokens.return_value = []
        backend.decode.return_value = ""
        result = complete(backend, 64, [2], 8)
        self.assertFalse(result["token_ids"])
        self.assertIsNone(result["decode_tps"])
        self.assertIsNone(result["ttft_ms"])
        with self.assertRaises(ValueError):
            complete(backend, 64, [2]*60, 8)
        backend.tokens.assert_called_once()

    @patch("ramo.__main__.Client")
    @patch("ramo.__main__.LocalModel")
    def test_local_cli_never_starts_agent(self, local, client):
        model = local.return_value.__enter__.return_value
        model.generate.return_value = Generation("answer", (3,), 1, 21, None, 25, None)
        model.load_ms = 56
        argv = ["ramo", "generate", "--backend", "llama", "--model", "tiny.gguf", "--cpu"]
        out = io.StringIO()
        with patch.object(sys, "argv", argv), patch("builtins.input", return_value="hello"), \
                contextlib.redirect_stdout(out):
            self.assertEqual(main(), 0)
        self.assertEqual(json.loads(out.getvalue())["local"]["text"], "answer")
        client.assert_not_called()

    @patch("ramo.__main__.Client")
    @patch("ramo.__main__.LocalModel")
    def test_cli_sharing_requires_both_options(self, local, client):
        argv = ["ramo", "generate", "--backend", "mlx", "--model", "model", "--cpu", "--gpu"]
        for extra in (["--share-weights"], ["--expert-layer", "0"], ["--link", "test"]):
            with patch.object(sys, "argv", argv + extra), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(), 1)
        local.assert_not_called()
        client.assert_not_called()
