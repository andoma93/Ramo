"""Local startup options for streamed expert loading and retention."""

import contextlib
import io
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import LocalModel
from ramo.__main__ import main
from ramo._desktop import _settings
from ramo._model_worker import run
from ramo.model import _metal_options, _wire_metal_options
from ramo.server import _input


# Use an existing file for option validation. No real weights or backend are loaded.
FILE = Path(__file__).resolve()
GROUP = dict(direct_groups=1, packed_experts=str(FILE))
DYNAMIC = dict(dynamic_reserve=True)
COMBINED = GROUP | DYNAMIC | dict(mapped_layers=3, native_metal=True, prefill_guard=True)
READS = dict(readers=4, split_min=3, cost_aware=True)
NATIVE = dict(native_metal=True, async_experts=True)
START = dict(backend="mlx", path=str(FILE.parent), stream=True, expert_cache_mib=6000)


class GroupOptionTests(unittest.TestCase):
    def test_read_settings_require_native_async_and_omit_defaults(self):
        defaults = dict(readers=1, split_min=1, cost_aware=False, read_policy="rows", hint_window=0)
        self.assertEqual(_metal_options(0, **defaults), {})
        self.assertEqual(_metal_options(6000, **NATIVE, **defaults), dict(native_metal=True))
        for readers in (1, 2, 4):
            for split in range(1, 9):
                settings = dict(readers=readers, split_min=split, cost_aware=True)
                expected = {key: value for key, value in settings.items() if value != defaults[key]}
                model = LocalModel(**START, **NATIVE, **settings, cpu=True, gpu=True)
                self.assertEqual(model._metal, dict(expected, native_metal=True))
        for key, value in dict(READS, hint_window=2048).items():
            for opt in ({}, dict(native_metal=True), dict(async_experts=True)):
                with self.subTest(key=key, opt=opt), self.assertRaises(ValueError):
                    LocalModel(**START, **opt, **{key: value}, cpu=True, gpu=True)

    def test_hint_window_works_with_any_native_async_reader_count(self):
        desktop = dict(START, prompt="sample", limit=1)
        for window in (2048, 4096, 8192):
            for readers in (1, 2, 4):
                settings = dict(NATIVE, hint_window=window)
                if readers > 1:
                    settings.update(readers=readers, read_policy="adaptive")
                with self.subTest(window=window, readers=readers):
                    model = LocalModel(**START, **settings, cpu=True, gpu=True)
                    self.assertEqual(model._metal, {k: v for k, v in settings.items() if k != "async_experts"})
                    self.assertEqual(_settings(desktop | settings)[1], dict(settings, expert_cache_mib=6000))
            for required in ("native_metal", "async_experts"):
                with self.assertRaises(ValueError):
                    _settings(desktop | NATIVE | {required: False, "hint_window": window})

    def test_read_policy_requires_parallel_native_async_and_exact_names(self):
        desktop = dict(START, prompt="sample", limit=1)
        for policy in ("projections", "adaptive"):
            for readers in (2, 4):
                settings = dict(NATIVE, readers=readers, read_policy=policy)
                expected = dict(native_metal=True, readers=readers, read_policy=policy)
                model = LocalModel(**START, **settings, cpu=True, gpu=True)
                self.assertEqual(model._metal, expected)
                self.assertEqual(_settings(desktop | settings)[1], dict(settings, expert_cache_mib=6000))
            for invalid in (NATIVE, dict(readers=2, native_metal=True), dict(readers=4, async_experts=True)):
                with self.assertRaises(ValueError):
                    _metal_options(6000, **invalid, read_policy=policy)
                with self.assertRaises(ValueError):
                    _settings(dict(desktop, **invalid, read_policy=policy))
        for invalid in (None, True, 1, [], "", "Adaptive", "adaptive ", "projection"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    LocalModel(**START, **NATIVE, cpu=True, gpu=True, readers=2, read_policy=invalid)
                with self.assertRaises(ValueError):
                    _settings(dict(desktop, **NATIVE, readers=2, read_policy=invalid))
        with self.assertRaises(ValueError):
            _settings(dict(desktop, **NATIVE, readers=2, read_policy="rows"))

    def test_read_settings_use_strict_types_and_canonical_desktop_frames(self):
        desktop = dict(START, **NATIVE, prompt="sample", limit=1)
        self.assertEqual(_settings(desktop | READS)[1], dict(NATIVE, **READS, expert_cache_mib=6000))
        for key, values in (("readers", (None, True, 2.0, "4", 0, 3, 5)),
                            ("split_min", (None, True, 3.0, "1", 0, 9)),
                            ("hint_window", (None, True, False, 0.0, 2048.0, "4096", -1, 1, 1024, 8193)),
                            ("cost_aware", (None, 0, 1, "true"))):
            for value in values:
                options = {key: value}
                with self.subTest(key=key, value=value):
                    with self.assertRaises(ValueError):
                        _metal_options(6000, **NATIVE, **options)
                    with self.assertRaises(ValueError):
                        _settings(desktop | options)
        for invalid in (dict(readers=1), dict(split_min=1), dict(cost_aware=False),
                        dict(hint_window=0), dict(async_experts=False)):
            with self.assertRaises(ValueError):
                _settings(desktop | READS | invalid)

    def test_budget_counts_groups_only_on_remaining_layers_and_rounds_up(self):
        for mapped, groups in ((0, 1), (0, 8), (1, 1), (3, 1), (3, 4), (47, 8)):
            # Eight original 4-bit expert rows per group plus the 32 MiB pool.
            rows = 128 * mapped + (48 - mapped) * groups * 8
            minimum = 32 + (rows * 2654208 + 1048575) // 1048576
            options = dict(COMBINED, mapped_layers=mapped, direct_groups=groups, packed_experts=FILE)
            with self.subTest(mapped=mapped, groups=groups):
                with self.assertRaisesRegex(ValueError, str(minimum)):
                    _metal_options(minimum - 1, **options)
                enabled = _metal_options(minimum, **options)
                self.assertEqual(enabled, {k: v for k, v in dict(options, packed_experts=str(FILE)).items() if v})
                self.assertEqual(_wire_metal_options(dict(expert_cache_mib=minimum, **enabled)), enabled)

    def test_defaults_are_omitted_and_dynamic_reservation_can_run_alone(self):
        self.assertEqual(_metal_options(0, dynamic_reserve=False, direct_groups=0), {})
        self.assertEqual(_metal_options(32, **DYNAMIC), DYNAMIC)
        self.assertEqual(_metal_options(1004, **GROUP), GROUP)
        self.assertEqual(_metal_options(1004, **GROUP, reserve_round=True), GROUP | dict(reserve_round=True))
        for option in (DYNAMIC, GROUP):
            with self.assertRaises(ValueError):
                _metal_options(0, **option)
            for other in (dict(mixed_experts=FILE), dict(experimental_metal=True), dict(adaptive_metal=True)):
                with self.subTest(option=option, other=other), self.assertRaises(ValueError):
                    _metal_options(6000, **option, **other)

    def test_rejects_noncanonical_values_and_invalid_combinations(self):
        for bad in (True, False, 1.0, "1", None, -1, 9):
            with self.subTest(groups=bad), self.assertRaises(ValueError):
                _metal_options(6000, direct_groups=bad, packed_experts=FILE)
        for bad in (0, 1, "true", None):
            with self.subTest(dynamic=bad), self.assertRaises(ValueError):
                _metal_options(6000, dynamic_reserve=bad)
        for options in (dict(direct_groups=1), dict(GROUP, packed_experts=FILE.parent),
                        dict(GROUP, packed_experts=FILE.with_suffix(".missing")),
                        dict(COMBINED, reserve_round=True)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                _metal_options(6000, **options)

    def test_desktop_requires_canonical_startup_fields(self):
        request = dict(START, prompt="sample", limit=1)
        path, options = _settings(request | COMBINED)
        self.assertEqual(path, FILE.parent)
        self.assertEqual(options, COMBINED | dict(expert_cache_mib=6000, async_experts=False))
        for changes in (dict(direct_groups=0), dict(direct_groups=True), dict(direct_groups=1.0),
                        dict(direct_groups=9), dict(dynamic_reserve=False), dict(dynamic_reserve=1),
                        dict(packed_experts=FILE), dict(packed_experts="relative.ramopack"),
                        dict(reserve_round=True), dict(expert_cache_mib=1915)):
            with self.subTest(changes=changes):
                invalid = request | COMBINED | changes
                with self.assertRaises(ValueError):
                    _wire_metal_options(invalid)
                with self.assertRaises(ValueError):
                    _settings(invalid)


class GroupWorkerTests(unittest.TestCase):
    def setUp(self):
        self.backend = Mock()
        self.model = self.backend.return_value
        self.model.offloaded = 0
        module = patch.dict(sys.modules, {"ramo._mlx": SimpleNamespace(MLXBackend=self.backend)})
        module.start()
        self.addCleanup(module.stop)

    def worker(self, options, *commands):
        startup = dict(START, op="load", context=2048) | options
        source = b"".join(json.dumps(frame).encode() + b"\n" for frame in (startup, *commands))
        output = io.BytesIO()
        run(output, io.BytesIO(source))
        return list(map(json.loads, output.getvalue().splitlines()))

    @patch("ramo.model.subprocess.Popen")
    def test_local_model_frame_round_trips_into_worker(self, launch):
        for options in (DYNAMIC, GROUP, COMBINED, COMBINED | READS | NATIVE,
                        dict(NATIVE, hint_window=4096),
                        dict(NATIVE, readers=2, read_policy="projections"),
                        dict(COMBINED | READS | NATIVE, read_policy="adaptive", hint_window=8192)):
            self.backend.reset_mock()
            child = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(b'{"done":true}\n'))
            launch.return_value = child
            with LocalModel(**START, cpu=True, gpu=True, **options):
                frame = child.stdin.getvalue()
            self.assertNotIn(str(FILE), launch.call_args.args[0])
            expected = dict(options)
            asynchronous = expected.pop("async_experts", False)
            self.assertEqual(_wire_metal_options(json.loads(frame)), expected)
            channel = io.BytesIO()
            run(channel, io.BytesIO(frame))
            self.assertIs(json.loads(channel.getvalue())["done"], True)
            self.assertIs(self.backend.call_args.args[5], asynchronous)
            if "packed_experts" in expected:
                expected["packed_experts"] = FILE
            expected.setdefault("mapped_layers", 0)
            expected["native"] = expected.pop("native_metal", False)
            self.model.accelerate.assert_called_once_with(**expected)
            self.model.close.assert_called_once()

    def test_rejects_invalid_frames_before_loading_and_closes_on_setup_error(self):
        for invalid in (dict(direct_groups=1), dict(GROUP, direct_groups=0), dict(dynamic_reserve=False),
                        dict(NATIVE, readers=1), dict(NATIVE, split_min=1), dict(NATIVE, cost_aware=False),
                        dict(NATIVE, readers=3), dict(readers=2, native_metal=True),
                        dict(NATIVE, readers=2, read_policy="rows"), dict(NATIVE, read_policy="adaptive"),
                        dict(NATIVE, hint_window=0), dict(NATIVE, hint_window=2048.0), dict(hint_window=8192),
                        dict(COMBINED, reserve_round=True), dict(COMBINED, expert_cache_mib=1915)):
            self.assertIn("error", self.worker(invalid)[0])
        self.backend.assert_not_called()
        self.model.accelerate.side_effect = ValueError(str(FILE))
        reply, = self.worker(COMBINED)
        self.assertIn("error", reply)
        self.assertNotIn(str(FILE), reply["error"])
        self.backend.assert_called_once()
        self.model.close.assert_called_once()

    def test_worker_freezes_options_and_disallows_peer_operations(self):
        for options in (DYNAMIC, GROUP):
            for command in (dict(op="generate", dynamic_reserve=False), dict(op="generate", direct_groups=2),
                            dict(op="generate", readers=2), dict(op="generate", split_min=8),
                            dict(op="generate", cost_aware=True), dict(op="generate", read_policy="adaptive"),
                            dict(op="generate", hint_window=2048),
                            dict(op="attach"), dict(op="remote"), dict(op="stage"), dict(op="placement")):
                self.backend.reset_mock()
                request = dict(layer=0, layers=1, mode="remote", prompt=[1], limit=2) | command
                opened, denied = self.worker(options, request)
                self.assertIs(opened["done"], True)
                self.assertIn("error", denied)
                for method in (self.model.tokens, self.model.attach, self.model.remote,
                               self.model.stage, self.model.placement):
                    method.assert_not_called()
                self.model.close.assert_called_once()


class GroupCommandTests(unittest.TestCase):
    base = ["--model", "fixture", "--backend", "mlx", "--cpu", "--gpu", "--stream-experts"]
    cache = ["--expert-cache-mib", "6000"]
    groups = ["--direct-groups", "1", "--packed-experts", str(FILE)]
    reads = ["--readers", "4", "--split-min", "3", "--cost-aware"]

    def invoke(self, command, flags, expected):
        module = "ramo.server" if command == "serve" else "ramo.__main__"
        with (patch.object(sys, "argv", ["ramo", command] + self.base + flags),
              patch.dict(os.environ, RAMO_API_KEY=""),
              patch.object(Path, "read_text", return_value='{"model_type":"qwen3_moe"}'),
              patch(module + ".LocalModel") as factory, patch(module + ".Client") as client,
              patch("ramo.server.Runtime") as runtime, patch("builtins.input", return_value="sample") as prompt,
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as errors):
            model = factory.return_value.__enter__.return_value
            model.generate.return_value = SimpleNamespace(token_ids=(1,))
            model.load_ms = 1
            model.expert_cache_stats.return_value = {}
            if expected == 2:
                with self.assertRaises(SystemExit) as exc:
                    main()
                self.assertEqual(exc.exception.code, 2)
            else:
                self.assertEqual(main(), expected, errors.getvalue())
            client.assert_not_called()
            if expected:
                prompt.assert_not_called()
                factory.assert_not_called()
                runtime.assert_not_called()
                return
            factory.assert_called_once()
            return factory.call_args.kwargs

    def test_both_commands_only_forward_enabled_options(self):
        for command in ("generate", "serve"):
            for flags, options in ((["--direct-groups", "0"], {}), (["--dynamic-reserve"], DYNAMIC),
                                   (self.groups, GROUP), (self.groups + ["--dynamic-reserve", "--mapped-layers",
                                    "3", "--native-metal", "--prefill-guard"], COMBINED)):
                with self.subTest(command=command, flags=flags):
                    args = self.invoke(command, self.cache + flags, 0)
                    self.assertEqual({k: args[k] for k in COMBINED if k in args}, options)

    def test_read_flags_for_local_generation_and_serving(self):
        for command in ("generate", "serve"):
            flags = self.cache + ["--async-experts", "--native-metal"]
            args = self.invoke(command, flags + self.reads, 0)
            self.assertEqual({k: args[k] for k in READS}, READS)
            defaults = self.invoke(command, flags + ["--readers", "1", "--split-min", "1", "--read-policy", "rows"], 0)
            self.assertFalse(READS.keys() & defaults.keys())
            self.assertNotIn("read_policy", defaults)
            for policy in ("adaptive", "projections"):
                choice = ["--read-policy", policy]
                args = self.invoke(command, flags + self.reads + choice, 0)
                self.assertEqual(args["read_policy"], policy)
                self.invoke(command, flags + choice, 1)
            self.invoke(command, flags + self.reads + ["--read-policy", "projection"], 2)
            self.invoke(command, self.cache + ["--async-experts"] + self.reads, 1)
            self.invoke(command, self.cache + ["--native-metal"] + self.reads, 1)
            self.invoke(command, flags + ["--readers", "3"], 2)
            self.invoke(command, flags + ["--split-min", "9"], 2)

    def test_hint_window_flags_for_local_generation_and_serving(self):
        for command in ("generate", "serve"):
            flags = self.cache + ["--async-experts", "--native-metal"]
            for window in (0, 2048, 4096, 8192):
                args = self.invoke(command, flags + ["--hint-window", str(window)], 0)
                if window:
                    self.assertEqual(args["hint_window"], window)
                else:
                    self.assertNotIn("hint_window", args)
            for value in ("-1", "2", "4096.0", "8193"):
                self.invoke(command, flags + ["--hint-window", value], 2)
            for option in ("--native-metal", "--async-experts"):
                self.invoke(command, self.cache + [option, "--hint-window", "4096"], 1)

    def test_invalid_cli_and_serve_modes_fail_before_startup(self):
        for command in ("generate", "serve"):
            peer = (["--auto-stage", "1", "--share-activations", "--link", "test"] if command == "serve"
                    else ["--expert-layer", "0"]) + ["--share-weights"]
            for flags in (["--dynamic-reserve"], self.cache + ["--direct-groups", "1"],
                          self.cache + ["--dynamic-reserve", "--reserve-round"],
                          self.groups + ["--expert-cache-mib", "1003"], self.cache + self.groups + peer,
                          self.cache + ["--dynamic-reserve"] + peer):
                with self.subTest(command=command, flags=flags):
                    self.invoke(command, flags, 1)
            for value in ("-1", "9", "1.5"):
                self.invoke(command, self.cache + ["--direct-groups", value], 2)

    def test_http_cannot_change_worker_settings(self):
        for chat, data in ((False, dict(prompt="test")), (True, dict(messages=[dict(role="user", content="test")]))):
            for changes in (DYNAMIC, dict(dynamic_reserve=False), dict(direct_groups=1), dict(direct_groups=0),
                            dict(readers=4), dict(split_min=8), dict(cost_aware=True), dict(read_policy="adaptive"),
                            dict(hint_window=0), dict(hint_window=8192)):
                with self.assertRaises(ValueError):
                    _input(data | changes, chat, True)


if __name__ == "__main__":
    unittest.main()
