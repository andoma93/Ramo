"""Local startup options for packed groups and dynamic cache reservation."""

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
START = dict(backend="mlx", path=str(FILE.parent), stream=True, expert_cache_mib=6000)


class GroupOptionTests(unittest.TestCase):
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
        for options in (DYNAMIC, GROUP, COMBINED):
            self.backend.reset_mock()
            child = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(b'{"done":true}\n'))
            launch.return_value = child
            with LocalModel(**START, cpu=True, gpu=True, **options):
                frame = child.stdin.getvalue()
            self.assertNotIn(str(FILE), launch.call_args.args[0])
            self.assertEqual(_wire_metal_options(json.loads(frame)), options)
            channel = io.BytesIO()
            run(channel, io.BytesIO(frame))
            self.assertIs(json.loads(channel.getvalue())["done"], True)
            expected = dict(options)
            if "packed_experts" in expected:
                expected["packed_experts"] = FILE
            expected.setdefault("mapped_layers", 0)
            expected["native"] = expected.pop("native_metal", False)
            self.model.accelerate.assert_called_once_with(**expected)
            self.model.close.assert_called_once()

    def test_rejects_invalid_frames_before_loading_and_closes_on_setup_error(self):
        for invalid in (dict(direct_groups=1), dict(GROUP, direct_groups=0), dict(dynamic_reserve=False),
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
            for changes in (DYNAMIC, dict(dynamic_reserve=False), dict(direct_groups=1), dict(direct_groups=0)):
                with self.assertRaises(ValueError):
                    _input(data | changes, chat, True)


if __name__ == "__main__":
    unittest.main()
