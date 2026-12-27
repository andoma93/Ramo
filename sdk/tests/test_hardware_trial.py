"""Offline local hardware trial. No real agent, model, sysfs or GPU is touched."""

import ctypes
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import Generation, MIB, RamoError, hardware_trial as trial
from ramo._llama import _load_native


class OffloadTests(unittest.TestCase):
    def load(self, message, layers):
        callback = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)
        self.model = Mock()
        self.api = Mock(LLAMA_SPLIT_MODE_NONE=0, llama_log_callback=callback)
        self.api.llama_supports_gpu_offload.return_value = True

        def build(**kwargs):
            self.api.llama_log_set.call_args.args[0](1, message, None)
            return self.model

        self.api.Llama.side_effect = build
        return _load_native(self.api, Path("sample.gguf"), 512, layers, 1)

    def test_build_support_alone_does_not_prove_full_offload(self):
        for log in (b"No GPU", b"offloaded 0/12 layers to GPU", b"offloaded 3/12 layers to GPU",
                    b"offloaded 13/12 layers to GPU"):
            with self.subTest(log=log), self.assertRaises(ValueError):
                self.load(log, -1)
            self.model.close.assert_called_once()
            self.assertEqual(self.api.llama_log_set.call_count, 2)
        self.assertEqual(self.load(b"offloaded 12/12 layers to GPU", -1)[1], 12)
        self.assertEqual(self.load(b"offloaded 3/12 layers to GPU", 3)[1], 3)

    def test_no_gpu_support_never_loads_model(self):
        api = Mock()
        api.llama_supports_gpu_offload.return_value = False
        with self.assertRaises(ValueError):
            _load_native(api, Path("sample.gguf"), 512, -1, 1)
        api.Llama.assert_not_called()


class HardwareTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "sample.gguf"
        self.path.touch()
        self.drm = self.root / "drm"
        self.drm.mkdir()
        self.device = self.drm / "card0" / "device"
        self.device.mkdir(parents=True)
        (self.device / "vendor").write_text("0x1002\n")
        (self.device / "amdgpu").mkdir()
        try:
            (self.device / "driver").symlink_to("amdgpu", target_is_directory=True)
        except OSError:
            # An unprivileged Windows desktop may lack symlink permission.
            self.skipTest("Cannot build a synthetic driver link.")
        self.total = self.device / "mem_info_vram_total"
        self.used = self.device / "mem_info_vram_used"
        self.total.write_text(str(8 * 1024 * MIB))
        self.used.write_text(str(256 * MIB))
        self.client = Mock(hardware=dict(os="linux", arch="amd64", gpu="AMD"),
                           budget=dict(maximumMiB=2048, reserveMiB=512))
        self.client.opened = []
        self.generated = []
        self.closes = []
        self.gpu_count = {-1: 37, 8: 8, 0: 0}
        self.ids = lambda index, layer: (4, 8)
        self.argv = ["--model", str(self.path), "--cpu", "--gpu", "--threads", "1",
                     "--max-tokens", "2", "--jobs", "2", "--repetitions", "3"]
        for p in (patch.object(trial, "DRM", self.drm), patch.object(sys, "platform", "linux"),
                  patch.object(trial, "_single_file", side_effect=lambda p: p),
                  patch.object(trial, "_thermal_limits", return_value=None),
                  patch.object(trial, "Client"), patch.object(trial, "LocalModel", side_effect=self.factory)):
            p.start()
            self.addCleanup(p.stop)
        trial.Client.return_value.__enter__.return_value = self.client

    def factory(self, backend, path, **kwargs):
        self.assertEqual((backend, path), ("llama", self.path))
        layer = kwargs["gpu_layers"]
        self.assertIs(kwargs["cpu"], True)
        self.assertIs(kwargs["gpu"], bool(layer))
        self.assertEqual(kwargs["threads"], 1)
        self.client.opened.append(layer)
        test = self

        class Model:
            load_ms = 25
            offloaded_layers = test.gpu_count[layer]

            def __enter__(self):
                self.owner = threading.current_thread()
                return self

            def generate(self, prompt, *, max_tokens):
                test.assertIs(self.owner, threading.current_thread())
                test.assertEqual((prompt, max_tokens), (trial.PROMPT, 2))
                test.generated.append(layer)
                ids = test.ids(len(test.generated), layer)
                return Generation("same", ids, 4, 10, 4.0, {0: 100, -1: 50, 8: 75}[layer], None)

            def __exit__(self, *exc):
                test.assertIs(self.owner, threading.current_thread())
                test.closes.append(layer)

        return Model()

    def run_cli(self, status=0, extra=()):
        output = io.StringIO()
        with redirect_stdout(output):
            actual = trial.main(self.argv + list(extra))
        report = json.loads(output.getvalue())
        self.assertEqual(actual, status, report)
        self.assertNotIn(str(self.root), output.getvalue())
        if status:
            self.assertIsNone(report["ranking"])
        return report

    def test_missing_or_shortened_consent_never_opens_agent(self):
        for arguments in ([], ["--gpu"], ["--cpu"], ["--cpu", "--gp"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                trial.main(["--model", str(self.path)] + arguments)
        for option, value in (("--partial-layers", "0"), ("--threads", "0"), ("--jobs", "1"),
                              ("--repetitions", "2"), ("--max-tokens", "129"), ("--context", "2049")):
            self.run_cli(1, (option, value))
        trial.Client.assert_not_called()
        trial.LocalModel.assert_not_called()

    def test_success_and_optional_sensors(self):
        report = self.run_cli()
        self.assertEqual(report["ranking"], ["full", "partial", "cpu"])
        self.assertTrue(report["identical_ids"])
        self.assertEqual(report["token_ids"], [4, 8])
        self.assertEqual(report["resources"]["memory"], "discrete")
        self.assertEqual(report["resources"]["minimum_free_vram_mib"], 7936)
        self.assertEqual(report["resources"]["vram_reserve_mib"], 1024)
        self.assertEqual(self.client.opened, [0, -1, 8, -1, 0])
        self.assertCountEqual(self.client.opened, self.closes)
        for label, count in (("cpu", 0), ("full", 37), ("partial", 8)):
            entry = report["individual"][label]
            self.assertEqual(entry["offloaded_layers"], count)
            self.assertEqual(len(entry["samples"]), 3)
            self.assertEqual(entry["telemetry"], dict(temperature_c=None, power_w=None))
        self.assertTrue(report["independent"]["identical_ids"])
        self.assertEqual(len(report["independent"]["allocations"]), 6)
        self.client.select.assert_not_called()
        self.client.discover.assert_not_called()
        trial._thermal_limits.assert_not_called()

    def test_linux_telemetry_units_and_fallback(self):
        sensor = self.device / "hwmon" / "hwmon2"
        sensor.mkdir(parents=True)
        (sensor / "temp1_input").write_text("62500\n")
        (sensor / "power1_average").write_text("125500000\n")
        stats = self.run_cli()["individual"]["full"]["telemetry"]
        self.assertEqual(stats["temperature_c"]["median"], 62.5)
        self.assertEqual(stats["power_w"]["max"], 125.5)
        (sensor / "temp1_input").write_text("invalid")
        (sensor / "power1_average").unlink()
        (sensor / "power1_input").write_text("47000000")
        samples = trial.Samples(self.device)
        samples.read()
        self.assertIsNone(samples.report()["temperature_c"])
        self.assertEqual(samples.report()["power_w"]["median"], 47)

    def test_unified_host_budget_is_counted_once(self):
        self.client.hardware = dict(os="darwin", arch="arm64")
        self.client.budget["maximumMiB"] = 1024
        self.total.unlink()
        with patch.object(sys, "platform", "darwin"):
            result = self.run_cli()
        self.assertEqual(result["resources"]["memory"], "unified")
        self.assertIsNone(result["resources"]["vram_total_mib"])
        self.assertIsNone(result["resources"]["minimum_free_vram_mib"])
        self.assertEqual(trial._thermal_limits.call_count, 2)

    def test_missing_ambiguous_or_unsupported_device_never_opens_model(self):
        for entry in ("card1", "renderD128"):
            (self.drm / entry).mkdir()
            self.run_cli(1)
            (self.drm / entry).rmdir()
        (self.device / "vendor").write_text("0xFFFF")
        self.run_cli(1)
        self.device.parent.rename(self.drm / "missing")
        self.run_cli(1)
        with patch.object(sys, "platform", "win32"):
            self.run_cli(1)
        trial.LocalModel.assert_not_called()

    def test_unknown_overcommitted_or_insufficient_vram_fails_closed(self):
        for used in ("-1", "invalid", "0.5", str(8193 * MIB), str(7000 * MIB)):
            self.used.write_text(used)
            self.run_cli(1)
        self.used.unlink()
        self.run_cli(1)
        trial.LocalModel.assert_not_called()

    def test_live_host_budget_and_vram_loss_stop_work(self):
        self.client.budget["maximumMiB"] = 1023
        self.run_cli(1)
        trial.LocalModel.assert_not_called()
        self.client.budget["maximumMiB"] = 2048

        def reduce(index, layer):
            self.used.write_text(str(8000 * MIB))
            return (4, 8)

        self.ids = reduce
        self.run_cli(1)
        self.assertEqual(self.generated, [0])
        self.assertEqual(self.closes, [0])

    def test_batch_wait_only_polls_memory_and_never_relaxes_the_requirement(self):
        def pressure(index, layer):
            if layer == 8:
                self.client.budget["maximumMiB"] = 1023
            return (4, 8)

        self.ids = pressure
        for recover in (True, False):
            elapsed = 0
            self.client.budget["maximumMiB"] = 2048
            self.client.opened.clear()
            self.generated.clear()

            def wait(seconds):
                nonlocal elapsed
                self.assertEqual(self.client.opened, [0, -1, 8])
                self.assertEqual(len(self.generated), 12)
                elapsed += seconds
                self.assertLessEqual(elapsed, 15)
                if recover and elapsed >= 1.5:
                    self.client.budget["maximumMiB"] = 1024

            clock = SimpleNamespace(monotonic=lambda: elapsed, sleep=wait)
            with patch.object(trial, "time", clock):
                report = self.run_cli(0 if recover else 1)
            if recover:
                self.assertEqual(report["independent"]["headroom_wait_ms"], 1500)
                self.assertEqual(self.client.opened, [0, -1, 8, -1, 0])
            else:
                self.assertEqual(elapsed, 15)
                self.assertEqual(self.client.opened, [0, -1, 8])

    def test_runtime_layer_counts_checked_including_pool_reopen(self):
        for actual in (0, True, 8, 0.5):
            self.gpu_count[-1] = actual
            self.run_cli(1)
        self.gpu_count.update({-1: 37, 8: 7})
        self.run_cli(1)
        self.gpu_count[8] = 8

        def change(index, layer):
            if layer == 8:
                self.gpu_count[-1] = 35
            return (4, 8)

        self.ids = change
        self.run_cli(1)
        self.assertCountEqual(self.client.opened, self.closes)

    def test_empty_invalid_or_changed_ids_withhold_every_ranking(self):
        for index, wrong in ((1, ()), (2, (4, 8.0)), (5, (8, 4)), (10, (4, 9)), (21, (8, 4))):
            self.generated.clear()
            self.ids = lambda i, layer: wrong if i == index else (4, 8)
            failure = self.run_cli(1)
            self.assertIn("token IDs", failure["error"])
            self.assertCountEqual(self.client.opened, self.closes)


class ThermalTests(unittest.TestCase):
    def test_macos_reports_only_explicit_limits(self):
        with patch.object(subprocess, "run") as run:
            run.return_value = SimpleNamespace(stdout=b" CPU_Speed_Limit = 90\nCPU_Scheduler_Limit = 101\n")
            self.assertEqual(trial._thermal_limits(), {"CPU_Speed_Limit": 90})
            run.side_effect = subprocess.TimeoutExpired("pmset", 2)
            self.assertIsNone(trial._thermal_limits())


if __name__ == "__main__":
    unittest.main()
