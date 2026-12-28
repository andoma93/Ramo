"""Offline resource, permission and measured selection boundaries."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import BatchResult, Client, Generation, GenerationPool, LocalModel, ProtocolError, RamoError, Terms
from ramo._desktop import generate


def response(ids=(1, 2), elapsed=100.0):
    output = Generation("ok", ids, 1, 0.1, 20.0, elapsed, None)
    return BatchResult((output, output), ("a", "b"), elapsed)


class ResourceTests(unittest.TestCase):
    def test_quota_and_identity_modes(self):
        for size in (1, 1025, 8192, 65536):
            self.assertEqual(Terms(size).mib, size)
        for size in (True, 0, 65537, 1025.0):
            with self.assertRaises(ValueError):
                Terms(size)
        with patch("ramo.client.Pipe") as launch:
            with self.assertRaises(ValueError):
                Client(persistent=1)
            launch.assert_not_called()
            state = dict(fingerprint="a"*64, outgoings=[], callerPersistent=True, sdkComputer=True,
                         known=[], incoming=None, persistent=False, offer=False, supportsReconnect=True,
                         budget=dict(totalMiB=8192, availableMiB=6144, reserveMiB=1024, lowMiB=2048,
                                     recommendedMiB=3584, maximumMiB=5120))
            launch.return_value.exchange.side_effect = lambda q: dict(seq=q["seq"], screen=state)
            with Client(persistent=True) as client:
                launch.assert_called_once_with(None, persistent=True)
                self.assertEqual(client.budget["maximumMiB"], 5120)
                state["budget"]["maximumMiB"] = 6100
                with self.assertRaises(ProtocolError):
                    _ = client.budget
                state["callerPersistent"] = False
                with self.assertRaises(ProtocolError):
                    client.refresh()
            with self.assertRaises(ProtocolError):
                Client(persistent=True)

    def test_desktop_requires_confirmed_count(self):
        args = dict(backend="llama", path=str(Path(__file__).resolve()), prompt="hello", limit=1)
        with patch("ramo._desktop.load") as load:
            model = load.return_value
            model.encode.return_value = [1]
            model.tokens.return_value = [3]
            model.decode.return_value = "answer"
            model.peak_bytes.return_value = None
            for layers in (True, -1.0, 0, -2, 1, None):
                with self.assertRaises(ValueError):
                    generate(dict(args, gpu_layers=layers))
            with self.assertRaises(ValueError):
                generate(dict(args, backend="mlx", gpu_layers=-1))
            load.assert_not_called()
            model.offloaded = 0
            with self.assertRaises(ValueError):
                generate(dict(args, gpu_layers=-1))
            model.offloaded = 37
            self.assertEqual(generate(dict(args, gpu_layers=-1))["offloaded"], 37)
            self.assertEqual(load.call_args.kwargs, dict(gpu_layers=-1))
            self.assertEqual(model.close.call_count, 2)

    def test_no_implicit_gpu_or_cpu_fallback(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "tiny.gguf"
            path.touch()
            for options in (dict(gpu_layers=1), dict(gpu=True, gpu_layers=True), dict(gpu=True, gpu_layers=-2),
                            dict(threads=0), dict(threads=1.5), dict(threads=True)):
                with self.assertRaises(ValueError):
                    LocalModel("llama", path, cpu=True, **options)
            for count in (None, 0, True, 1.0, 65537, 1):
                line = json.dumps(dict(done=True, offloaded=count)).encode() + b"\n"
                child = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(line))
                with patch("ramo.model.subprocess.Popen", return_value=child):
                    model = LocalModel("llama", path, cpu=True, gpu=True, gpu_layers=-1)
                    if count is not True and type(count) is int and count == 1:
                        with model:
                            self.assertEqual(model.offloaded_layers, 1)
                    else:
                        with self.assertRaises(ProtocolError), model:
                            self.fail("unconfirmed GPU execution")
                    child.kill.assert_called_once()

    def test_comparison_gate_and_order(self):
        for durations, selection in (([90, 90, 90, 90, 100], "throughput"),
                                     ([90, 90, 90, 110, 110], "speed"), ([99] * 5, "speed")):
            pool = GenerationPool({"a": lambda: nullcontext(object())}, required_mib={"a": 1}, budget=lambda: 10)
            modes = []
            times = iter(durations)

            def run(prompts, max_tokens, goal):
                modes.append(goal)
                return response(elapsed=100 if goal == "speed" else next(times))

            with pool, patch.object(pool, "generate_batch", side_effect=run):
                result = pool.compare(["a", "b"], max_tokens=8, repetitions=5)
                self.assertEqual(modes[:4], ["speed", "throughput", "throughput", "speed"])
                self.assertEqual(result["selected"], selection)
                self.assertEqual(pool._choice[(2, 8)], selection)

    def test_comparison_rejects_output_drift(self):
        pool = GenerationPool({"a": lambda: nullcontext(object())}, required_mib={"a": 1}, budget=lambda: 10)
        with pool, patch.object(pool, "generate_batch", side_effect=[response(), response(ids=(1, 3))]):
            with self.assertRaises(RamoError):
                pool.compare(["a", "b"])
            self.assertIsNone(pool._choice)
            self.assertFalse(pool._workers)
