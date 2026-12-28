"""Offline tests of the measurement controller, calibration and paired scheduling."""

from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sdk"))
sys.path.insert(0, str(ROOT / "examples"))
import cluster_trial as controller
import parallel_banks as bench
from test_qualify_cluster import trials


COMMON = ["--model", "model", "--cpu", "--gpu", "--cache-mib", "4096"]
PEER = ["--agent", "agent", "--link", "test", "--fingerprint", "A" * 64,
        "--requester-fingerprint", "B" * 64, "--share-weights", "--share-activations"]
ROUTE = ["--require-transport", "usb"]


class ClusterTrialTests(unittest.TestCase):
    def setUp(self):
        # The synthetic calibration has its own SDK version, even in a source checkout.
        metadata = patch.object(bench, "version", return_value="1.0.0")
        metadata.start()
        self.addCleanup(metadata.stop)

    def test_controller_isolates_each_run_and_keeps_sharing_off_controls(self):
        flags = COMMON + ["--mode", "hybrid"] + PEER + ROUTE
        runs = trials("hybrid", timed=False)
        runs[0]["name"] = runs[3]["name"] = "grouped"
        children = [SimpleNamespace(returncode=0, stdout=json.dumps(r)) for r in runs]
        clock = Mock()
        clock.monotonic.side_effect = [0, 40, 40, 75, 75, 110, 110, 150]
        with (patch.object(controller.subprocess, "run", side_effect=children) as execute,
              patch.object(controller, "time", clock), redirect_stderr(io.StringIO())):
            document = controller.compare("grouped", flags)
        self.assertTrue(document["verdict"]["qualified"])
        self.assertTrue(document["verdict"]["faster_process"])
        self.assertEqual(execute.call_count, 4)
        for i, call in enumerate(execute.call_args_list):
            command = call.args[0]
            self.assertEqual(command[:3], [sys.executable, "-I", "-B"])
            self.assertEqual(Path(command[3]).name, "parallel_banks.py")
            if i in (0, 3):
                self.assertCountEqual(command[4:], COMMON + ["--mode", "grouped"])
            else:
                self.assertEqual(command[4:], flags)
            self.assertEqual(document["runs"][i]["process_s"], (40, 35, 35, 40)[i])
        self.assertNotIn("A" * 64, json.dumps(document))
        document["runs"][2]["process_s"] = 41
        self.assertEqual(bench.calibrated(document, 4096, "usb", "throughput"), "grouped")

    def test_controller_rejects_helpers_missing_route_failed_or_wrong_child(self):
        flags = COMMON + ["--mode", "hybrid"]
        with patch.object(controller, "measure") as measure, redirect_stderr(io.StringIO()):
            for args in (flags + ["--helper", "helper"], flags + PEER, COMMON + ["--mode", "local"]):
                with self.assertRaises(ValueError):
                    controller.compare("local", args)
            measure.assert_not_called()
            measure.side_effect = trials("independent")
            with self.assertRaisesRegex(ValueError, "Unexpected placement"):
                controller.compare("local", flags + PEER + ROUTE)
            self.assertEqual(measure.call_count, 2)
        with patch.object(controller.subprocess, "run", return_value=SimpleNamespace(returncode=1)):
            with self.assertRaisesRegex(ValueError, "Incomplete trial"):
                controller.measure(flags)

    def test_auto_recomputes_both_orders_and_latency(self):
        data = dict(runs=trials("independent"), verdict=dict(qualified=False))
        for goal in ("latency", "throughput"):
            self.assertEqual(bench.calibrated(data, 4096, "usb", goal), "independent")
        self.assertEqual(bench.calibrated(data, 5120, "usb", "throughput"), "local")
        self.assertEqual(bench.calibrated(data, 4096, "thunderbolt", "throughput"), "local")
        data["verdict"]["qualified"] = True
        data["runs"][2]["upload_s"] = 6
        self.assertEqual(bench.calibrated(data, 4096, "usb", "throughput"), "independent")
        self.assertEqual(bench.calibrated(data, 4096, "usb", "latency"), "local")
        data["runs"][2]["upload_s"] = 8
        self.assertEqual(bench.calibrated(data, 4096, "usb", "throughput"), "local")
        data["runs"][0]["name"] = data["runs"][3]["name"] = "grouped"
        self.assertEqual(bench.calibrated(data, 4096, "usb", "throughput"), "grouped")
        self.assertEqual(bench.calibrated(data, 4096, "usb", "latency"), "local")
        data["runs"][2]["released"] = False
        self.assertEqual(bench.calibrated(data, 4096, "usb", "throughput"), "local")

    def test_auto_requires_verified_timed_thunderbolt_and_explicit_consent(self):
        for timed in (False, True):
            data = dict(runs=trials("grouped_peer", timed=timed, transport="thunderbolt"))
            result = bench.calibrated(data, 4096, "thunderbolt", "throughput")
            self.assertEqual(result, "grouped_peer" if timed else "local")
        args = COMMON + ["--mode", "auto", "--calibration", "trial", "--require-transport", "thunderbolt"]
        with patch.object(Path, "read_text", return_value=json.dumps(data)), redirect_stderr(io.StringIO()):
            for missing in (PEER, PEER[:-1] + ["--timed-provider"]):
                with self.assertRaises(SystemExit):
                    bench.options(args + missing)
            self.assertEqual(bench.options(args + PEER + ["--timed-provider"]).mode, "grouped_peer")
        data["runs"][1]["route_evidence"]["verified"] = False
        self.assertEqual(bench.calibrated(data, 4096, "thunderbolt", "throughput"), "local")
        for bad in ({}, dict(runs=[]), dict(runs=[None] * 4)):
            self.assertEqual(bench.calibrated(bad, 4096, "usb", "throughput"), "local")


class PairTests(unittest.TestCase):
    def test_grouped_frame_planes_and_bounds(self):
        first = (1, b"a" * 4096 + b"b" * 8 + b"c" * 16, 4096)
        second = (1, b"d" * 4096 + b"e" * 8 + b"f" * 16, 4096)
        packed = b"a" * 4096 + b"d" * 4096 + b"b" * 8 + b"e" * 8 + b"c" * 16 + b"f" * 16
        self.assertEqual(bench.combine_frames([first, second]), (2, packed, 8192))
        for frames in ([first], [first, second, first], [first, (2, second[1], 4096)],
                       [first, (1, second[1][:-1], 4096)], [(1, first[1], 4095), second]):
            with self.assertRaises(ValueError):
                bench.combine_frames(frames)

    def test_grouped_dispatch_and_call_counts(self):
        for name, calls in (("grouped", 0), ("grouped_peer", 408), ("hybrid", 12)):
            forward = Mock(mode=name)
            bench.run_tasks(forward, [0, 1])
            forward.grouped.assert_called_once_with([0, 1])
            forward.begin.assert_not_called()
            self.assertEqual(bench.calls_for(name, 24), calls)

    def test_independent_overlaps_other_lane_and_rejects_unequal_lengths(self):
        forward = Mock(mode="independent")
        forward.begin.side_effect = lambda lane: "state" + lane
        forward.finish.side_effect = [False, False, True, True]
        bench.run_tasks(forward, ["a", "b"])
        self.assertEqual([tuple(c.args) for c in forward.method_calls],
                         [("a",), ("b",), ("b", "stateb"), ("a", "statea")] * 2)
        self.assertEqual(bench.calls_for("independent", 24), 396)
        forward.finish.side_effect = [True, False]
        with self.assertRaises(ValueError):
            bench.run_tasks(forward, ["a", "b"])

    def test_dual_and_interleaved_finish_order(self):
        for name, expected in (("dual", "abaabb"), ("interleaved", "ababab")):
            left = dict(a=3, b=3)
            order = []

            def finish(lane, value):
                self.assertEqual(value, left[lane])
                left[lane] -= 1
                order.append(lane)
                return left[lane] == 0

            forward = SimpleNamespace(mode=name, begin=left.__getitem__, finish=finish)
            bench.run_tasks(forward, ["a", "b"])
            self.assertEqual("".join(order), expected)


if __name__ == "__main__":
    unittest.main()
