"""CLI consent, comparison and reporting with simulated local and peer workers."""

import contextlib
import io
import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import Declined, Generation, LeaseEnded, Terms
from ramo.__main__ import main


BASE = ["ramo", "generate", "--backend", "mlx", "--model", "fixture", "--cpu", "--gpu"]
SHARE = ["--expert-layer", "0", "--share-weights", "--manual", "test", "192.0.2.1", "1234"]
REMOTE = SHARE + ["--remote-compute", "--share-activations"]
ANSWER = Generation("answer", (3, 5), 1, 21, 100, 31, 1234)


class GenerateCLI(unittest.TestCase):
    def setUp(self):
        for name in ("Client", "LocalModel"):
            p = patch("ramo.__main__." + name)
            setattr(self, name, p.start())
            self.addCleanup(p.stop)
        self.model = self.LocalModel.return_value.__enter__.return_value
        self.model.generate.return_value = ANSWER
        self.model.load_ms = 25
        self.client = self.Client.return_value.__enter__.return_value
        self.client.links = []
        self.lease = self.client.request.return_value
        self.lease.status.return_value = {"used": 0}
        self.client.request.side_effect = self.request
        self.reduce = False
        for worker in (self.model.experts, self.model.remote_experts):
            storage = worker.return_value.__enter__.return_value
            storage.bytes_written = 1000
            storage.upload_ms = 25
            storage.bytes_read = 80
            storage.read_ms = 7
            storage.stats.return_value = dict(hits=1, misses=2)
            storage.sent_bytes = 40
            storage.received_bytes = 80
            storage.calls = 2
            storage.compute_ms = 14

    def request(self, target, terms, *, verify, accept):
        self.assertIs(target, self.client.manual.return_value)
        if not verify("a" * 64, "b" * 64):
            raise Declined("Comparison declined.")
        if self.reduce and not accept(terms, replace(terms, seconds=100)):
            raise Declined("Reduced offer declined.")
        self.lease.terms = terms
        return self.lease

    def run_cli(self, options, *answers, status=0):
        out, err = io.StringIO(), io.StringIO()
        with patch.object(sys, "argv", BASE + options), patch("builtins.input", side_effect=answers), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main()
        self.assertEqual(code, status, err.getvalue())
        self.error = err.getvalue()
        return [json.loads(line) for line in out.getvalue().splitlines() if line.startswith("{")]

    def test_incomplete_or_mixed_modes_fail_before_loading(self):
        for options in (
            ["--remote-compute"], ["--share-activations"],
            ["--remote-compute", "--share-activations"], ["--cache-mib", "1"],
            SHARE + ["--remote-compute"], SHARE + ["--share-activations"],
            SHARE + ["--cache-mib", "-1"], SHARE + ["--cache-mib", "513"],
            SHARE + ["--prefetch", "1"], SHARE + ["--cache-mib", "0", "--prefetch", "1"],
            SHARE + ["--cache-mib", "1", "--prefetch", "5"], SHARE + ["--prefetch", "-1"],
            REMOTE + ["--cache-mib", "1"], REMOTE + ["--prefetch", "1"],
            REMOTE + ["--mib", "383"], REMOTE + ["--mib", "65537"],
            ["--repetitions", "0"], ["--repetitions", "11"],
            ["--resident-layers", "1"], ["--stream-experts", "--resident-layers", "0"],
            ["--stream-experts", "--resident-layers", "256"],
            ["--stream-experts", "--resident-layers", "1", "--expert-layer", "1", "--share-weights"],
        ):
            with self.subTest(options=options):
                self.run_cli(options, status=1)
        self.LocalModel.assert_not_called()
        self.Client.assert_not_called()

    def test_streaming_resident_layer_count(self):
        for count in (1, 255):
            with self.subTest(count=count):
                self.run_cli(["--stream-experts", "--resident-layers", str(count)], "prompt")
                self.assertTrue(self.LocalModel.call_args.kwargs["stream"])
                self.assertEqual(self.LocalModel.call_args.kwargs["resident_layers"], count)
        self.Client.assert_not_called()

    def test_local_expert_cache_validates_before_prompt_or_loading(self):
        stream = ["--stream-experts"]
        cached = stream + ["--expert-cache-mib", "32"]
        for options in (
            ["--expert-cache-mib", "32"], stream + ["--async-experts"],
            stream + ["--expert-cache-mib", "0", "--async-experts"],
            stream + ["--expert-cache-mib", "-1"], stream + ["--expert-cache-mib", "31"],
            stream + ["--expert-cache-mib", "65537"], cached + ["--resident-layers", "1"],
            cached + ["--backend", "llama"], cached + SHARE, cached + REMOTE,
            cached + ["--cache-mib", "32"], cached + ["--prefetch", "1"],
            stream + ["--experimental-metal"], ["--experimental-metal", "--expert-cache-mib", "32"],
            cached + ["--experimental-metal"] + SHARE, cached + ["--experimental-metal"] + REMOTE,
            stream + ["--adaptive-metal"], ["--adaptive-metal", "--expert-cache-mib", "32"],
            cached + ["--adaptive-metal"] + SHARE, cached + ["--adaptive-metal"] + REMOTE,
        ):
            with self.subTest(options=options):
                self.run_cli(options, status=1)
        with patch.object(sys, "argv", BASE + stream + ["--expert-cache-mib", "32.5"]), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            main()
        self.assertEqual(exc.exception.code, 2)
        self.LocalModel.assert_not_called()
        self.Client.assert_not_called()

    def test_local_cache_is_opt_in(self):
        for options in ([], ["--expert-cache-mib", "0"], ["--stream-experts", "--resident-layers", "1"]):
            report, = self.run_cli(options, "prompt")
            self.assertNotIn("expert_cache", report)
            self.assertNotIn("expert_cache_mib", self.LocalModel.call_args.kwargs)
            self.assertNotIn("async_experts", self.LocalModel.call_args.kwargs)
        self.model.expert_cache_stats.assert_not_called()
        self.Client.assert_not_called()

    def test_metal_modes_are_local_startup_flags(self):
        cache = ["--stream-experts", "--expert-cache-mib", "32"]
        self.model.expert_cache_stats.return_value = dict(hits=1, misses=1)
        self.run_cli(cache, "prompt")
        self.assertNotIn("experimental_metal", self.LocalModel.call_args.kwargs)
        self.assertNotIn("adaptive_metal", self.LocalModel.call_args.kwargs)
        for flag, key in (("--experimental-metal", "experimental_metal"), ("--adaptive-metal", "adaptive_metal")):
            self.run_cli(cache + [flag, "--adaptive-cache"], "prompt")
            self.assertIs(self.LocalModel.call_args.kwargs[key], True)
            self.assertIs(self.LocalModel.call_args.kwargs["adaptive_cache"], True)
        self.Client.assert_not_called()

    def test_generate_startup_placement_and_sidecar(self):
        cache = ["--stream-experts", "--expert-cache-mib", "512"]
        path = str(Path(__file__).resolve())
        self.model.expert_cache_stats.return_value = dict(hits=1, misses=1)
        self.run_cli(cache + ["--mapped-layers", "1", "--native-metal"], "prompt")
        self.assertEqual(self.LocalModel.call_args.kwargs["mapped_layers"], 1)
        self.assertIs(self.LocalModel.call_args.kwargs["native_metal"], True)
        report, = self.run_cli(cache + ["--mixed-experts", path], "prompt")
        self.assertEqual(self.LocalModel.call_args.kwargs["mixed_experts"], path)
        self.assertNotIn(path, str(report))
        flags = ["--mapped-layers", "1", "--native-metal", "--reserve-round", "--prefill-guard",
                 "--packed-experts", path]
        report, = self.run_cli(cache + flags, "prompt")
        options = self.LocalModel.call_args.kwargs
        self.assertEqual(options["mapped_layers"], 1)
        for key in ("native_metal", "reserve_round", "prefill_guard"):
            self.assertIs(options[key], True)
        self.assertEqual(options["packed_experts"], path)
        self.assertNotIn(path, str(report))
        self.LocalModel.reset_mock()
        for invalid in (["--native-metal"], cache + ["--mapped-layers", "2"],
                        cache + ["--mixed-experts", path, "--mapped-layers", "1"],
                        cache + ["--native-metal", "--experimental-metal"],
                        cache + ["--adaptive-metal", "--mixed-experts", path],
                        ["--reserve-round"], ["--packed-experts", path], ["--prefill-guard"],
                        cache + ["--reserve-round", "--adaptive-metal"],
                        cache + ["--prefill-guard", "--experimental-metal"],
                        cache + ["--packed-experts", path, "--mixed-experts", path],
                        cache + ["--packed-experts", path] + REMOTE,
                        cache + ["--native-metal"] + REMOTE):
            self.run_cli(invalid, status=1)
        self.LocalModel.assert_not_called()
        self.Client.assert_not_called()

    def test_metal_modes_are_mutually_exclusive(self):
        opts = ["--stream-experts", "--expert-cache-mib", "32", "--adaptive-metal", "--experimental-metal"]
        with self.assertRaises(SystemExit) as exc:
            self.run_cli(opts)
        self.assertEqual(exc.exception.code, 2)
        self.LocalModel.assert_not_called()
        self.Client.assert_not_called()

    def test_streamed_local_cache_reports_cumulative_counters_per_run(self):
        for size, asynchronous in ((32, False), (65536, True)):
            with self.subTest(size=size):
                counters = [dict(hits=i, misses=4, peak_bytes=1024, overlap_batches=i if asynchronous else 0)
                            for i in (0, 3)]
                self.model.expert_cache_stats.side_effect = counters
                args = ["--stream-experts", "--expert-cache-mib", str(size), "--repetitions", "2"]
                reports = self.run_cli(args + (["--async-experts"] if asynchronous else []), "prompt")
                kwargs = self.LocalModel.call_args.kwargs
                self.assertTrue(kwargs["stream"])
                self.assertEqual(kwargs["expert_cache_mib"], size)
                self.assertIs(kwargs["async_experts"], asynchronous)
                self.assertEqual([r["expert_cache"] for r in reports], counters)
                self.assertEqual([r["repetition"] for r in reports], [1, 2])
                self.assertTrue(all("cache" not in r and "local" in r for r in reports))
        self.Client.assert_not_called()

    def test_shortened_permission_flags_are_rejected(self):
        with patch.object(sys, "argv", BASE + SHARE + ["--remote-compute", "--share-act"]), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            main()
        self.assertEqual(exc.exception.code, 2)
        self.LocalModel.assert_not_called()
        self.Client.assert_not_called()

    def test_every_remote_permission_must_be_explicit(self):
        for answers in (["no"], ["yes", "no"], ["yes", "yes", "no"]):
            with self.subTest(answers=answers):
                self.run_cli(REMOTE, "prompt", *answers, status=1)
        self.Client.assert_not_called()
        self.model.remote_experts.assert_not_called()

    def test_fingerprint_and_reduced_terms_can_cancel(self):
        self.run_cli(REMOTE, "prompt", "yes", "yes", "yes", "no", status=1)
        self.reduce = True
        self.run_cli(REMOTE, "prompt", "yes", "yes", "yes", "yes", "no", status=1)
        self.model.experts.assert_not_called()
        self.model.remote_experts.assert_not_called()

    def test_storage_defaults_and_release(self):
        local, peer = self.run_cli(SHARE, "prompt", "yes", "yes")
        self.assertEqual(self.lease.terms, Terms(384, 600))
        self.model.experts.assert_called_once_with(self.lease, layer=0, share_weights=True, cache_mib=0, prefetch=0)
        self.model.remote_experts.assert_not_called()
        self.assertTrue(peer["identical_ids"])
        self.assertEqual(local["local"], peer["peer_storage"])
        self.assertEqual(peer["cache"], dict(hits=1, misses=2))
        self.assertEqual((peer["uploaded_bytes"], peer["read_bytes"], peer["read_ms"]), (1000, 80, 7))
        self.lease.status.assert_called_once()

    def test_repeated_storage_keeps_cache_and_reports_each_run(self):
        storage = self.model.experts.return_value.__enter__.return_value
        storage.stats.side_effect = [dict(hits=1), dict(hits=3)]
        reports = self.run_cli(SHARE + ["--repetitions", "2", "--cache-mib", "512",
                                        "--prefetch", "4", "--stream-experts"], "prompt", "yes", "yes")
        self.assertEqual([r["repetition"] for r in reports], [1, 2, 1, 2])
        self.assertEqual([r["cache"]["hits"] for r in reports[2:]], [1, 3])
        self.assertTrue(self.LocalModel.call_args.kwargs["stream"])
        self.assertIsNone(self.LocalModel.call_args.kwargs["resident_layers"])
        self.model.experts.assert_called_once_with(self.lease, layer=0, share_weights=True, cache_mib=512, prefetch=4)
        self.assertEqual(self.model.generate.call_args_list, [call("prompt", max_tokens=32)] * 4)
        self.client.request.assert_called_once()

    def test_remote_grant_and_transfer_metrics(self):
        options = REMOTE + ["--mib", "512", "--stream-experts", "--resident-layers", "1"]
        local, peer = self.run_cli(options, "prompt", "yes", "yes", "yes", "yes")
        self.assertEqual(self.LocalModel.call_args.kwargs["resident_layers"], 1)
        self.assertEqual(self.lease.terms, Terms(512, 600, workload="qwen", model=True, cpu=True, gpu=True))
        self.model.remote_experts.assert_called_once_with(self.lease, layer=0, share_weights=True,
                                                          share_activations=True)
        self.model.experts.assert_not_called()
        self.assertTrue(peer["identical_ids"])
        self.assertEqual(local["local"], peer["remote_compute"])
        self.assertEqual((peer["uploaded_bytes"], peer["upload_ms"]), (1000, 25))
        self.assertEqual((peer["sent_bytes"], peer["received_bytes"]), (40, 80))
        self.assertEqual((peer["calls"], peer["compute_ms"]), (2, 14))
        self.assertNotIn("cache", peer)

    def test_no_upload_without_stable_nonempty_reference(self):
        self.model.generate.return_value = replace(ANSWER, token_ids=())
        self.run_cli(SHARE, "prompt", status=1)
        self.model.generate.side_effect = [ANSWER, replace(ANSWER, token_ids=(6,))]
        self.run_cli(SHARE + ["--repetitions", "2"], "prompt", status=1)
        self.Client.assert_not_called()

    def test_different_remote_output_stops_comparison(self):
        self.model.generate.side_effect = [ANSWER, replace(ANSWER, token_ids=(6,))]
        reports = self.run_cli(REMOTE, "prompt", "yes", "yes", "yes", "yes", status=1)
        self.assertEqual(len(reports), 1)
        self.assertIn("Comparison failed", self.error)
        self.model.remote_experts.return_value.__exit__.assert_called_once()
        self.Client.return_value.__exit__.assert_called_once()

    def test_revocation_stops_remaining_trials(self):
        self.model.generate.side_effect = [ANSWER, ANSWER, LeaseEnded("Revoked.")]
        reports = self.run_cli(SHARE + ["--repetitions", "2"], "prompt", "yes", "yes", status=1)
        self.assertEqual(len(reports), 2)
        self.assertEqual(self.model.generate.call_count, 3)
        self.model.experts.return_value.__exit__.assert_called_once()
        self.assertIn("Revoked", self.error)


if __name__ == "__main__":
    unittest.main()
