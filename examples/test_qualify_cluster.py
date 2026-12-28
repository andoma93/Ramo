"""Offline gate checks with synthetic timings and the public Qwen3 schedules."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import qualify_cluster as q


def trial(name, index, *, transport="usb", timed=True):
    candidate = index in (1, 2)
    peer = name in q.CALLS
    times = [14, 15] if candidate else [18, 19]
    first = (100 if candidate else 200) + index
    decode = 800_000_000 if candidate else 900_000_000
    rows = [dict(case=r["case"], step=int(r["step"]), prompt_tokens=int(r["prompt_tokens"]),
                 tokens=32, token_sha256=r["token_sha256"], first_ms=first,
                 decode_ns=decode, elapsed_ms=first + decode / 1e6) for r in q.reference()]
    run = dict(name=name, kind="peer" if peer else "local", sdk="1.0.0", cache_mib=4096,
               released=True, results=rows, answers=24, tokens=768, set_seconds=times, wall_s=sum(times),
               aggregate_tps=768 / sum(times), median_tps=31e9 / decode, first_ms=first,
               calls=q.CALLS.get(name, 0), upload_s=0, exchange_ms=0, wait_ms=0, overlap_ms=0)
    if peer:
        run.update(upload_s=2, exchange_ms=1000, wait_ms=105, overlap_ms=900,
                   route_evidence=dict(transport=transport, selected=True, verified=True, active=True, ip=True))
        if timed:
            run.update(provider_ms=300, transport_ms=500, bridge_ms=200)
        half = {k: run[k] / 2 for k in ("exchange_ms", "wait_ms", "overlap_ms", "provider_ms", "transport_ms")
                if k in run}
        run["set_costs"] = [dict(half, calls=run["calls"] // 2) for _ in range(2)]
    return run


def trials(candidate="overlap", **options):
    return [trial(mode, i, **options) for i, mode in enumerate(("local", candidate, candidate, "local"))]


class QualificationTests(unittest.TestCase):
    def test_local_modes_and_physical_modes(self):
        for mode, calls in (("interleaved", 0), ("dual", 0), ("grouped", 0), ("serial", 792),
                            ("overlap", 792), ("prefill", 24), ("grouped_peer", 408), ("independent", 396)):
            with self.subTest(mode=mode):
                runs = trials(mode)
                self.assertEqual(runs[1]["calls"], calls)
                report = q.qualify(*runs, transport="usb" if calls else "unknown")
                self.assertTrue(report["qualified"] and report["latency_qualified"])
                self.assertTrue(report["faster_first_token"] and report["meets_target"])
                self.assertFalse(report["thunderbolt_qualified"])
                self.assertEqual(report["min_upload_mib_s"], 162 / 4 if calls else None)
                sets = report["orders"][0]["sets"]
                self.assertEqual(sets[0]["candidate"]["including_upload_tps"], 384 / (14 + bool(calls)))
                self.assertEqual(report["orders"][0]["candidate_startup_first_ms"], 2101 if calls else 101)

    def test_every_set_must_win_even_in_reverse_and_after_upload(self):
        for index in (1, 2):
            for seconds in ([17, 15], [14, 18], [14, 19]):
                runs = trials()
                runs[index].update(set_seconds=seconds, wall_s=sum(seconds), aggregate_tps=768 / sum(seconds))
                report = q.qualify(*runs, transport="usb")
                self.assertFalse(report["wins_both_orders"] or report["qualified"])
                self.assertEqual(report["min_upload_mib_s"], 162 if seconds[1] < 19 else None)

    def test_throughput_cannot_hide_a_slow_answer_or_slow_first_token(self):
        runs = trials()
        for row in runs[2]["results"]:
            row.update(first_ms=300, elapsed_ms=1100)
        runs[2]["first_ms"] = 300
        runs[2]["results"][-1].update(decode_ns=2_000_000_000, elapsed_ms=2300)
        report = q.qualify(*runs, transport="usb")
        self.assertTrue(report["qualified"])
        self.assertFalse(report["latency_qualified"] or report["meets_target"] or report["faster_first_token"])
        self.assertEqual(report["floor_tps"], 15.5)
        held = report["orders"][1]["sets"][1]["candidate"]
        self.assertEqual((held["target_hits"], held["slowest_reply_ms"]), (11, 2300))

    def test_overlap_limits_break_even_and_wait_caps_the_residual(self):
        runs = trials()
        result = q.qualify(*runs)["orders"][0]
        self.assertEqual(result["break_even"]["residual_ms_per_call"], 100 / 792)
        self.assertEqual(result["break_even"]["max_exposed_transport_ms_per_call"], 100 / 792)
        change = result["sets"][0]["break_even"]
        self.assertEqual(change["break_even_ms_per_call"], 4050 / 396)
        self.assertEqual(change["with_upload_break_even_ms_per_call"], 3050 / 396)
        costs = dict(runs[1], wait_ms=50)
        self.assertIsNone(q.break_even(30, 30.06, 2, costs)["break_even_ms_per_call"])
        runs[1].pop("set_costs")
        self.assertEqual(q.qualify(*runs)["orders"][0]["sets"][0]["break_even"], dict(min_upload_mib_s=40.5))

    def test_thunderbolt_requires_two_verified_routes_and_timings(self):
        runs = trials(transport="thunderbolt")
        self.assertTrue(q.qualify(*runs, transport="thunderbolt")["thunderbolt_qualified"])
        self.assertFalse(q.qualify(*runs)["qualified"])
        self.assertFalse(q.qualify(*trials(), transport="thunderbolt")["qualified"])
        untimed = trials(transport="thunderbolt", timed=False)
        self.assertFalse(q.qualify(*untimed, transport="thunderbolt")["qualified"])
        for index in (1, 2):
            for key in ("transport", "active", "selected", "ip", "verified"):
                runs = trials(transport="thunderbolt")
                runs[index]["route_evidence"].pop(key)
                self.assertFalse(q.qualify(*runs, transport="thunderbolt")["qualified"])

    def test_untimed_usb_and_helper_have_no_transport_estimate(self):
        runs = trials(timed=False)
        report = q.qualify(*runs, transport="usb")
        self.assertTrue(report["qualified"])
        self.assertFalse(report["timed_provider"] or report["thunderbolt_qualified"])
        self.assertIsNone(report["orders"][0]["break_even"]["max_exposed_transport_ms_per_call"])
        runs[1]["kind"] = runs[2]["kind"] = "helper"
        self.assertFalse(q.qualify(*runs, transport="usb")["qualified"])
        self.assertFalse(q.qualify(*runs)["qualified"])

    def test_incomplete_or_mismatched_trials(self):
        for edit in (dict(released=False), dict(sdk="0.0.1"), dict(cache_mib=5120), dict(active_mib=0),
                     dict(profiles=[{}]), dict(upload_s=0), dict(bank_bytes=0), dict(calls=396),
                     dict(aggregate_tps=1), dict(first_ms=float("nan")), dict(wall_s=float("inf")),
                     dict(overlap_ms=1001), dict(wait_ms=-1), dict(bridge_ms=201), dict(set_costs=[])):
            runs = trials()
            runs[2].update(edit)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                q.qualify(*runs)
        for key in ("case", "step", "tokens", "prompt_tokens", "token_sha256", "elapsed_ms", "decode_ns"):
            runs = trials()
            runs[2]["results"][-1][key] = "changed"
            with self.subTest(key=key), self.assertRaises(ValueError):
                q.qualify(*runs)
        a, b, c, d = trials()
        for values in ((a, b, b, d), (a, b, d, c), (a, b, trial("serial", 2), d)):
            with self.assertRaises(ValueError):
                q.qualify(*values)
        reused = dict(c, results=b["results"][:12] + c["results"][12:], first_ms=101.5)
        with self.assertRaisesRegex(ValueError, "independent runs"):
            q.qualify(a, b, reused, d)
        c["set_costs"][0]["exchange_ms"] += 1
        with self.assertRaises(ValueError):
            q.qualify(a, b, c, d)

    def test_saved_pipeline_and_cli(self):
        saved = q.RESULTS / "pipeline-usb4096-peer-overlap-m5.json"
        q.validate(json.loads(saved.read_text()), q.reference())
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()) as output:
            paths = [Path(directory) / f"{i}.json" for i in range(4)]
            for path, run in zip(paths, trials()):
                path.write_text(json.dumps(run))
            q.main([str(p) for p in paths] + ["--transport", "usb"])
            self.assertTrue(json.loads(output.getvalue())["qualified"])


if __name__ == "__main__":
    unittest.main()
