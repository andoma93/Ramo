"""Offline checks for native Ramo trial receipts. No model or Docker needed."""

from concurrent.futures import ThreadPoolExecutor
import contextlib
import http.client
import http.server
import io
import json
import threading
import unittest
from unittest.mock import patch

import coder_challenge as challenge
import native_coder as n


def receipt(i):
    return dict(prompt_tokens=70+i, completion_tokens=40, finish="stop", text=f"private answer {i}")


def fake_run(port, prompts, **kwargs):
    model = n.parallel.worker_model(False, False, kwargs.get("qwen_coder"), kwargs.get("qwen35"))["modelID"]
    cap = kwargs.get("shared_cap") or next(x for x in n.CAPS if prompts == n.quality_trials.workload(x))
    group = str(id(prompts))

    def task(i):
        data = dict(model=model, stream=True, max_tokens=cap, stream_options={"include_usage": True},
                    messages=[dict(role="system", content=n.parallel.Q4_INSTRUCTION),
                              dict(role="user", content=prompts[i])])
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as conn:
            conn.request("POST", "/v1/chat/completions", json.dumps(data), {"Content-Type": "application/json"})
            res = conn.getresponse()
            if res.status != 200:
                raise ValueError("Fake bridge failure.")
            return dict(n.parse_stream(res.read(), cap, model=model), session_id=f"ses_{group}child{i}")
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(parent_id=f"ses_{group}", results=list(pool.map(task, range(4))))


@contextlib.contextmanager
def bridge(observed):
    class Service(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            doc = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            local = self.headers.get("X-Ramo-Local-Only")
            cap = doc["max_tokens"]
            i = n.quality_trials.workload(cap).index(doc["messages"][1]["content"])
            observed.append((local, cap, i, doc["messages"][0]["content"], doc["model"]))
            raw = n.coder_trials.events(receipt(i), i).replace(n.MODEL.encode(), doc["model"].encode())
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("X-Ramo-Placement", "local" if local or i < 2 else "remote")
            self.send_header("X-Ramo-Queue-Ms", "0")
            self.send_header("X-Ramo-Run-Ms", "1")
            self.send_header("X-Ramo-Estimate-Ms", "2")
            self.end_headers()
            self.wfile.write(raw)

    class Server(http.server.ThreadingHTTPServer):
        request_queue_size = 32
    with Server(("127.0.0.1", 0), Service) as server:
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        try:
            yield server.server_port
        finally:
            server.shutdown()


def sides(local=1800, cluster=1000):
    def rows(peer):
        return {cap: [dict(receipt(i), placement="remote" if peer and i < 2 else "local", arrival_ms=i+cap, queue_ms=0, run_ms=20,
                          end_ms=20+i+cap)
                      for i in range(4)] for cap in n.CAPS}
    return dict(local=(local, rows(False)), cluster=(cluster, rows(True)))


class NativeTests(unittest.TestCase):
    def test_strict_stream(self):
        raw = n.coder_trials.events(receipt(1), 1)
        for size in (1536, 1537):
            long_row = dict(receipt(1), prompt_tokens=size)
            event = n.coder_trials.events(long_row, 1)
            if size == 1536:
                self.assertEqual(n.parse_stream(event, 128), long_row)
            else:
                with self.assertRaises(n.TrialError):
                    n.parse_stream(event, 128)
        self.assertEqual(n.parse_stream(b": preparing\n\n"+raw, 128), receipt(1))
        for bad in (raw[:-12], raw+raw, raw.replace(n.MODEL.encode(), b"other"),
                    raw.replace(b'"content"', b'"tool_calls"'), raw.replace(b'"stop"', b'"other"'),
                    raw.replace(b'"stop"', b'"length"'),
                    raw.replace(b'"total_tokens": 111', b'"total_tokens": 3')):
            with self.assertRaises((ValueError, n.TrialError)):
                n.parse_stream(bad, 128)
        with self.assertRaises(n.TrialError):
            n.parse_stream(raw, 39)

    def test_qwen35_rejects_mismatched_stream_and_model_metadata(self):
        model = "worker-qwen3.5-9b-q4-k-m"
        raw = n.coder_trials.events(receipt(0), 0)
        with self.assertRaises(n.TrialError):
            n.parse_stream(raw, 128, model=model)
        with self.assertRaises(n.TrialError):
            n.parse_stream(raw.replace(n.MODEL.encode(), model.encode()), 128)
        tasks = n.quality_trials.workload(128)
        metadata = [n.parallel.Q4_INSTRUCTION,
                    f"You are powered by the model named {model}. The exact model ID is ramo/{model}",
                    "Here is some useful information about the environment you are running in:", "<env>",
                    "  Working directory: a", "  Workspace root folder: b", "  Is directory a git repo: no",
                    "  Platform: test", "  Today's date: today", "</env>"]
        doc = dict(model=model, stream=True, max_tokens=128, stream_options={"include_usage": True},
                   messages=[dict(role="system", content="\n".join(metadata)), dict(role="user", content=tasks[0])])
        self.assertEqual(n.coder_trials.task_id(doc, tasks, 128, model=model), 0)
        with self.assertRaises(ValueError):
            n.coder_trials.task_id(doc, tasks, 128)
        doc["messages"][0]["content"] = doc["messages"][0]["content"].replace(model, n.MODEL)
        with self.assertRaises(ValueError):
            n.coder_trials.task_id(doc, tasks, 128, model=model)

    def test_warmup_uses_selected_model(self):
        for selected in (True, False):
            with patch.object(n, "forward", return_value=(None, None, {"placement": "local"})) as forward:
                n.warmup(1, True, qwen35=selected)
            self.assertEqual(forward.call_count, 6)
            for request in forward.call_args_list:
                self.assertEqual(request.kwargs, {"qwen35": selected})

    def test_shared_server_routes_three_concurrent_child_groups(self):
        for cli, flags, expected_caps in [(n, [], n.CAPS), (challenge, ["--qwen35", "--transfer"], (512,) * 3)]:
            model = n.coder_model(cli is challenge)
            observed, output = [], io.StringIO()
            simultaneous = threading.Barrier(12, timeout=4)

            def forward(port, local, prompt, cap, **kwargs):
                observed.append((local, cap, prompt, n.coder_model(kwargs.get("qwen35"))))
                index = simultaneous.wait()
                row = receipt(index)
                raw = n.coder_trials.events(row, index).replace(n.MODEL.encode(), model.encode())
                return raw, row, dict(placement="local" if local else "remote", queue_ms=0, run_ms=1)

            def isolated(port, **kwargs):
                return contextlib.nullcontext((port, ""))

            with self.subTest(model=model), \
                    patch.object(n.quality_trials, "resolve_image", return_value=("fake", "")), \
                    patch.object(n.parallel, "isolated", side_effect=isolated) as launch, \
                    patch.object(n.parallel, "run", side_effect=fake_run), \
                    patch.object(n, "forward", side_effect=forward), \
                    patch.object(n.quality_trials, "check", return_value=("pass", True, 7)), \
                    contextlib.redirect_stdout(output):
                cli.main(["--shared-server", "--local-port", "1", "--cluster-port", "1", "--single-order", *flags])
            report = json.loads(output.getvalue())
            self.assertTrue(report["shared_server"])
            self.assertEqual(report["model"], model)
            self.assertEqual(launch.call_count, 2)
            self.assertTrue(all(call.kwargs["shared"] for call in launch.call_args_list))
            for local, side in ((True, "local"), (False, "cluster")):
                rows = [(cap, p, m) for home, cap, p, m in observed if home == local]
                self.assertEqual(len(set(rows)), 12)
                self.assertCountEqual([cap for cap, _, m in rows if m == model], list(expected_caps) * 4)
                self.assertEqual(report["summary"][side]["cases"], 84)
            self.assertNotIn("ses_", output.getvalue())
            self.assertNotIn("private answer", output.getvalue())

    def test_shared_server_rejects_ambiguous_routes_and_reused_sessions(self):
        same = n.Relay(1, True, 512)
        with patch.object(n.parallel, "isolated") as launch:
            for other in (n.Relay(1, True, 512), n.Relay(1, False, 256), n.Relay(1, True, 128, qwen35=True)):
                with self.assertRaises(n.TrialError):
                    n.measure_wave({"first": same, "other": other}, shared=True)
            launch.assert_not_called()
        repeated = dict(parent_id="ses_parent", results=[dict(session_id=f"ses_child{i}") for i in range(4)])
        with patch.object(n.parallel, "isolated", return_value=contextlib.nullcontext((1, ""))), \
                patch.object(n.parallel, "run", return_value=repeated), \
                self.assertRaisesRegex(n.TrialError, "distinct"):
            n.measure(1, True, n.CAPS, shared=True)

    def test_native_client_passes_through_all_three_budgets(self):
        for flag, model in [(["--qwen35"], "worker-qwen3.5-9b-q4-k-m"), ([], n.MODEL)]:
            with self.subTest(model=model):
                self.run_budgets(flag, model)

    def run_budgets(self, flag, model):
        requests, output = [], io.StringIO()
        with bridge(requests) as port, patch.object(n.quality_trials, "resolve_image", return_value=("fake", "")), \
                patch.object(n.parallel, "isolated", side_effect=lambda p, **kw: contextlib.nullcontext((p, ""))), \
                patch.object(n.parallel, "run", side_effect=fake_run), \
                patch.object(n.quality_trials, "check", return_value=("pass", True, 7)), \
                contextlib.redirect_stdout(output):
            n.main(["--local-port", str(port), "--cluster-port", str(port), "--single-order", *flag])
        self.assertCountEqual(requests, [(local, cap, i, n.parallel.Q4_INSTRUCTION, model)
                                         for cap in n.CAPS for i in range(4) for local in ("1", None)])
        report = json.loads(output.getvalue())
        self.assertEqual(report["model"], model)
        self.assertNotIn("private answer", output.getvalue())
        self.assertNotIn("Write one Python", output.getvalue())
        self.assertEqual(report["summary"]["local"]["tasks"], 12)
        self.assertEqual(report["summary"]["cluster"]["remote_completions"], 6)
        self.assertEqual(report["summary"]["identical_texts"], 12)
        self.assertEqual(report["rows"][0]["details"]["cluster"][0]["run_ms"], 1)
        self.assertEqual(report["rows"][0]["details"]["cluster"][0]["estimate_ms"], 2)
        self.assertFalse(report["summary"]["stable_over_60_percent"])
        self.assertFalse(report["summary"]["stable_over_80_percent"])

    @patch.object(n.quality_trials, "check", return_value=("pass", True, 7))
    def test_exact_threshold_and_both_orders(self, _):
        def score(timed, cycle=1, first="local"):
            return n.score_pair(cycle, first, timed, n.CAPS, "fake")
        exact = score(sides(1600))
        self.assertEqual(exact["gain_percent"], 60)
        self.assertFalse(exact["qualifies"])
        rows = [score(sides(), i, first) for i in range(3) for first in ("cluster", "local")]
        self.assertFalse(n.summarize(rows[:-1], n.CAPS)["stable_over_60_percent"])
        summary = n.summarize(rows, n.CAPS)
        self.assertTrue(summary["stable_over_60_percent"])
        self.assertEqual(summary["gain_percent"], 80)
        self.assertFalse(summary["over_80_percent"])
        self.assertFalse(summary["stable_over_80_percent"])
        self.assertEqual(summary["cluster"]["elapsed_ms"], 6000)
        self.assertEqual(summary["cluster"]["solved_per_minute"], 720)
        self.assertEqual(summary["by_budget"][512]["local"]["solved"], 24)
        self.assertEqual(summary["cluster"]["solved_at_least_128_tokens"], 0)
        timed = sides(2100)
        timed["cluster"][1][512][0].update(finish="length", completion_tokens=512)
        rows[-1] = score(timed, 2)
        self.assertTrue(rows[-1]["over_60_percent"])
        self.assertEqual(rows[-1]["regressions"], ["replay"])
        self.assertFalse(n.summarize(rows, n.CAPS)["stable_over_60_percent"])

    def test_strict_rate_uses_solved_counts_before_rounding(self):
        def rates(solved, elapsed):
            return n.rates(dict(solved=solved, elapsed_ms=elapsed),
                           dict(solved=9, elapsed_ms=6_000_000))
        for delta in (-1, 0, 1):
            result = rates(5, 6_000_000 + delta)
            self.assertEqual(result["gain_percent"], 80)
            self.assertEqual(result["over_80_percent"], delta > 0)
        self.assertIsNone(rates(0, 6_000_000)["gain_percent"])
        self.assertFalse(rates(0, 6_000_000)["over_80_percent"])

    @patch.object(n.quality_trials, "check", return_value=("pass", True, 7))
    def test_eighty_requires_every_mixed_pair_in_both_orders(self, _):
        def series(caps):
            return [n.score_pair(i, first, sides(2100), caps, "fake")
                    for i in range(1, 4) for first in ("cluster", "local")]
        rows = series(n.CAPS)
        self.assertTrue(n.summarize(rows, n.CAPS)["stable_over_80_percent"])
        self.assertFalse(n.summarize(rows[:-1], n.CAPS)["stable_over_80_percent"])
        self.assertFalse(n.summarize(rows[:-1] + [rows[-2]], n.CAPS)["stable_over_80_percent"])
        single = series((512,))
        self.assertTrue(n.summarize(single, (512,))["stable_over_60_percent"])
        self.assertFalse(n.summarize(single, (512,))["stable_over_80_percent"])
        # A good pool can hide one pair at exactly 80% or a quality loss.
        bad = sides(2100)
        bad["cluster"][1][512][0].update(finish="length", completion_tokens=512)
        for timed in (sides(1800), bad):
            rows[-1] = n.score_pair(3, "local", timed, n.CAPS, "fake")
            self.assertFalse(rows[-1]["qualifies_80"])
            summary = n.summarize(rows, n.CAPS)
            self.assertTrue(summary["over_80_percent"])
            self.assertFalse(summary["stable_over_80_percent"])

    @patch.object(n.quality_trials, "check", return_value=("pass", True, 7))
    def test_long_solutions_use_actual_tokens(self, _):
        timed = sides(2100)
        for _, groups in timed.values():
            for row, tokens in zip(groups[512], (383, 384, 490, 512)):
                row.update(completion_tokens=tokens, finish="length" if tokens == 512 else "stop")
        pair = n.score_pair(1, "local", timed, n.CAPS, "fake")
        summary = n.summarize([pair], n.CAPS)
        for side in ("local", "cluster"):
            self.assertEqual(summary[side]["solved_at_least_384_tokens"], 2)
            self.assertEqual(summary["by_budget"][512][side]["solved_at_least_384_tokens"], 2)
            self.assertEqual(summary["by_budget"][256][side]["solved_at_least_384_tokens"], 0)
            self.assertEqual(summary["at_least_384_tokens"][side],
                             dict(tasks=3, solved=2, passed=14, cases=21, truncated=1))

    @patch.object(n.quality_trials, "check", return_value=("pass", True, 7))
    def test_quality_and_estimates_follow_original_placement(self, _):
        timed = sides()
        tasks = timed["cluster"][1][512]
        tasks[0].update(estimate_ms=15, finish="length", completion_tokens=512)
        tasks[1].update(estimate_ms=23)
        tasks[2].update(estimate_ms=0, finish="length", completion_tokens=512)
        tasks[3].update(estimate_ms=True)
        pair = n.score_pair(1, "local", timed, n.CAPS, "fake")
        summary = n.summarize([pair], n.CAPS)
        placements = summary["by_cluster_placement"]
        self.assertEqual(summary["at_least_384_tokens"]["local"]["tasks"], 0)
        for place in ("local", "remote"):
            p = placements[place]
            self.assertEqual((p["tasks"], p["regressions"], p["solved_delta"], p["checks_delta"]), (6, 1, -1, -7))
            self.assertEqual(p["at_least_384_tokens"], dict(tasks=1, solved=0, passed=0, cases=7, truncated=1))
            self.assertEqual((p["median_queue_ms"], p["median_run_ms"]), (0, 20))
        self.assertEqual(placements["remote"]["estimates"], 2)
        self.assertEqual(placements["remote"]["median_run_minus_estimate_ms"], 1)
        self.assertEqual(placements["remote"]["median_absolute_error_ms"], 4)
        self.assertEqual(placements["local"]["estimates"], 0)
        self.assertIsNone(placements["local"]["median_absolute_error_ms"])
        self.assertIsNone(placements["local"]["median_run_minus_estimate_ms"])
        pair["details"]["cluster"][0]["task"] = "different"
        self.assertIsNone(n.summarize([pair], n.CAPS)["by_cluster_placement"])

    @patch.object(n.quality_trials, "check", return_value=("pass", True, 7))
    def test_finish_gap_keeps_direction_and_requires_every_timing(self, _):
        timed = sides(2100)
        a = n.score_pair(1, "local", timed, n.CAPS, "fake")
        self.assertEqual(a["last_local_minus_remote_ms"], 2)
        timed["cluster"][1][512][0].update(run_ms=27, end_ms=539)
        b = n.score_pair(1, "cluster", timed, n.CAPS, "fake")
        self.assertEqual(b["last_local_minus_remote_ms"], -4)
        self.assertEqual(n.summarize([a, b], n.CAPS)["median_finish_gap_ms"], 3)
        placements = n.summarize([a, b], n.CAPS)["by_cluster_placement"]
        for key, gap in (("local", 2), ("remote", 4)):
            self.assertEqual(placements[key]["finished_last"], 1)
            self.assertEqual(placements[key]["median_late_by_ms"], gap)
        timed["cluster"][1][512][0].update(run_ms=90)
        c = n.score_pair(2, "cluster", timed, n.CAPS, "fake")
        self.assertIsNone(c["last_local_minus_remote_ms"])
        self.assertIsNone(n.summarize([a, b, c], n.CAPS)["median_finish_gap_ms"])
        self.assertIsNone(n.summarize([a, b, c], n.CAPS)["by_cluster_placement"])

    @patch.object(n.quality_trials, "check", return_value=("pass", True, 7))
    def test_eighty_rejects_impossible_timings_even_with_valid_overlaps(self, _):
        for side in ("local", "cluster"):
            for invalid in (dict(run_ms=10_000), dict(queue_ms=-1), dict(run_ms=True),
                            dict(end_ms=3000), dict(arrival_ms=-1), dict(queue_ms=None)):
                timed = sides(2100)
                timed[side][1][128][0].update(invalid)
                pair = n.score_pair(1, "local", timed, n.CAPS, "fake")
                self.assertTrue(pair["mixed_in_flight"])
                self.assertTrue(pair["over_80_percent"])
                self.assertFalse(pair["timing_verified"])
                self.assertFalse(pair["qualifies_80"])

    @patch.object(n.quality_trials, "check", return_value=("pass", True, 7))
    def test_eighty_rejects_serial_control_or_nonoverlapping_peer(self, _):
        for side in ("local", "cluster"):
            timed = sides(2100)
            for group in timed[side][1].values():
                for i, task in enumerate(group):
                    delay = 22 * i if side == "local" else 22 * (task["placement"] == "remote")
                    task["arrival_ms"] += delay
                    task["end_ms"] += delay
            pair = n.score_pair(1, "local", timed, n.CAPS, "fake")
            self.assertTrue(pair["timing_verified"])
            self.assertTrue(pair["over_80_percent"])
            self.assertEqual(pair["concurrent_runs"]["local"], 1 if side == "local" else 4)
            self.assertEqual(pair["mixed_in_flight"], side == "local")
            self.assertFalse(pair["qualifies_80"])

    @patch.object(n.quality_trials, "check", return_value=("pass", True, 7))
    def test_cannot_claim_unmatched_or_local_only_win(self, _):
        timed = sides(2100)
        row = timed["cluster"][1][128][2]
        row["prompt_tokens"] += 1
        pair = n.score_pair(1, "local", timed, n.CAPS, "fake")
        self.assertFalse(pair["qualifies"])
        self.assertFalse(pair["qualifies_80"])
        row["prompt_tokens"] -= 1
        for rows in timed["cluster"][1].values():
            for reply in rows:
                reply["placement"] = "local"
        pair = n.score_pair(1, "local", timed, n.CAPS, "fake")
        self.assertFalse(pair["qualifies"])
        self.assertFalse(pair["qualifies_80"])
        timed["local"][1][128][0]["placement"] = "remote"
        with self.assertRaises(n.TrialError):
            n.score_pair(1, "local", timed, n.CAPS, "fake")

    @patch.object(n.quality_trials, "check", return_value=("pass", True, 7))
    def test_missing_timing_cannot_prove_concurrency(self, _):
        for side, field in (("local", "run_ms"), ("cluster", "queue_ms")):
            timed = sides()
            for group in timed[side][1].values():
                for reply in group:
                    del reply[field]
            row = n.score_pair(1, "local", timed, n.CAPS, "fake")
            self.assertTrue(row["over_60_percent"])
            self.assertEqual(row["concurrent_runs"][side], 0)
            self.assertFalse(row["qualifies"])

    def test_receipt_must_match_opencode(self):
        relay = n.Relay(1, True, 128)
        relay.receipts = {i: (receipt(i), 5, 6, dict(placement="local")) for i in range(4)}
        for rows in ([receipt(1)] * 4, [receipt(i) for i in range(3)]):
            with self.assertRaises(n.TrialError):
                relay.validate(1, rows)


if __name__ == "__main__":
    unittest.main()
