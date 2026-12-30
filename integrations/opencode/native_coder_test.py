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

import native_coder as n


def receipt(i):
    return dict(prompt_tokens=70+i, completion_tokens=40, finish="stop", text=f"private answer {i}")


def fake_run(port, prompts, **kwargs):
    def task(i):
        cap = next(x for x in n.CAPS if prompts == n.quality_trials.workload(x))
        data = dict(model=n.MODEL, stream=True, max_tokens=cap, stream_options={"include_usage": True},
                    messages=[dict(role="system", content=n.parallel.Q4_INSTRUCTION),
                              dict(role="user", content=prompts[i])])
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as conn:
            conn.request("POST", "/v1/chat/completions", json.dumps(data), {"Content-Type": "application/json"})
            res = conn.getresponse()
            if res.status != 200:
                raise ValueError("Fake bridge failure.")
            return n.parse_stream(res.read(), cap)
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(results=list(pool.map(task, range(4))))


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
            observed.append((local, cap, i, doc["messages"][0]["content"]))
            raw = n.coder_trials.events(receipt(i), i)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("X-Ramo-Placement", "local" if local or i < 2 else "remote")
            self.send_header("X-Ramo-Queue-Ms", "0")
            self.send_header("X-Ramo-Run-Ms", "1")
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

    def test_native_client_passes_through_all_three_budgets(self):
        requests, output = [], io.StringIO()
        with bridge(requests) as port, patch.object(n.quality_trials, "resolve_image", return_value=("fake", "")), \
                patch.object(n.parallel, "isolated", side_effect=lambda p, **kw: contextlib.nullcontext((p, ""))), \
                patch.object(n.parallel, "run", side_effect=fake_run), \
                patch.object(n.quality_trials, "check", return_value=("pass", True, 7)), \
                contextlib.redirect_stdout(output):
            n.main(["--local-port", str(port), "--cluster-port", str(port), "--single-order"])
        self.assertCountEqual(requests, [(local, cap, i, n.parallel.Q4_INSTRUCTION)
                                         for cap in n.CAPS for i in range(4) for local in ("1", None)])
        report = json.loads(output.getvalue())
        self.assertNotIn("private answer", output.getvalue())
        self.assertNotIn("Write one Python", output.getvalue())
        self.assertEqual(report["summary"]["local"]["tasks"], 12)
        self.assertEqual(report["summary"]["cluster"]["remote_completions"], 6)
        self.assertEqual(report["summary"]["identical_texts"], 12)
        self.assertEqual(report["rows"][0]["details"]["cluster"][0]["run_ms"], 1)
        self.assertFalse(report["summary"]["stable_over_60_percent"])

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

    @patch.object(n.quality_trials, "check", return_value=("pass", True, 7))
    def test_cannot_claim_unmatched_or_local_only_win(self, _):
        timed = sides()
        row = timed["cluster"][1][128][2]
        row["prompt_tokens"] += 1
        self.assertFalse(n.score_pair(1, "local", timed, n.CAPS, "fake")["qualifies"])
        row["prompt_tokens"] -= 1
        for rows in timed["cluster"][1].values():
            for reply in rows:
                reply["placement"] = "local"
        self.assertFalse(n.score_pair(1, "local", timed, n.CAPS, "fake")["qualifies"])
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
