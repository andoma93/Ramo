"""Offline checks for long-task challenges and peer review receipts."""

import contextlib
import io
import json
import threading
import time
import unittest
from unittest.mock import patch

import coder_challenge as challenge
import native_coder as native


def answer(tokens=384):
    return dict(text="private answer", prompt_tokens=211, completion_tokens=tokens, finish="stop")


def trial(local_ms=1801, cluster_ms=1000):
    def groups(cluster):
        def task(group, tokens):
            remote = cluster and group == "validation"
            start = 10 if cluster or group == "regression" else 600
            ms = 100 if cluster and not remote else 0
            info = dict(review="kept" if ms else "skipped", draft_tokens=tokens, review_tokens=3 if ms else 0,
                        review_ms=ms) if cluster else {}
            return dict(answer(tokens), placement="remote" if remote else "local",
                        queue_ms=0, run_ms=400, arrival_ms=start, end_ms=start+400+ms, **info)
        return {key: [task(key, n) for n in (255, 256, 383, 384)] for key in challenge.SETS}
    return dict(local=(local_ms, groups(False)), cluster=(cluster_ms, groups(True)))


class ChallengeTests(unittest.TestCase):
    @patch.object(native.quality_trials, "check", return_value=("pass", True, 7))
    def test_strict_rate_and_quality(self, check):
        def score(timed, cycle=1, first="local"):
            return challenge.score_pair(cycle, first, timed, "image")
        self.assertFalse(score(trial(1800))["qualifies_80"])
        rows = [score(trial(), c, side) for c in range(1, 4) for side in challenge.SIDES]
        summary = challenge.summarize(rows)
        self.assertTrue(summary["stable_over_80_percent"])
        self.assertFalse(challenge.summarize(rows[:-1])["stable_over_80_percent"])
        self.assertEqual(summary["local"]["solved_at_least_256_tokens"], 36)
        self.assertEqual(summary["cluster"]["solved_at_least_384_tokens"], 12)
        self.assertEqual(summary["at_least_384_tokens"]["cluster"]["tasks"], 12)
        self.assertIsNone(summary["by_cluster_placement"])  # Peer review can replace a local draft.
        self.assertEqual(summary["by_group"]["regression"]["local"]["tasks"], 24)
        self.assertEqual(summary["cluster"]["review_tokens"], 72)
        self.assertEqual(summary["cluster"]["reviews_kept"], 24)
        self.assertEqual(summary["cluster"]["elapsed_ms"], 6000)
        self.assertEqual(rows[0]["concurrent_runs"], dict(local=4, cluster=8))
        check.return_value = ("incorrect", True, 6)
        zero = score(trial())
        self.assertTrue(zero["zero_baseline"])
        self.assertIsNone(zero["gain_percent"])
        self.assertFalse(zero["qualifies_80"])
        check.return_value = ("pass", True, 7)
        degraded = trial(local_ms=3000)
        degraded["cluster"][1]["validation"][1].update(finish="length", completion_tokens=512)
        rows[-1] = score(degraded, 3, "cluster")
        self.assertEqual(rows[-1]["cluster"]["truncated"], 1)
        self.assertTrue(rows[-1]["over_80_percent"])
        self.assertTrue(rows[-1]["regressions"])
        self.assertFalse(challenge.summarize(rows)["stable_over_80_percent"])

    @patch.object(native.quality_trials, "check", return_value=("pass", True, 7))
    def test_review_latency_cannot_inflate_overlap(self, _):
        data = trial()
        for row in data["cluster"][1]["validation"]:
            row.update(arrival_ms=420, end_ms=820)
        pair = challenge.score_pair(1, "local", data, "image")
        self.assertTrue(pair["timing_verified"])
        self.assertFalse(pair["mixed_in_flight"])
        self.assertFalse(pair["qualifies_80"])
        impossible = trial()
        impossible["cluster"][1]["regression"][0].update(review_ms=700)
        self.assertFalse(challenge.score_pair(1, "local", impossible, "image")["timing_verified"])
        data["cluster"][1]["regression"].pop()
        with self.assertRaises(native.TrialError):
            challenge.score_pair(1, "local", data, "image")

    @patch.object(native.quality_trials, "check", return_value=("pass", True, 7))
    def test_transfer_requires_all_twelve(self, check):
        data = trial()
        sets = dict(challenge.SETS, transfer=challenge.coder_transfer)
        with self.assertRaises(native.TrialError):
            challenge.score_pair(1, "local", data, "image", sets=sets)
        for _, groups in data.values():
            groups["transfer"] = [dict(x) for x in groups["validation"]]
        pair = challenge.score_pair(1, "local", data, "image", sets=sets)
        self.assertEqual(check.call_count, 24)
        summary = challenge.summarize([pair], sets=sets)
        self.assertEqual(summary["cluster"]["cases"], 84)
        self.assertEqual(summary["by_group"]["transfer"]["local"]["tasks"], 4)
        self.assertFalse(summary["stable_over_80_percent"])
        with self.assertRaises(native.TrialError):
            challenge.summarize([pair])
        with self.assertRaises(native.TrialError):
            challenge.summarize([challenge.score_pair(1, "local", trial(), "image")], sets=sets)
        pair["details"]["cluster"][-1] = pair["details"]["cluster"][-2]
        with self.assertRaises(native.TrialError):
            challenge.summarize([pair], sets=sets)

    @patch.object(native.http.client, "HTTPConnection")
    def test_strict_review_headers(self, connection):
        headers = {"X-Ramo-Placement": "local", "X-Ramo-Queue-Ms": "12", "X-Ramo-Run-Ms": "405",
                   "X-Ramo-Review": "revised", "X-Ramo-Draft-Tokens": "301",
                   "X-Ramo-Review-Ms": "201", "X-Ramo-Review-Tokens": "384"}
        client = connection.return_value
        response = client.getresponse.return_value
        response.status = 200
        response.headers.get_content_type.return_value = "text/event-stream"
        response.read.return_value = native.coder_trials.events(answer(), 1)
        response.getheader.side_effect = headers.get
        _, _, receipt = native.forward(1, False, "private", 512, review=True)
        self.assertEqual(receipt["review_ms"], 201)
        self.assertEqual(receipt["draft_tokens"], 301)
        self.assertEqual(client.request.call_args.args[3]["X-Ramo-Review"], "1")
        for field, value in (("Review", "invalid"), ("Review", "kept"), ("Review-Tokens", "0"),
                             ("Draft-Tokens", None), ("Review-Ms", "-5"), ("Placement", "remote")):
            with patch.dict(headers, {"X-Ramo-" + field: value}), self.assertRaises(native.TrialError):
                native.forward(1, False, "private", 512, review=True)
        with self.assertRaises(native.TrialError):
            native.forward(1, True, "private", 512, review=True)

    @patch.object(native.quality_trials, "check", return_value=("pass", True, 7))
    def test_full_wave_and_private_report(self, check):
        for extra, qwen35 in ((True, True), (False, False), (True, False)):
            with self.subTest(transfer=extra, qwen35=qwen35):
                check.reset_mock()
                self.run_wave(check, extra, qwen35)

    def run_wave(self, check, extra, qwen35):
        model = "worker-qwen3.5-9b-q4-k-m" if qwen35 else native.MODEL
        sent, output = [], io.StringIO()
        sets = dict(challenge.SETS, transfer=challenge.coder_transfer) if extra else challenge.SETS
        simultaneous = threading.Barrier(len(sets), timeout=5)

        def forward(port, local, prompt, cap, *, review=False, qwen35=False):
            sent.append((local, review, prompt, qwen35))
            row = answer()
            return row, row, dict(placement="local" if local else "remote", queue_ms=0, run_ms=1)

        def run(relay, prompts, **kwargs):
            simultaneous.wait()
            time.sleep(0.002)
            worker = native.parallel.worker_model(False, False, kwargs.get("qwen_coder"), kwargs.get("qwen35"))
            return dict(results=[relay.dispatch(dict(
                model=worker["modelID"], stream=True, max_tokens=512, stream_options={"include_usage": True},
                messages=[dict(role="system", content=native.parallel.Q4_INSTRUCTION), dict(role="user", content=p)]
            )) for p in prompts])

        with patch.object(native.quality_trials, "resolve_image", return_value=("fake", "")), \
                patch.object(native.Relay, "server", lambda relay: contextlib.nullcontext((relay, ""))), \
                patch.object(native, "forward", side_effect=forward), \
                patch.object(native.parallel, "run", side_effect=run), contextlib.redirect_stdout(output):
            args = ["--local-port", "1", "--cluster-port", "1", "--single-order", "--review", "--cluster-first"]
            challenge.main(args + (["--transfer"] if extra else []) + (["--qwen35"] if qwen35 else []))
        report = json.loads(output.getvalue())
        self.assertEqual(report["model"], model)
        prompts = [p for dataset in sets.values() for p in dataset.PROMPTS]
        self.assertEqual(len(set(prompts)), 12 if extra else 8)
        self.assertEqual(set(report["prompt_digests"]), set(sets))
        self.assertCountEqual(sent, [(local, not local, p, qwen35) for p in prompts for local in (True, False)])
        self.assertEqual(check.call_count, len(prompts) * 2)
        self.assertEqual(report["rows"][0]["first"], "cluster")
        self.assertEqual(report["summary"]["cluster"]["cases"], 7 * len(prompts))
        self.assertFalse(report["summary"]["stable_over_80_percent"])
        for sensitive in ("private answer", "Write one Python", "chatcmpl-"):
            self.assertNotIn(sensitive, output.getvalue())


if __name__ == "__main__":
    unittest.main()
