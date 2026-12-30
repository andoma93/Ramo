"""Offline checks for Qwen Coder's limited OpenCode bridge and paired trials."""

from concurrent.futures import ThreadPoolExecutor
import contextlib
import hashlib
import http.client
import json
import sys
import threading
import unittest
from unittest.mock import patch

import coder_trials as c


def request(index=1):
    return dict(model=c.MODEL, stream=True, max_tokens=256, stream_options={"include_usage": True},
                messages=[dict(role="system", content=c.parallel.Q4_INSTRUCTION),
                          dict(role="user", content=c.quality_trials.workload(256)[index])])


def reply(index):
    return dict(text=f"example {index}", prompt_tokens=30 + index, completion_tokens=40, finish="stop", elapsed_ms=2)


def worker_command(**changes):
    hello = dict(ready=True, slots=2, workloads_sha256=hashlib.sha256(c.WORKLOADS.read_bytes()).hexdigest(),
                 model_sha256=c.coder_worker.SHA256, version="b13837", backend="Vulkan")
    hello.update(changes)
    # Force out-of-order receipts without starting a model server.
    code = """
import sys,json
print(sys.argv[1])
try:
    a,b = json.loads(input()),json.loads(input())
except EOFError:
    sys.exit(0)
for j in (b,a):
    print(json.dumps(dict(id=j['id'], text='example '+str(j['index']),
                          prompt_tokens=30+j['index'], completion_tokens=40, finish='stop', elapsed_ms=2)))
"""
    return [sys.executable, "-IBu", "-c", code, json.dumps(hello)]


class CoderTests(unittest.TestCase):
    def test_out_of_order_replies(self):
        with c.worker(worker_command()) as worker:
            self.assertEqual(worker.ready.result(timeout=3)["backend"], "Vulkan")
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(lambda i: worker.run(256, 256, i), (0, 1)))
            for i, (doc, start, end) in enumerate(results):
                self.assertEqual(doc["text"], reply(i)["text"])
                self.assertLess(start, end)

    def test_explicit_four_slot_handshake(self):
        with c.worker(worker_command(slots=4), 4) as worker:
            self.assertEqual(worker.ready.result(timeout=3)["slots"], 4)
        with c.worker(worker_command(slots=2), 4) as worker:
            with self.assertRaises(RuntimeError):
                worker.ready.result(timeout=3)

    def test_mismatched_workers(self):
        with c.worker(worker_command(ready=False, error="full_gpu_offload_required")) as worker:
            with self.assertRaisesRegex(RuntimeError, "full_gpu_offload_required"):
                worker.ready.result(timeout=3)
        with c.worker(worker_command(ready=False, error="private details")) as worker:
            with self.assertRaisesRegex(RuntimeError, "Worker unavailable") as error:
                worker.ready.result(timeout=3)
            self.assertNotIn("private details", str(error.exception))
        for change in (dict(model_sha256="wrong"), dict(workloads_sha256="wrong"), dict(slots=1),
                       dict(backend="CPU"), dict(version="unknown")):
            with self.subTest(change=change), c.worker(worker_command(**change)) as worker:
                with self.assertRaises(RuntimeError):
                    worker.ready.result(timeout=3)

    def test_only_known_requests(self):
        tasks = c.quality_trials.workload(256)
        doc = request()
        self.assertEqual(c.task_id(doc, tasks, 256), 1)
        for kwargs in (dict(tools=[]), dict(model="other"), dict(stream=False), dict(max_tokens=512),
                       dict(messages=doc["messages"] + [doc["messages"][1]])):
            with self.assertRaises(ValueError):
                c.task_id(dict(doc, **kwargs), tasks, 256)
        doc["messages"][0]["content"] += "\nextra instructions"
        with self.assertRaises(ValueError):
            c.task_id(doc, tasks, 256)
        doc = request()
        doc["messages"][1]["content"] += " "
        with self.assertRaises(ValueError):
            c.task_id(doc, tasks, 256)

    def test_balanced_reversal(self):
        self.assertEqual(len(c.PLAN), 8)
        for suite, cap in c.quality_rates.STANDARD | c.quality_rates.EXTENDED:
            tasks = c.quality_trials.workload(suite)
            order = [f for s, n, f in c.PLAN if (s, n) == (suite, cap)]
            self.assertCountEqual(order, ["LOCAL", "CLUSTER"])
            a, b = [c.assignment(tasks, first) for first in order]
            self.assertEqual(len(a), 2)
            self.assertEqual(set(range(4)) - a, b)

    def test_worker_reconstructs_both_exact_prompt_styles(self):
        tasks = json.loads(c.WORKLOADS.read_bytes())
        for suite, cap, _ in c.PLAN:
            for concise in (False, True):
                for i, prompt in enumerate(c.quality_trials.workload(suite, concise)):
                    doc = dict(id=1, suite=suite, cap=cap, index=i)
                    if concise:
                        doc["concise"] = 1
                    receipt = c.coder_worker._parse(json.dumps(doc).encode(), tasks)
                    self.assertEqual(receipt, (1, prompt, cap))

    def test_loopback_bridge_receipts_and_no_prompt_export(self):
        jobs = []
        barrier = threading.Barrier(4, timeout=4)

        class Fake:
            capacity = 2

            def run(self, *args, concise):
                assert not concise
                jobs.append(args)
                start = c.time.monotonic_ns()
                barrier.wait()
                return reply(args[-1]), start, c.time.monotonic_ns()

        def run(port, prompts, **kwargs):
            def task(index):
                with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=6)) as conn:
                    conn.request("POST", "/v1/chat/completions", json.dumps(request(index)),
                                 {"Content-Type": "application/json"})
                    r = conn.getresponse()
                    self.assertEqual(r.status, 200)
                    frames = r.read().decode().strip().split("\n\n")
                    self.assertEqual(frames[-1], "data: [DONE]")
                    expected = reply(index)
                    self.assertEqual(json.loads(frames[0][6:])["choices"][0]["delta"]["content"], expected["text"])
                    self.assertEqual(json.loads(frames[2][6:])["usage"]["prompt_tokens"], expected["prompt_tokens"])
                    return expected
            with ThreadPoolExecutor(max_workers=4) as pool:
                return dict(elapsed_ms=10, results=list(pool.map(task, range(4))))

        with patch.object(c.parallel, "isolated", side_effect=lambda port, **kw: contextlib.nullcontext((port, ""))), \
                patch.object(c.parallel, "run", side_effect=run):
            pair = {side: c.measure([Fake(), Fake()], 256, 256, "LOCAL", side) for side in ("LOCAL", "CLUSTER")}
            fast = Fake()
            fast.capacity = 4
            four = {side: c.measure([fast, Fake()], 256, 256, "LOCAL", side) for side in ("LOCAL", "CLUSTER")}
        self.assertCountEqual(jobs, [(256, 256, i) for i in range(4)] * 4)
        with patch.object(c.quality_trials, "check", return_value=("pass", True, 7)):
            report = c.score([(256, 256, "LOCAL", pair)], "unused", "example")
            alt = c.score([(256, 256, "LOCAL", four)], "unused", "four", local_slots=4)
            for mode in ("local", "cluster"):
                self.assertEqual(alt["scores"][0][mode]["local_max_slots"], 4)
            self.assertTrue(alt["rows"][0]["same_capacity"])
            with self.assertRaises(ValueError):
                c.score([(256, 256, "LOCAL", four)], "unused", "two")
            with self.assertRaises(ValueError):
                c.score([(256, 256, "LOCAL", pair)], "unused", "four", local_slots=4)
        self.assertNotIn("example 1", json.dumps(report))
        self.assertEqual(report["rows"][0]["cluster"]["remote_completions"], 2)
        for item in report["scores"][0]["cluster"]["placement"]:
            self.assertEqual(item["worker_ms"], 2)
            self.assertGreaterEqual(item["wait_ms"], 0)
            self.assertAlmostEqual(item["end_ms"], item["arrival_ms"] + item["wait_ms"] + item["run_ms"],
                                   delta=0.003)
        self.assertFalse(report["summary"]["stable_over_40_percent"])


if __name__ == "__main__":
    unittest.main()
