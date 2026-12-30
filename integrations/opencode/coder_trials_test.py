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
    return dict(text=f"example {index}", prompt_tokens=30 + index, completion_tokens=40, finish="stop")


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
                          prompt_tokens=30+j['index'], completion_tokens=40, finish='stop')))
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

    def test_mismatched_workers(self):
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

    def test_loopback_bridge_receipts_and_no_prompt_export(self):
        jobs = []
        barrier = threading.Barrier(4, timeout=4)

        class Fake:
            def run(self, *args):
                jobs.append(args)
                barrier.wait()
                return reply(args[-1]), 10, 20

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
        self.assertCountEqual(jobs, [(256, 256, i) for i in range(4)] * 2)
        with patch.object(c.quality_trials, "check", return_value=("pass", True, 7)):
            report = c.score([(256, 256, "LOCAL", pair)], "unused", "example")
        self.assertNotIn("example 1", json.dumps(report))
        self.assertEqual(report["rows"][0]["cluster"]["remote_completions"], 2)
        self.assertFalse(report["summary"]["stable_over_40_percent"])


if __name__ == "__main__":
    unittest.main()
