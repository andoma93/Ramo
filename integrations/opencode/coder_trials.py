"""Reproduce the two-node OpenCode quality experiment with Qwen Coder.

Only public task numbers cross the worker channel. Use a trusted, fixed
launcher for the second worker. No model is downloaded or service installed.
"""

import argparse
from concurrent.futures import Future
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import http.server
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

import coder_worker
import parallel
import quality_rates
import quality_trials

MODEL = parallel.QWEN_CODER_MODEL["modelID"]
WORKLOADS = Path(__file__).with_name("quality_workloads.json")
# Counterbalance the order of local and distributed runs, including the
# diagnostic repeat of the 256 tasks with a larger output budget.
PLAN = [(128, 128, "LOCAL"), (256, 256, "CLUSTER"), (512, 512, "LOCAL"),
        (128, 128, "CLUSTER"), (256, 256, "LOCAL"), (512, 512, "CLUSTER"),
        (256, 512, "CLUSTER"), (256, 512, "LOCAL")]


class Worker:
    """Multiplex two jobs over one long-lived, private stdio channel."""

    def __init__(self, process):
        self.process = process
        self.lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(2)
        self.serial = 0
        self.pending = {}
        self.ready = Future()
        self.closed = False
        threading.Thread(target=self._read, daemon=True).start()

    def _line(self):
        line = self.process.stdout.readline(65537)
        if not line.endswith(b"\n") or len(line) > 65536:
            raise ValueError("Missing or oversized worker receipt.")
        return json.loads(line)

    def _read(self):
        try:
            hello = self._line()
            if (hello.get("ready") is not True or hello.get("slots") != 2 or
                    hello.get("model_sha256") != coder_worker.SHA256 or
                    hello.get("backend") not in ("Metal", "Vulkan") or
                    not re.fullmatch("b[1-9][0-9]{0,8}", hello.get("version", "")) or
                    hello.get("workloads_sha256") != sha256(WORKLOADS.read_bytes()).hexdigest()):
                raise ValueError("Check worker workload and capacity.")
            self.ready.set_result(hello)
            while True:
                doc = self._line()
                if type(doc["id"]) is not int:
                    raise ValueError("Invalid worker receipt.")
                with self.lock:
                    job = self.pending.pop(doc["id"])
                job.set_result(doc)
        except (ValueError, KeyError, TypeError, OSError, AttributeError, RecursionError):
            failure = RuntimeError("Worker unavailable or incompatible. Check its local diagnostics.")
            with self.lock:
                self.closed = True
                if not self.ready.done():
                    self.ready.set_exception(failure)
                for job in self.pending.values():
                    job.set_exception(failure)

    def run(self, suite, cap, index):
        with self.slots:
            start = time.monotonic_ns()
            with self.lock:
                if self.closed:
                    raise RuntimeError("Worker disconnected.")
                self.serial += 1
                job = self.pending[self.serial] = Future()
                request = dict(id=self.serial, suite=suite, cap=cap, index=index)
                self.process.stdin.write(json.dumps(request).encode() + b"\n")
                self.process.stdin.flush()
            doc = job.result(timeout=300)
            end = time.monotonic_ns()
        if (type(doc.get("prompt_tokens")) is not int or not 1 <= doc["prompt_tokens"] <= 448
                or type(doc.get("completion_tokens")) is not int or not 1 <= doc["completion_tokens"] <= cap
                or doc.get("finish") not in ("stop", "length")
                or not isinstance(doc.get("text"), str) or not doc["text"].strip()):
            raise ValueError("Invalid worker result.")
        return doc, start, end


@contextmanager
def worker(command):
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        try:
            yield Worker(process)
        finally:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()


def task_id(doc, tasks, cap):
    # Match the exact OpenCode 1.18.35 text-only envelope used by Ramo.
    # Do not forward the environment, messages, credentials, or tools.
    messages = doc["messages"]
    expected = dict(model=MODEL, stream=True, stream_options={"include_usage": True},
                    max_tokens=cap, messages=messages)
    if (doc != expected or type(doc["max_tokens"]) is not int or doc["stream"] is not True
            or doc["stream_options"]["include_usage"] is not True or not isinstance(messages, list) or len(messages) != 2
            or any(set(m) != {"role", "content"} or m["role"] != role or not isinstance(m["content"], str)
                   for m, role in zip(messages, ("system", "user")))):
        raise ValueError("Unexpected OpenCode request.")
    lines = messages[0]["content"].split("\n")
    keys = ("Working directory", "Workspace root folder", "Is directory a git repo", "Platform", "Today's date")
    if lines != [parallel.Q4_INSTRUCTION] and (
            len(lines) != 10 or lines[:4] != [parallel.Q4_INSTRUCTION,
                f"You are powered by the model named {MODEL}. The exact model ID is ramo/{MODEL}",
                "Here is some useful information about the environment you are running in:", "<env>"]
            or lines[-1] != "</env>" or any(not lines[4+i].startswith(f"  {k}: ") for i, k in enumerate(keys))):
        raise ValueError("Unexpected OpenCode instructions.")
    return tasks.index(messages[1]["content"])


def assignment(tasks, first):
    # Balance the longest and shortest inputs against the middle two. Swap
    # machines for the reverse run. Never inspect a candidate or its grade.
    order = sorted(range(4), key=lambda i: len(tasks[i].encode()))
    return {order[0], order[3]} if first == "LOCAL" else set(order[1:3])


def events(answer, index):
    incoming, outgoing = answer["prompt_tokens"], answer["completion_tokens"]
    frames = [dict(choices=[dict(index=0, delta=dict(role="assistant", content=answer["text"]), finish_reason=None)]),
              dict(choices=[dict(index=0, delta={}, finish_reason=answer["finish"])]),
              dict(choices=[], usage=dict(prompt_tokens=incoming, completion_tokens=outgoing,
                                          total_tokens=incoming + outgoing))]
    data = [json.dumps(dict(id=f"chatcmpl-task-{index}", object="chat.completion.chunk", created=1,
                            model=MODEL, **frame)) for frame in frames]
    return "".join(f"data: {chunk}\n\n" for chunk in data + ["[DONE]"]).encode()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        try:
            length = int(self.headers["Content-Length"])
            if (self.path != "/v1/chat/completions" or self.headers.get("Transfer-Encoding")
                    or self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}"
                    or self.headers.get_content_type() != "application/json" or not 0 < length <= 16384):
                raise ValueError("Unexpected benchmark request.")
            self.connection.settimeout(10)
            body = self.server.dispatch(json.loads(self.rfile.read(length)))
        except (ValueError, KeyError, TypeError, RuntimeError, OSError):
            self.send_error(400, "Benchmark request failed")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def measure(workers, suite, cap, first, mode):
    tasks = quality_trials.workload(suite)
    remote = assignment(tasks, first) if mode == "CLUSTER" else set()
    lock = threading.Lock()
    receipts = {}

    def dispatch(doc):
        index = task_id(doc, tasks, cap)
        with lock:
            if index in receipts:
                raise ValueError("Duplicate task.")
            receipts[index] = None
        answer, start, end = workers[int(index in remote)].run(suite, cap, index)
        with lock:
            receipts[index] = (answer, start, end)
        return events(answer, index)

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.dispatch = dispatch
        threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
        try:
            with parallel.isolated(server.server_port, max_tokens=cap, qwen_coder=True) as (port, password):
                result = parallel.run(port, tasks, password=password, qwen_coder=True)
        finally:
            server.shutdown()
    placements = []
    overlap = False
    concurrent_nodes = set()
    for i, row in enumerate(result["results"]):
        answer, start, end = receipts[i]
        if (any(answer[k] != row[k] for k in ("finish", "prompt_tokens", "completion_tokens"))
                or answer["text"].strip() != row["text"].strip()):
            raise ValueError("OpenCode result differs from the original response.")
        concurrent = {j for j, (_, a, b) in receipts.items() if i != j and max(a, start) < min(b, end)}
        overlap |= any((i in remote) != (j in remote) for j in concurrent)
        same = any((i in remote) == (j in remote) for j in concurrent)
        if same:
            concurrent_nodes.add(i in remote)
        placements.append(dict(prompt=str(row["prompt_tokens"]), slots="2", remote=str(i in remote).lower(),
                               parallel=str(same).lower(), hedge="false", recovered="false",
                               run_ms=(end-start)//1_000_000))
    if remote and not overlap:
        raise ValueError("No concurrent local and remote requests.")
    if concurrent_nodes != ({False, True} if remote else {False}):
        raise ValueError("Two concurrent requests per active node are required.")
    return dict(results=result["results"], elapsed_ms=result["elapsed_ms"], local_pair_available=True,
                remote_jobs=len(remote), placements=placements)


def score(groups, image, build):
    rows, scores = [], []
    for i, (suite, cap, first, sides) in enumerate(groups):
        local, cluster = sides["LOCAL"], sides["CLUSTER"]
        pair = quality_trials.score_pair(cap, local, cluster, first, image, suite=suite)
        tasks = quality_trials.workload(suite)
        for side, run in (("local", local), ("cluster", cluster)):
            pair[side]["placement"] = run["placements"]
        scores.append({key: pair[key] for key in ("workload", "max_tokens", "first", "local", "cluster")})
        rows.append(quality_rates.evaluate(pair, model=MODEL, build=build, local_id=f"L{i}", cluster_id=f"C{i}",
                                           local_prompts=tasks, cluster_prompts=tasks))
    return dict(summary=quality_rates.summarize(rows), rows=rows, scores=scores)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path, help="Local llama-server executable")
    parser.add_argument("--model", required=True, type=Path, help="Pinned local Q4_K_M GGUF")
    parser.add_argument("--peer-worker", required=True, type=Path, help="Trusted executable starting the peer worker over stdio")
    parser.add_argument("--image", default=quality_trials.DEFAULT_IMAGE)
    args = parser.parse_args(argv)
    image, _ = quality_trials.resolve_image(args.image)
    groups = []
    with ExitStack() as stack:
        local = [sys.executable, "-IBu", Path(__file__).with_name("coder_worker.py"),
                 "--server", args.server.resolve(), "--model", args.model.resolve()]
        workers = [stack.enter_context(worker(cmd)) for cmd in (local, [args.peer_worker.resolve()])]
        ready = [w.ready.result(timeout=300) for w in workers]
        if ready[0]["version"] != ready[1]["version"]:
            raise ValueError("Worker versions differ.")
        if [r["backend"] for r in ready] != ["Metal", "Vulkan"]:
            raise ValueError("This trial requires a local Metal worker and a Vulkan peer.")
        build = f"llama.cpp {ready[0]['version']} {ready[0]['backend']} + {ready[1]['backend']}"
        for suite, cap, first in PLAN:
            sides = {}
            for mode in (first, "LOCAL" if first == "CLUSTER" else "CLUSTER"):
                run = sides[mode] = measure(workers, suite, cap, first, mode)
                print(suite, cap, mode, run["elapsed_ms"], "ms", file=sys.stderr, flush=True)
            groups.append((suite, cap, first, sides))
    print(json.dumps(score(groups, image, build), indent=2))


if __name__ == "__main__":
    main()
