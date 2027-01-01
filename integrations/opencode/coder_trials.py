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

import coder_queue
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
    """Multiplex jobs over one long-lived, private stdio channel."""

    def __init__(self, process, slots=2):
        self.process = process
        self.lock = threading.Lock()
        self.capacity = slots
        self.slots = threading.BoundedSemaphore(slots)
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
        error = "Worker unavailable or incompatible. Check its local diagnostics."
        try:
            hello = self._line()
            if hello.get("ready") is False and hello.get("error") in (
                    "model_digest_mismatch", "server_exited", "server_timeout", "unknown_server_version",
                    "full_gpu_offload_required", "server_http_error", "invalid_completion", "worker_failed"):
                error = "Worker could not start: " + hello["error"]
                raise ValueError(error)
            if (hello.get("ready") is not True or hello.get("slots") != self.capacity or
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
            failure = RuntimeError(error)
            with self.lock:
                self.closed = True
                if not self.ready.done():
                    self.ready.set_exception(failure)
                for job in self.pending.values():
                    job.set_exception(failure)

    def run(self, suite, cap, index, *, concise=False):
        with self.slots:
            start = time.monotonic_ns()
            with self.lock:
                if self.closed:
                    raise RuntimeError("Worker disconnected.")
                self.serial += 1
                job = self.pending[self.serial] = Future()
                request = dict(id=self.serial, suite=suite, cap=cap, index=index)
                if concise:
                    request["concise"] = 1
                self.process.stdin.write(json.dumps(request).encode() + b"\n")
                self.process.stdin.flush()
            doc = job.result(timeout=300)
            end = time.monotonic_ns()
        if (type(doc.get("elapsed_ms")) not in (int, float) or not 0 <= doc["elapsed_ms"] <= 300000
                or type(doc.get("prompt_tokens")) is not int or not 1 <= doc["prompt_tokens"] <= 448
                or type(doc.get("completion_tokens")) is not int or not 1 <= doc["completion_tokens"] <= cap
                or doc.get("finish") not in ("stop", "length")
                or not isinstance(doc.get("text"), str) or not doc["text"].strip()):
            raise ValueError("Invalid worker result.")
        return doc, start, end


@contextmanager
def worker(command, slots=2):
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        try:
            yield Worker(process, slots)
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


def task_id(doc, tasks, cap, *, model=MODEL):
    # Match the exact OpenCode 1.18.35 text-only envelope used by Ramo.
    # Do not forward the environment, messages, credentials, or tools.
    messages = doc["messages"]
    expected = dict(model=model, stream=True, stream_options={"include_usage": True},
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
                f"You are powered by the model named {model}. The exact model ID is ramo/{model}",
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


def measure(workers, suite, cap, first, mode, *, concise=False, queue=None):
    tasks = quality_trials.workload(suite, concise)
    remote = assignment(tasks, first) if mode == "CLUSTER" and queue is None else set()
    lock = threading.Lock()
    receipts = {}

    def dispatch(doc):
        index = task_id(doc, tasks, cap)
        arrival = time.monotonic_ns()
        with lock:
            if index in receipts:
                raise ValueError("Duplicate task.")
            receipts[index] = None
        node = int(index in remote) if queue is None else queue.acquire(suite, index)
        try:
            answer, start, end = workers[node].run(suite, cap, index, concise=concise)
        finally:
            if queue is not None:
                queue.release(node)
        with lock:
            if node:
                remote.add(index)
            receipts[index] = (answer, arrival, start, end)
        return events(answer, index)

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.dispatch = dispatch
        threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
        try:
            with parallel.isolated(server.server_port, max_tokens=cap, qwen_coder=True) as (port, password):
                origin = time.monotonic_ns() if queue is None else queue.begin()
                result = parallel.run(port, tasks, password=password, qwen_coder=True)
                if queue is not None:
                    queue.finish()
        finally:
            server.shutdown()
    placements = []
    overlap = False
    concurrent_nodes = set()
    for i, row in enumerate(result["results"]):
        answer, arrival, start, end = receipts[i]
        if (any(answer[k] != row[k] for k in ("finish", "prompt_tokens", "completion_tokens"))
                or answer["text"].strip() != row["text"].strip()):
            raise ValueError("OpenCode result differs from the original response.")
        concurrent = {j for j, (_, _, a, b) in receipts.items() if i != j and max(a, start) < min(b, end)}
        overlap |= any((i in remote) != (j in remote) for j in concurrent)
        same = any((i in remote) == (j in remote) for j in concurrent)
        if same:
            concurrent_nodes.add(i in remote)
        # All offsets use the requester's monotonic clock. The worker's own
        # HTTP duration is independent of clock skew between the two machines.
        slots = workers[int(i in remote)].capacity
        placements.append(dict(prompt=str(row["prompt_tokens"]), slots=str(slots), remote=str(i in remote).lower(),
                               parallel=str(same).lower(), hedge="false", recovered="false",
                               arrival_ms=round((arrival-origin)/1e6, 3), wait_ms=round((start-arrival)/1e6, 3),
                               run_ms=round((end-start)/1e6, 3), worker_ms=answer["elapsed_ms"],
                               end_ms=round((end-origin)/1e6, 3)))
    if queue is None:
        if remote and not overlap:
            raise ValueError("No concurrent local and remote requests.")
        if concurrent_nodes != ({False, True} if remote else {False}):
            raise ValueError("Two concurrent requests per active node are required.")
        if not remote and workers[0].capacity == 4:
            if max(x[2] for x in receipts.values()) >= min(x[3] for x in receipts.values()):
                raise ValueError("Four overlapping local requests are required for the four-slot control.")
    return dict(results=result["results"], elapsed_ms=result["elapsed_ms"], local_pair_available=True,
                remote_jobs=len(remote), placements=placements)


def score(groups, image, build, *, concise=False, local_slots=2):
    rows, scores = [], []
    for i, (suite, cap, first, sides) in enumerate(groups):
        local, cluster = sides["LOCAL"], sides["CLUSTER"]
        pair = quality_trials.score_pair(cap, local, cluster, first, image, suite=suite, local_slots=local_slots)
        tasks = quality_trials.workload(suite, concise)
        for side, run in (("local", local), ("cluster", cluster)):
            pair[side]["placement"] = run["placements"]
        scores.append({key: pair[key] for key in ("workload", "max_tokens", "first", "local", "cluster")})
        rows.append(quality_rates.evaluate(pair, model=MODEL, build=build, local_id=f"L{i}", cluster_id=f"C{i}",
                                           style="concise" if concise else "original",
                                           local_prompts=tasks, cluster_prompts=tasks))
    return dict(summary=quality_rates.summarize(rows), rows=rows, scores=scores)


def run_plan(workers, concise):
    groups = []
    for suite, cap, first in PLAN:
        sides = {}
        for mode in (first, "LOCAL" if first == "CLUSTER" else "CLUSTER"):
            run = sides[mode] = measure(workers, suite, cap, first, mode, concise=concise)
            print(suite, cap, mode, run["elapsed_ms"], "ms", file=sys.stderr, flush=True)
        groups.append((suite, cap, first, sides))
    return groups


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path, help="Local llama-server executable")
    parser.add_argument("--model", required=True, type=Path, help="Pinned local Q4_K_M GGUF")
    parser.add_argument("--peer-worker", required=True, type=Path, help="Trusted executable starting the peer worker over stdio")
    parser.add_argument("--image", default=quality_trials.DEFAULT_IMAGE)
    parser.add_argument("--concise", action="store_true", help="Run the separate concise DeepSeek prompt variant")
    parser.add_argument("--local-slots", choices=(2, 4), type=int, default=2,
                        help="Set the Mac's capacity for both the local and distributed runs")
    parser.add_argument("--queue", action="store_true", help="Separate test with all twelve original tasks queued")
    args = parser.parse_args(argv)
    if args.queue and (args.concise or args.local_slots != 4):
        parser.error("--queue requires --local-slots 4 and the original prompts.")
    image, _ = quality_trials.resolve_image(args.image)
    with ExitStack() as stack:
        local = [sys.executable, "-IBu", Path(__file__).with_name("coder_worker.py"),
                 "--server", args.server.resolve(), "--model", args.model.resolve(), "--slots", str(args.local_slots)]
        workers = [stack.enter_context(worker(local, args.local_slots)),
                   stack.enter_context(worker([args.peer_worker.resolve()]))]
        ready = [w.ready.result(timeout=300) for w in workers]
        if ready[0]["version"] != ready[1]["version"]:
            raise ValueError("Worker versions differ.")
        if [r["backend"] for r in ready] != ["Metal", "Vulkan"]:
            raise ValueError("This trial requires a local Metal worker and a Vulkan peer.")
        build = (f"llama.cpp {ready[0]['version']} {ready[0]['backend']} + {ready[1]['backend']}"
                 f" ({args.local_slots} local slots)")
        groups = coder_queue.run(workers, measure) if args.queue else run_plan(workers, args.concise)
    if args.queue:
        result = coder_queue.grade(groups, score, image, build)
    else:
        result = score(groups, image, build, concise=args.concise, local_slots=args.local_slots)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
