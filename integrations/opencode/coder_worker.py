"""Temporary Qwen Coder benchmark worker. Only public workload indices cross stdin."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time


MODEL = "worker-qwen2.5-coder-7b-instruct-q4-k-m"
SHA256 = "509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c"
WORKLOADS = Path(__file__).with_name("quality_workloads.json")
HOST = "127.0.0.1"
SLOTS = 2
WARMUP = "Reply with the single word Ready."
# This file is also deployed as a standalone worker. Keep the two allowed
# prompt styles in sync with quality_trials.workload (checked by tests).
CONCISE_SUFFIX = " Use just one short line for the docstring. Keep the code compact, with no comments or examples."


class WorkerError(Exception):
    """Public failure code, without process logs, paths or model responses."""


def _backend(log):
    # Embedding buffers can be host mapped even with every decoder layer on GPU.
    layers = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log)
    device = re.search(r"\b(Metal|MTL|Vulkan)\d*(?:_Mapped)?\s+model buffer size", log)
    if (not layers or layers[1] != layers[2] or int(layers[1]) == 0 or not device
            or re.search(r"llvmpipe|lavapipe|swiftshader", log, re.I)):
        raise WorkerError("full_gpu_offload_required")
    return "Metal" if device[1] == "MTL" else device[1]


def _request(port, key, payload=None):
    # No proxy discovery or redirects. Only chat requests carry the ephemeral key.
    conn = http.client.HTTPConnection(HOST, port, timeout=2 if payload is None else 180)
    try:
        if payload is None:
            conn.request("GET", "/health")
        else:
            conn.request("POST", "/v1/chat/completions", json.dumps(payload), {
                "Content-Type": "application/json", "Authorization": "Bearer " + key})
        response = conn.getresponse()
        if response.status != 200:
            raise WorkerError("server_http_error")
        data = response.read(65537)
        if len(data) > 65536:
            raise WorkerError("response_too_large")
        return json.loads(data)
    finally:
        conn.close()


def _complete(port, key, prompt, cap):
    start = time.monotonic()
    result = _request(port, key, dict(
        model=MODEL, temperature=0, seed=42, max_tokens=cap, stream=False, cache_prompt=False,
        messages=[dict(role="system", content="Complete the task in full."),
                  dict(role="user", content=prompt)]))
    choice, = result["choices"]
    message = choice["message"]
    text = message["content"]
    usage = result["usage"]
    n, m = usage["prompt_tokens"], usage["completion_tokens"]
    if (result.get("model") != MODEL or result.get("error")
            or message.get("role") != "assistant" or message.get("tool_calls")
            or not isinstance(text, str) or not text.strip() or len(text.encode()) > 16384
            or choice["finish_reason"] not in ("stop", "length")
            or type(n) is not int or not 1 <= n <= 448
            or type(m) is not int or not 1 <= m <= cap):
        raise WorkerError("invalid_completion")
    return dict(prompt_tokens=n, completion_tokens=m, text=text, finish=choice["finish_reason"],
                elapsed_ms=round((time.monotonic() - start) * 1000, 3))


def _wait(process, port, log):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise WorkerError("server_exited")
        try:
            ok = _request(port, None).get("status") == "ok"
        except (OSError, http.client.HTTPException, WorkerError):
            ok = False
        if ok:
            return _backend(os.pread(log.fileno(), 1024 * 1024, 0).decode(errors="replace"))
        time.sleep(0.2)
    raise WorkerError("server_timeout")


@contextmanager
def _server(server, model, slots=SLOTS):
    with model.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != SHA256:
            raise WorkerError("model_digest_mismatch")
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_")}
    version = subprocess.run([server, "--version"], env=env, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             timeout=30, check=True).stdout
    build = (re.search(rb"\bbuild (\d+),", version)
             or re.search(rb"version:\s*b?(\d+)(?=\s|$)", version))
    if not build:
        raise WorkerError("unknown_server_version")
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    key = secrets.token_urlsafe(32)
    with tempfile.NamedTemporaryFile("w") as auth, tempfile.TemporaryFile() as log:
        auth.write(key + "\n")
        auth.flush()
        # b13837 only prints layer counts and GPU buffers at verbosity 4+.
        # Keep the trace inside the temporary file, with no external logger.
        args = [server, "--model", model, "--alias", MODEL, "--host", HOST, "--port", str(port),
                "--api-key-file", auth.name, "--no-webui", "--no-slots", "--parallel", str(slots),
                "--ctx-size", str(1024 * slots), "--n-gpu-layers", "99", "--fit", "off", "--temp", "0",
                "--seed", "42", "--no-cache-prompt", "--cache-ram", "0",
                "--verbosity", "4", "--log-colors", "off"]
        process = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT)
        try:
            backend = _wait(process, port, log)
            _complete(port, key, WARMUP, 16)
            yield port, key, dict(version="b" + build[1].decode(), backend=backend,
                                  model_sha256=SHA256)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def _parse(line, workloads):
    job = json.loads(line.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(job, dict) or any(type(v) is not int for v in job.values()):
        raise ValueError("invalid request")
    concise = job.pop("concise", 0)
    if job.keys() != {"id", "suite", "cap", "index"} or concise not in (0, 1):
        raise ValueError("invalid request")
    suite, cap = job["suite"], job["cap"]
    if ((suite, cap) not in ((128, 128), (256, 256), (256, 512), (512, 512))
            or job["index"] not in range(4)):
        raise ValueError("invalid workload")
    prompt = workloads[str(suite)][job["index"]]
    if concise and suite != 128:
        prompt += CONCISE_SUFFIX
    return job["id"], prompt, cap


def _emit(**data):
    print(json.dumps(data, separators=(",", ":")), flush=True)


def _serve(stream, workloads, port, key, slots=SLOTS):
    pending = set()
    lock = threading.Lock()

    def run(job_id, prompt, cap):
        try:
            answer = _complete(port, key, prompt, cap)
        except Exception:
            answer = dict(error="completion_failed")
        with lock:
            pending.remove(job_id)
            _emit(id=job_id, **answer)

    with ThreadPoolExecutor(max_workers=slots) as pool:
        while line := stream.readline(257):
            with lock:
                if len(line) > 256 or not line.endswith(b"\n"):
                    _emit(id=None, error="invalid_frame")
                    return
                try:
                    job_id, prompt, cap = _parse(line, workloads)
                except ValueError:
                    _emit(id=None, error="invalid_request")
                    continue
                if job_id in pending or len(pending) >= 4:
                    _emit(id=job_id, error="duplicate_or_busy")
                    continue
                pending.add(job_id)
                pool.submit(run, job_id, prompt, cap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--slots", type=int, choices=(2, 4), default=SLOTS)
    args = parser.parse_args()
    try:
        data = WORKLOADS.read_bytes()
        workloads = json.loads(data)
        with _server(args.server, args.model, args.slots) as (port, key, info):
            _emit(ready=True, slots=args.slots, workloads_sha256=hashlib.sha256(data).hexdigest(), **info)
            _serve(sys.stdin.buffer, workloads, port, key, args.slots)
    except WorkerError as exc:
        _emit(ready=False, error=str(exc))
        return 1
    except Exception:
        _emit(ready=False, error="worker_failed")
        return 1
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    signal.signal(signal.SIGHUP, signal.default_int_handler)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
