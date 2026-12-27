"""One local completion or an explicit, short-lived MLX session for the Mac sheet."""

import json
import math
import os
import select
import sys
import time
from pathlib import Path

from ._model_worker import complete, load
from ._macos_io import delta, snapshot

_CACHE_FIELDS = {"expert_cache_mib", "async_experts", "adaptive_cache", "experimental_metal", "adaptive_metal"}
_FIELDS = {"backend", "path", "prompt", "limit", "stream", "gpu_layers"} | _CACHE_FIELDS
_MAX_REQUEST = 65536
_MAX_REPLY = 1048576
_IDLE_SECONDS = 150


def _cache_stats(model, budget_mib, asynchronous):
    # Keep only counters the desktop understands.
    read = getattr(model, "expert_cache_stats", None)
    stats = read() if callable(read) else None
    fields = ("hits", "misses", "peak_bytes", "overlap_batches")
    if (type(stats) is not dict
            or any(type(stats.get(key)) is not int or not 0 <= stats[key] <= sys.maxsize for key in fields)
            or stats["peak_bytes"] > budget_mib * 1024**2
            or (not asynchronous and stats["overlap_batches"])):
        raise ValueError("Missing or invalid expert cache measurements.")
    return {key: stats[key] for key in fields}


def _settings(request):
    if (type(request) is not dict or set(request) - _FIELDS
            or request.get("backend") not in ("llama", "mlx")
            or not isinstance(request.get("path"), str)
            or type(request.get("limit")) is not int or not 1 <= request["limit"] <= 128
            or not isinstance(request.get("prompt"), str) or not request["prompt"].strip()
            or len(request["prompt"].encode("utf-8")) > 32768
            or ("gpu_layers" in request and (request["backend"] != "llama"
                or type(request["gpu_layers"]) is not int or request["gpu_layers"] != -1))
            or type(request.get("stream", False)) is not bool
            or (request.get("stream") and request["backend"] != "mlx")):
        raise ValueError("Invalid local generation request.")
    path = Path(request["path"])
    if not path.is_absolute():
        raise ValueError("Expected a local model.")
    options = dict(gpu_layers=-1) if "gpu_layers" in request else {}
    if _CACHE_FIELDS.intersection(request):
        budget = request.get("expert_cache_mib")
        asynchronous = request.get("async_experts", False)
        if (request["backend"] != "mlx" or request.get("stream") is not True
                or type(budget) is not int or not 32 <= budget <= 65536
                or type(asynchronous) is not bool):
            raise ValueError("Expert caching requires streamed MLX and a 32–65536 MiB budget.")
        options.update(expert_cache_mib=budget, async_experts=asynchronous)
        if "experimental_metal" in request and "adaptive_metal" in request:
            raise ValueError("Choose only one Metal decode mode.")
        for flag in ("adaptive_cache", "experimental_metal", "adaptive_metal"):
            if flag in request:
                if request[flag] is not True:
                    raise ValueError(f"Explicitly enable {flag} or omit it.")
                options[flag] = True
    return path, options


def _check_pressure(sample):
    level = sample.get("pressure_level")
    if sys.platform == "darwin" and (type(level) is not int or level != 1):
        raise ValueError("Normal memory pressure is required for a persistent worker.")


def _generate(model, request, options, *, session=False):
    times = [] if "expert_cache_mib" in options else None
    if times is not None:
        start = snapshot()
        if session:
            _check_pressure(start)
    result = complete(model, 2048, request["prompt"], request["limit"], timestamps=times)
    if times is not None:
        end = snapshot()
        if session:
            _check_pressure(end)
        read_bytes = delta(start, end)["disk_read_bytes"]
        if read_bytes is not None:
            result["generation_read_bytes"] = read_bytes
        if len(times) > 1:
            gaps = sorted((b - a) * 1000 for a, b in zip(times, times[1:]))
            result["gap_p95_ms"] = gaps[math.ceil(0.95 * len(gaps)) - 1]
        result["expert_cache"] = _cache_stats(model, options["expert_cache_mib"], options["async_experts"])
        if options.get("adaptive_cache"):
            active = getattr(model, "active_cache_mib", None)
            if type(active) is not int or not 32 <= active <= options["expert_cache_mib"]:
                raise ValueError("Unconfirmed adaptive cache size.")
            result["active_cache_mib"] = active
    if "gpu_layers" in options:
        if type(model.offloaded) is not int or not 1 <= model.offloaded <= 65536:
            raise ValueError("Unconfirmed GPU execution.")
        result["offloaded"] = model.offloaded
    result["count"] = len(result.pop("token_ids"))
    del result["prompt_tokens"]
    return result


def generate(request):
    path, options = _settings(request)
    model = load(request["backend"], path, 2048, request.get("stream", False), **options)
    try:
        return _generate(model, request, options)
    finally:
        model.close()


def _frame(result):
    reply = json.dumps(result, allow_nan=False).encode() + b"\n"
    if len(reply) > _MAX_REPLY:
        raise ValueError("Local reply too large.")
    return reply


def _ready(readers, writers, deadline):
    while (remaining := deadline - time.monotonic()) > 0:
        readable, writable, _ = select.select(readers, writers, [], min(1.0, remaining))
        if readable or writable:
            return True
        _check_pressure(snapshot())
    return False


def _request(source, buffer):
    # One deadline covers the entire frame, including an incomplete final line.
    deadline = time.monotonic() + _IDLE_SECONDS
    while (stop := buffer.find(b"\n")) < 0:
        if len(buffer) >= _MAX_REQUEST:
            raise ValueError("Local request too large.")
        if not _ready([source], [], deadline) or not (chunk := source.read1(_MAX_REQUEST - len(buffer))):
            if buffer:
                raise ValueError("Incomplete local request.")
            return None
        buffer.extend(chunk)
    request = json.loads(buffer[:stop].decode("utf-8"))
    if type(request) is not dict:
        raise ValueError("Expected a request object.")
    del buffer[:stop + 1]
    return request


def _reply(channel, result):
    # The session channel is unbuffered. Restrict writes to the amount a
    # writable pipe guarantees so an abandoned reader cannot block forever.
    frame = memoryview(_frame(result))
    deadline = time.monotonic() + _IDLE_SECONDS
    while frame:
        if not _ready([], [channel], deadline):
            raise TimeoutError("The desktop stopped reading.")
        written = channel.write(frame[:getattr(select, "PIPE_BUF", 512)])
        if not written:
            raise BrokenPipeError
        frame = frame[written:]
    channel.flush()


def session(source, channel):
    """Keep weights and counters only. Each completion starts with a fresh KV cache."""
    buffer = bytearray()
    model = previous = None
    index = 0
    try:
        while True:
            request = _request(source, buffer)
            if request is None:
                return
            path, options = _settings(request)
            if "expert_cache_mib" not in options:
                raise ValueError("A session requires streamed MLX expert caching.")
            settings = {k: v for k, v in request.items() if k not in ("prompt", "limit")}
            if model is None:
                _check_pressure(snapshot())
                fixed = settings
                model = load("mlx", path, 2048, True, **options)
            elif settings != fixed:
                raise ValueError("The local session configuration changed.")
            result = _generate(model, request, options, session=True)
            del request
            stats = result["expert_cache"]
            if previous is not None:
                interval = {k: stats[k] - previous[k] for k in ("hits", "misses", "overlap_batches")}
                if min(interval.values()) < 0:
                    raise ValueError("Local cache counters regressed.")
                stats["peak_bytes"] = max(stats["peak_bytes"], previous["peak_bytes"])
                result["expert_cache"] = dict(interval, peak_bytes=stats["peak_bytes"])
            previous = stats
            index += 1
            result["request_index"] = index
            _reply(channel, result)
            del result
    finally:
        if model is not None:
            model.close()


def main():
    if sys.argv[1:] not in ([], ["--session"]):
        return 1
    persistent = bool(sys.argv[1:])
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    with os.fdopen(os.dup(1), "wb", buffering=0 if persistent else -1) as channel:
        os.dup2(2, 1)
        try:
            if persistent:
                session(sys.stdin.buffer, channel)
            else:
                line = sys.stdin.buffer.readline(_MAX_REQUEST + 1)
                if len(line) > _MAX_REQUEST or not line.endswith(b"\n"):
                    return 1
                channel.write(_frame(generate(json.loads(line))))
        except Exception:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
