"""One local completion for the Mac sheet. No agent, network or lease commands."""

import json
import math
import os
import sys
from pathlib import Path

from ._model_worker import complete, load
from ._macos_io import delta, snapshot

_FIELDS = {"backend", "path", "prompt", "limit", "stream", "gpu_layers", "expert_cache_mib", "async_experts"}


def _cache_stats(model, budget_mib, asynchronous):
    # One fresh worker per completion. Report measured counters only.
    read = getattr(model, "expert_cache_stats", None)
    stats = read() if callable(read) else None
    fields = ("hits", "misses", "peak_bytes", "overlap_batches")
    if (type(stats) is not dict
            or any(type(stats.get(key)) is not int or not 0 <= stats[key] <= sys.maxsize for key in fields)
            or stats["peak_bytes"] > budget_mib * 1024**2
            or (not asynchronous and stats["overlap_batches"])):
        raise ValueError("Missing or invalid expert cache measurements.")
    return {key: stats[key] for key in fields}


def generate(request):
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
    if "expert_cache_mib" in request or "async_experts" in request:
        budget = request.get("expert_cache_mib")
        asynchronous = request.get("async_experts", False)
        if (request["backend"] != "mlx" or request.get("stream") is not True
                or type(budget) is not int or not 32 <= budget <= 65536
                or type(asynchronous) is not bool):
            raise ValueError("Expert caching requires streamed MLX and a 32–65536 MiB budget.")
        options.update(expert_cache_mib=budget, async_experts=asynchronous)
    model = load(request["backend"], path, 2048, request.get("stream", False), **options)
    try:
        times = [] if "expert_cache_mib" in options else None
        if times is not None:
            start = snapshot()
        result = complete(model, 2048, request["prompt"], request["limit"], timestamps=times)
        if "expert_cache_mib" in options:
            read_bytes = delta(start, snapshot())["disk_read_bytes"]
            if read_bytes is not None:
                result["generation_read_bytes"] = read_bytes
            if len(times) > 1:
                gaps = sorted((b - a) * 1000 for a, b in zip(times, times[1:]))
                result["gap_p95_ms"] = gaps[math.ceil(0.95 * len(gaps)) - 1]
            result["expert_cache"] = _cache_stats(model, options["expert_cache_mib"], options["async_experts"])
        if "gpu_layers" in options:
            if type(model.offloaded) is not int or not 1 <= model.offloaded <= 65536:
                raise ValueError("Unconfirmed GPU execution.")
            result["offloaded"] = model.offloaded
        result["count"] = len(result.pop("token_ids"))
        del result["prompt_tokens"]
        return result
    finally:
        model.close()


def main():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    with os.fdopen(os.dup(1), "wb") as channel:
        os.dup2(2, 1)
        try:
            line = sys.stdin.buffer.readline(65537)
            if len(line) > 65536 or not line.endswith(b"\n"):
                return 1
            reply = json.dumps(generate(json.loads(line)), allow_nan=False).encode() + b"\n"
            if len(reply) > 1048576:
                return 1
            channel.write(reply)
        except Exception:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
