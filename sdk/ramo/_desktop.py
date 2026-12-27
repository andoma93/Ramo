"""One local completion for the Mac sheet. No agent, network or lease commands."""

import json
import os
import sys
from pathlib import Path

from ._model_worker import complete, load


def generate(request):
    if (type(request) is not dict or set(request) - {"backend", "path", "prompt", "limit", "stream", "gpu_layers"}
            or request.get("backend") not in ("llama", "mlx")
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
    model = load(request["backend"], path, 2048, request.get("stream", False), **options)
    try:
        result = complete(model, 2048, request["prompt"], request["limit"])
        if options:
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
