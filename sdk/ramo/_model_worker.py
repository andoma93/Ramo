"""Private, local-only worker for LocalModel. Never launched by a network agent."""

import json
import os
import sys
import time
from pathlib import Path


def load(backend, path, context, stream, resident_layers=None, gpu_layers=0, threads=None,
         expert_cache_mib=0, async_experts=False, adaptive_cache=False, experimental_metal=False,
         adaptive_metal=False, mapped_layers=0, native_metal=False, mixed_experts=None,
         reserve_round=False, prefill_guard=False, packed_experts=None, dynamic_reserve=False, direct_groups=0,
         readers=1, split_min=1, cost_aware=False, read_policy="rows", hint_window=0):
    from ramo._resident import validate_cache
    from ramo.model import _metal_options
    validate_cache(backend, stream, resident_layers, expert_cache_mib, async_experts, adaptive_cache)
    metal = _metal_options(expert_cache_mib, experimental_metal, adaptive_metal,
                           mapped_layers, native_metal, mixed_experts, reserve_round, prefill_guard, packed_experts,
                           dynamic_reserve, direct_groups, async_experts=async_experts, readers=readers,
                           split_min=split_min, cost_aware=cost_aware, read_policy=read_policy, hint_window=hint_window)
    if backend == "mlx":
        from ramo._mlx import MLXBackend
        model = MLXBackend(path, context, stream, resident_layers, expert_cache_mib, async_experts,
                           adaptive_cache=adaptive_cache)
        if metal:
            try:
                if mixed_experts is not None:
                    model.mixed_decode(Path(metal["mixed_experts"]))
                elif adaptive_metal:
                    model.adaptive_decode()
                elif experimental_metal:
                    model.experimental_decode(device=True, prefetch=True, fused=True)
                else:
                    options = {k: v for k, v in metal.items() if k not in ("native_metal", "mapped_layers")}
                    if "packed_experts" in metal:
                        options["packed_experts"] = Path(metal["packed_experts"])
                    model.accelerate(mapped_layers=mapped_layers, native=native_metal, **options)
            except BaseException:
                model.close()
                raise
        return model
    elif backend == "llama":
        if not gpu_layers:
            os.environ["GGML_METAL_DEVICES"] = "0"
        os.environ.pop("GGML_BACKEND_PATH", None)
        from ramo._llama import LlamaBackend
        return LlamaBackend(path, context, gpu_layers, threads)
    else:
        raise ValueError("Unknown backend.")


class ContextLimit(ValueError):
    """Rejected before any prefill or remote evaluation."""


def complete(model, context, prompt, limit, emit=None, *, timestamps=None):
    started = time.perf_counter()
    if isinstance(prompt, str):
        try:
            prompt = model.encode(prompt)
        except ValueError:
            # GGUF checks token counts inside encode, before prefill begins.
            raise ContextLimit("The prompt cannot be encoded within the context.") from None
    if not prompt or len(prompt) + limit > context:
        raise ContextLimit("Input and output exceed the selected context.")
    ids = []
    sent = ""
    first = last = None
    for token in model.tokens(prompt, limit):
        last = time.perf_counter()
        if timestamps is not None:
            timestamps.append(last)
        if first is None:
            first = last
        ids.append(token)
        if emit is not None:
            # A token may end partway through a UTF-8 character. Decode the
            # accumulated IDs and hold a possible incomplete suffix.
            prefix = model.decode(ids).rstrip("\ufffd")
            if not prefix.startswith(sent):
                raise ValueError("The tokenizer rewrote streamed text.")
            if len(prefix) > len(sent):
                emit(prefix[len(sent):])
                sent = prefix
    text = model.decode(ids)
    if emit is not None and text != sent:
        if not text.startswith(sent):
            raise ValueError("The tokenizer rewrote streamed text.")
        emit(text[len(sent):])
    elapsed = time.perf_counter() - started
    return dict(text=text, token_ids=ids, prompt_tokens=len(prompt),
                ttft_ms=None if first is None else (first - started) * 1000,
                decode_tps=(len(ids) - 1) / (last - first) if len(ids) > 1 and last > first else None,
                elapsed_ms=elapsed * 1000, peak_bytes=model.peak_bytes())


def run(channel, source):
    from ramo.model import _METAL_FIELDS, _wire_metal_options

    def send(**fields):
        channel.write(json.dumps(fields, allow_nan=False).encode() + b"\n")
        channel.flush()

    def upload(records, count, size):
        send(upload=[count, size])
        for record in records:
            if len(record) != size:
                raise ValueError("Invalid local record.")
            channel.write(record)
        channel.flush()
        if source.readline(4) != b"ok\n":
            raise ValueError("Transfer interrupted.")

    def fetch(index, size):
        send(read=index)
        data = source.read(size)
        if len(data) != size:
            raise ValueError("Incomplete expert record.")
        return data

    def install(identifier, tensors):
        send(layout=identifier)
        for tensor in tensors:
            channel.write(tensor)
        channel.flush()
        if source.readline(4) != b"ok\n":
            raise ValueError("Remote bank upload interrupted.")

    def evaluate(rows, data, size):
        send(evaluate=rows)
        channel.write(data)
        channel.flush()
        output = source.read(size)
        if len(output) != size:
            raise ValueError("Incomplete expert output.")
        return output

    model, request = None, {}
    try:
        # Keep the prompt, paths and weights off the command line.
        request = json.loads(source.readline(65536))
        path, context = Path(request["path"]), request["context"]
        if request["op"] != "load" or not path.is_absolute():
            raise ValueError("Invalid local configuration.")
        metal = _wire_metal_options(request)
        model = load(request["backend"], path, context, request["stream"], request.get("resident_layers"),
                     request.get("gpu_layers", 0), request.get("threads"),
                     request.get("expert_cache_mib", 0), request.get("async_experts", False),
                     request.get("adaptive_cache", False), **metal)
        send(done=True, offloaded=getattr(model, "offloaded", 0))
        for line in source:
            request = json.loads(line)
            if (_METAL_FIELDS.intersection(request)
                    or metal and request["op"] not in ("generate", "expert_cache_stats")):
                raise ValueError("Metal decode modes are fixed at startup and local only.")
            if request["op"] == "expert_cache_stats":
                send(done=model.expert_cache_stats())
            elif request["op"] == "generate":
                emit = (lambda text: send(delta=text)) if request.get("deltas") is True else None
                try:
                    send(done=complete(model, context, request["prompt"], request["limit"], emit))
                except ContextLimit:
                    send(context_limit=True)
            elif request["op"] == "remote":
                model.remote(request["layer"], install, evaluate, compare=request.get("compare") is True)
                send(done=True)
            elif request["op"] == "stage":
                model.stage(request["layer"], request["layers"], install, evaluate,
                            compare=request.get("compare") is True)
                send(done=True)
            elif request["op"] == "placement":
                model.placement(request["mode"])
                send(done=True)
            elif request["op"] == "attach":
                model.attach(request["layer"], upload, fetch, lambda ids: send(observe=ids))
                send(done=True)
            else:
                raise ValueError("Unknown operation.")
    except ImportError:
        send(error="Install the optional backend dependencies in this Python environment.")
    except Exception:
        # Native library messages can contain prompts or private file names.
        send(error={
            "load": ("Cannot confirm GPU offload. Check the GGUF runtime, GPU support and memory."
                     if request.get("gpu_layers") else
                     "Cannot load this checkpoint. Check its format, context, runtime and available memory."),
            "remote": "Select a resident Qwen3 MoE layer matching a supported MLX layout.",
            "stage": "Select consecutive resident Qwen3-30B-A3B layers with affine 4-bit projections.",
            "attach": "Use a supported Qwen3 MoE layer with affine 4-bit experts.",
            "generate": "Generation failed. Check the vocabulary, context and available memory.",
        }.get(request.get("op"), "Model operation failed."))
    finally:
        if model is not None:
            model.close()


if __name__ == "__main__":
    # -I omits the checkout from sys.path. Add only this worker's package root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    with os.fdopen(os.dup(1), "wb") as channel:
        os.dup2(2, 1)
        run(channel, sys.stdin.buffer)
