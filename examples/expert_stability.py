"""Profile one local MLX configuration per process on fixed public inputs."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

# Use the same sampler for both SDK wheels, including pre-instrumentation builds.
sys.path.append(str(Path(__file__).resolve().parents[1] / "sdk" / "ramo"))
from _macos_io import delta, snapshot


PROMPTS = (
    "The capital of Italy is",
    "The largest planet in the Solar System is",
    "Water freezes at zero degrees Celsius and boils at",
    "Write a Python function that returns all prime numbers smaller than n.\n\ndef primes(n):\n",
    "At sunrise, the lighthouse keeper opened the logbook and found a note in unfamiliar handwriting. It read",
)
PARAGRAPH = ("The observatory records the direction of the wind, the height of the tide and the time "
             "of sunrise. The night shift checks every instrument and records missing observations. ")
CHANGES = PROMPTS + (
    "Explain in simple terms why the Moon looks different throughout the month.",
    "Una ricetta per fare il pane in casa inizia con",
    "A bicycle travels 36 kilometers in two hours. Its average speed is",
    "SELECT category, COUNT(*) AS frequency FROM events GROUP BY",
    "A botanist comparing mosses and ferns will notice that",
    "Translate into French: The wooden gate opens onto a small garden.",
    "Give three steps for tracing a slow database query. First,",
)
HELD_OUT = (
    "An architect designing a quiet reading room should consider",
    "In italiano, la differenza tra un vulcano attivo e uno spento è",
    "A train leaves at noon and travels 90 kilometers at 60 kilometers per hour. It arrives at",
    "Complete this Rust function.\nfn sum_even(values: &[i32]) -> i32 {\n",
    "The lighthouse sent its last signal before dawn. Three miles away,",
    "Provide three ways a small shop can reduce packaging waste. First,",
    "Translate into Spanish: My grandmother always keeps a notebook in her kitchen.",
    "Name two differences between a violin and a cello. The first is",
    "A table orders has columns id, city and amount. Write a query for total sales per city.\nSELECT",
    "In chess, a knight on the edge of the board can",
    "Explain to a child how a rainbow forms. A rainbow appears when",
    "Here is an example of a Python generator for Fibonacci numbers.\n\ndef fibonacci():\n",
)


def decode_stats(model, adaptive=False):
    values = dict(route_groups=0, route_hits=0, route_retries=0, prefetch_hints=0, prefetch_matches=0)
    for key in ("_router", "_predictor"):
        component = getattr(model, key, None)
        if component is not None:
            values.update(component.stats())
    if adaptive:
        values.update(spec_attempts=0, spec_proposed=0, spec_accepted=0, spec_rejected=0,
                      auto_routed=0, auto_prefetched=0, auto_fused=0, auto_switches=0,
                      topic_requests=0, topic_demotions=0, topic_promotions=0)
        if hasattr(model, "decode_stats"):
            values.update(model.decode_stats())
        values.update(mapped_routes=0, mixed_routes=0, low_routes=0)
        if hasattr(model, "storage_stats"):
            values.update(model.storage_stats())
    return values


def schedule(repeats, long_tokens):
    for index in range(3):
        yield ("first" if not index else "switch"), index
        for _ in range(repeats):
            yield "repeat", index
    for index in (0, 1, 2):
        yield "return", index
    for index in (3, 4):
        yield "new", index
    if long_tokens:
        yield "long", 5


def options(policy):
    if policy == "resident":
        return {}
    name, separator, value = policy.partition("-")
    if separator and value.isdecimal():
        size = int(value)
        if name == "fixed" and 1 <= size <= 48:
            return dict(stream=True, resident_layers=size)
        if name in ("sync", "async", "plain", "adaptive", "adaptive_async") and 32 <= size <= 65536:
            config = dict(stream=True, expert_cache_mib=size, async_experts=name in ("async", "adaptive_async"))
            if name in ("adaptive", "adaptive_async"):
                config["adaptive_cache"] = True
            return config
    raise ValueError("Choose fixed-N, sync-MiB, async-MiB, plain-MiB, adaptive-MiB, adaptive_async-MiB or resident.")


def percentile(values, fraction):
    """Nearest rank, including tail stalls on short generations."""
    return sorted(values)[math.ceil(len(values) * fraction) - 1]


def measure(model, prompt, limit, timer):
    advice = getattr(model, "_advice", None)
    count = advice.submissions if advice else 0
    before = model.expert_cache_stats()
    calls = timer[0]
    ticks, ids = [], []
    start = snapshot()
    for token in model.tokens(prompt, limit):
        ticks.append(time.monotonic_ns())
        ids.append(token)
        if len(ids) == 1:
            first = snapshot()
            reading = timer[0]
    end = snapshot()
    if len(ids) < 2:
        raise ValueError("Too few tokens for a decode comparison.")
    gaps = [(b - a) / 1e6 for a, b in zip(ticks, ticks[1:])]
    after = model.expert_cache_stats()
    stats = {k: after[k] - before[k] if k in before else None
             for k in ("hits", "misses", "bypassed", "evictions", "overlap_batches")}
    io = delta(first, end)
    early = delta(start, first)
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    return dict(prompt_tokens=len(prompt), tokens=len(ids), token_sha256=digest,
                ttft_ms=round((ticks[0] - start["monotonic_ns"]) / 1e6, 3),
                elapsed_ms=round((end["monotonic_ns"] - start["monotonic_ns"]) / 1e6, 3),
                decode_tps=round(1000 * len(gaps) / sum(gaps), 4),
                gap_p50_ms=round(percentile(gaps, 0.50), 3), gap_p95_ms=round(percentile(gaps, 0.95), 3),
                gap_max_ms=round(max(gaps), 3), late_gaps=sum(gap > 1000 / 28 for gap in gaps),
                first_read_bytes=early["disk_read_bytes"], decode_read_bytes=io["disk_read_bytes"],
                decode_pageins=io["pageins"], decode_cpu_ns=io["cpu_ns"],
                first_gather_ms=round((reading - calls) / 1e6, 3),
                decode_gather_ms=round((timer[0] - reading) / 1e6, 3),
                hints=advice.submissions - count if advice else 0,
                pressure_before=start["pressure_level"], pressure_after=end["pressure_level"],
                file_backed_before=start["system_file_backed_bytes"], file_backed_after=end["system_file_backed_bytes"],
                footprint_after=end["footprint_bytes"], mlx_peak=model.peak_bytes(), **stats)


def timed(original, timer):
    def wrapper(*args, **kwargs):
        start = time.monotonic_ns()
        try:
            return original(*args, **kwargs)
        finally:
            timer[0] += time.monotonic_ns() - start
    return wrapper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--policy", required=True,
                        help="fixed-N, sync-MiB, async-MiB, plain-MiB, adaptive-MiB, adaptive_async-MiB or resident")
    schedule_options = parser.add_mutually_exclusive_group()
    schedule_options.add_argument("--changes", action="store_true",
                        help="Use 12 distinct prompts once each, replacing the repeat and long schedule")
    schedule_options.add_argument("--held-out", action="store_true", help="Use the second set of 12 prompts")
    parser.add_argument("--device-routing", action="store_true")
    parser.add_argument("--predictive-prefetch", action="store_true")
    parser.add_argument("--fused-experts", action="store_true")
    parser.add_argument("--experimental-metal", action="store_true", help="Enable all three decode experiments")
    parser.add_argument("--adaptive-metal", action="store_true", help="Combine topic, speculation and path selection")
    parser.add_argument("--topic-cache", action="store_true")
    parser.add_argument("--speculative", action="store_true")
    parser.add_argument("--automatic", action="store_true")
    parser.add_argument("--mapped-layers", type=int, default=0)
    parser.add_argument("--native-metal", action="store_true")
    parser.add_argument("--mixed-experts", type=Path)
    parser.add_argument("--decode-counters", action="store_true", help="Add per-reply decode experiment counters")
    parser.add_argument("--cpu", action="store_true", required=True)
    parser.add_argument("--gpu", action="store_true", required=True)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--long-tokens", type=int, default=256, help="Final prompt length or zero to omit it")
    args = parser.parse_args()
    if (not 2 <= args.tokens <= 128 or not 1 <= args.repeats <= 20 or
            not 0 <= args.long_tokens <= 2048 - args.tokens):
        parser.error("Use 2–128 tokens, 1–20 repeats and at most 2048 tokens of total context.")
    kwargs = options(args.policy)
    config = dict(device=args.device_routing or args.experimental_metal,
                  prefetch=args.predictive_prefetch or args.experimental_metal,
                  fused=args.fused_experts or args.experimental_metal)
    adaptive = dict(topic=args.topic_cache or args.adaptive_metal,
                    speculative=args.speculative or args.adaptive_metal,
                    automatic=args.automatic or args.adaptive_metal)
    if any(adaptive.values()):
        if any(config.values()):
            parser.error("Choose either fixed or adaptive Metal options.")
        config["fused"] = True
    storage = bool(args.mapped_layers or args.native_metal or args.mixed_experts)
    if storage and (any(config.values()) or (args.mixed_experts and (args.native_metal or args.mapped_layers))):
        parser.error("Choose either mixed precision, mapped/native experts or a previous Metal option.")
    if (storage or any(config.values())) and not kwargs.get("expert_cache_mib"):
        parser.error("Decode experiments require a global cache.")
    if storage or any(config.values()):
        args.decode_counters = True
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")
    from ramo._mlx import MLXBackend, _CachedExperts, _MappedExperts
    from importlib.metadata import version
    if snapshot()["pressure_level"] != 1:
        raise SystemExit("Expected normal macOS memory pressure.")
    timer = [0]
    # The benchmark alone wraps these calls. Each gather finishes before
    # a layer can return. Async time can overlap the rest of the forward.
    _CachedExperts._read = timed(_CachedExperts._read, timer)
    _MappedExperts._select = timed(_MappedExperts._select, timer)
    start = time.monotonic_ns()
    model = MLXBackend(args.model.resolve(), 2048, **kwargs)
    try:
        if args.mixed_experts:
            model.mixed_decode(args.mixed_experts.resolve(strict=True))
        elif storage:
            model.accelerate(mapped_layers=args.mapped_layers, native=args.native_metal)
        elif any(adaptive.values()):
            model.adaptive_decode(**adaptive)
        elif any(config.values()):
            model.experimental_decode(**config)
        load_ms = round((time.monotonic_ns() - start) / 1e6, 3)
        if args.policy.startswith("plain-"):
            model._advice.enabled = False
        prompts = HELD_OUT if args.held_out else CHANGES if args.changes else PROMPTS
        inputs = [model.encode(p) for p in prompts]
        if args.long_tokens and not (args.changes or args.held_out):
            text = "".join(f"Entry {i}. {PARAGRAPH}" for i in range(100))
            inputs.append(model.encode(text)[:args.long_tokens])
        reference = {}
        rows = []
        release = version("ramo-sdk")
        plan = ([("switch" if i else "first", i) for i in range(len(inputs))] if args.changes or args.held_out
                else schedule(args.repeats, args.long_tokens))
        for step, (case, index) in enumerate(plan):
            if snapshot()["pressure_level"] != 1:
                raise SystemExit("Stopped under memory pressure.")
            before = decode_stats(model, True) if args.decode_counters else None
            result = measure(model, inputs[index], args.tokens, timer)
            if result["token_sha256"] != reference.setdefault(index, result["token_sha256"]):
                raise SystemExit("Repeated prompt changed output. Discard these results.")
            row = dict(sdk=release, policy=args.policy, step=step, case=case, prompt=index,
                       load_ms=load_ms, active_mib=getattr(model, "active_cache_mib",
                                                         kwargs.get("expert_cache_mib", "")), **result)
            if args.held_out:
                row["case"] = "held_" + case
            if before is not None:
                row.update({name: int(value) for name, value in config.items()})
                row.update(adaptive=int(all(adaptive.values())))
                row.update({name: int(value) for name, value in adaptive.items()})
                mixed = getattr(model, "_mixed", None)
                row.update(mapped_layers=args.mapped_layers, native=int(args.native_metal),
                           cold_bits=mixed.bits if mixed else 0, hot_count=mixed.hot if mixed else 0)
                row.update({key: value - before[key] for key, value in decode_stats(model, True).items()})
            rows.append(row)
    finally:
        model.close()
    # A stopped worker must not leave a partial schedule that looks complete.
    output = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator="\n")
    output.writeheader()
    output.writerows(rows)


if __name__ == "__main__":
    main()
