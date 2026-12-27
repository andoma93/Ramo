"""Time a native streamed MLX worker on changed prompts and immediate warm replays."""

import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
import csv
from importlib.metadata import version
import importlib.util
import mmap
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expert_stability import CHANGES, HELD_OUT
from profile_decode import charge, digest, duration, sample, tick


HERE = Path(__file__).resolve().parent
BASE = ("loads", "copied_bytes", "reader_ns", "reader_thread_ns")
PROBE = ("advice_ns", "touch_ns", "touch_thread_ns", "copy_ns", "copy_thread_ns",
         "route_eval_ns", "output_eval_ns", "layers")
METAL = ("gpu_route_ns", "gpu_output_ns", "gpu_route_buffers", "gpu_output_buffers",
         "gpu_covered_ns", "gpu_duplicates", "gpu_missing")
FIELDS = ("mode", "set", "prompt", "case", "interval", "phase", "tokens", "token_sha256",
          "active_mib", "wall_ns", "disk_read_bytes", "pageins", "pressure", "process_ns",
          "thread_ns", "footprint_bytes", *BASE, *PROBE, "sdk", "budget_mib", "mapped_layers")


def reference(held_out, tokens):
    """Use only the original hybrid schedule, independently of the measured cache state."""
    suffix, run = ("held", "h_hybrid") if held_out else (
        ("long", "l_hybrid") if tokens == 128 else ("changes", "a_hybrid"))
    with (HERE / "results" / f"streaming-{suffix}-m5.csv").open(newline="") as source:
        rows = [r for r in csv.DictReader(source) if r["run"] == run]
    if (len(rows) != len(CHANGES) or any(
            r["comparable"] != "1" or int(r["tokens"]) != tokens or int(r["prompt"]) != i
            for i, r in enumerate(rows))):
        raise ValueError("Missing or incomplete 0.20.0 hybrid reference.")
    return [r["token_sha256"] for r in rows]


def touch(spans, fresh, page=mmap.PAGESIZE):
    """Fault in each selected source page without materializing another copy of a row."""
    for data, base, width in spans:
        for i in fresh:
            start = base + i * width
            end = start + width
            # mmap slicing returns bytes eagerly. The row can straddle a final
            # partial page even when its size is an exact multiple of page.
            data[start:end:page]
            data[end - 1]


def load_metal(path):
    """Use only the explicitly selected, locally built profiler extension."""
    if version("mlx") != "0.33.0" or version("mlx-metal") != "0.33.0":
        raise RuntimeError("The Metal probe requires MLX and MLX Metal 0.33.0.")
    spec = importlib.util.spec_from_file_location("ramo_stream_metal", path.resolve(strict=True))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.observe


def gpu_stats(spans):
    """Count distinct timestamp pairs and the union of their intervals."""
    seen, counts = set(), Counter()
    for kind, (start, end) in spans:
        if not 0 < start < end:
            counts["gpu_missing"] += 1
        elif (start, end) in seen:
            counts["gpu_duplicates"] += 1
        else:
            seen.add((start, end))
            counts[f"gpu_{kind}_buffers"] += 1
            counts[f"gpu_{kind}_ns"] += end - start
    last = 0
    for start, end in sorted(seen):
        counts["gpu_covered_ns"] += max(0, end - max(start, last))
        last = max(end, last)
    return {key: counts[key] for key in METAL}


class Trace:
    """One reader per worker, joined before the next layer or interval."""

    def __init__(self, probe, metal=None):
        self.metal = metal
        self.spans = []
        self.probe = probe
        self.current = Counter()

    def finish(self):
        counts, self.current = self.current, Counter()
        if self.metal is None:
            return {key: counts[key] for key in (BASE + PROBE if self.probe else BASE)}
        gpu = gpu_stats(self.spans)
        self.spans.clear()
        if not gpu["gpu_covered_ns"]:
            raise RuntimeError("No valid GPU timestamps for this interval.")
        return {key: counts[key] for key in (*BASE, "route_eval_ns", "output_eval_ns", "layers")} | gpu

    @contextmanager
    def install(self, cached, direct, mx):
        original = cached._read

        def read(bank, fresh):
            if bank.native is None or bank.packed_span is not None:
                raise RuntimeError("Profiling requires native reads of original expert planes.")
            counts = self.current
            start = tick()
            if self.probe:
                if bank.advice:
                    bank.advice.submit(bank.spans, fresh)
                charge(counts, "advice", start)
                t = tick()
                touch(bank.spans, fresh)
                charge(counts, "touch", t)
                t = tick()
                bank.native.read(fresh)
                charge(counts, "copy", t)
            else:
                original(bank, fresh)
            charge(counts, "reader", start)
            counts["loads"] += len(fresh)
            counts["copied_bytes"] += len(fresh) * bank.size

        def evaluate(kind, value):
            if self.metal is None:
                mx.eval(value)
            else:
                # The public prompts use at most one prefill plus one final
                # position. There are two markers per layer per forward pass.
                if len(self.spans) >= 2 * 48 * 2:
                    raise RuntimeError("Unexpected number of Metal samples.")
                self.spans.append((kind, self.metal(value)))

        def barriers(call):
            def sync(bank, x, indices):
                counts = self.current
                t = tick()
                evaluate("route", indices)
                charge(counts, "route_eval", t)
                out = call(bank, x, indices)
                t = tick()
                evaluate("output", out)
                charge(counts, "output_eval", t)
                counts["layers"] += 1
                return out
            return sync

        with ExitStack() as stack:
            stack.enter_context(patch.object(cached, "_read", read))
            if self.probe or self.metal is not None:
                for cls in (cached, direct):
                    stack.enter_context(patch.object(cls, "__call__", barriers(cls.__call__)))
            yield


def measure(model, prompt, limit, trace, expected):
    before = model.expert_cache_stats()
    ids, points = [], []
    previous = sample()
    for token in model.tokens(prompt, limit):
        current = sample()
        counts = trace.finish()
        if "layers" in counts and ids and counts["layers"] != 48:
            raise RuntimeError("Expected one visit to each decoder layer per decode interval.")
        points.append(dict(interval=len(ids), phase="decode" if ids else "ttft",
                           **duration(previous, current), **counts))
        previous = current
        ids.append(token)
    sample()
    if len(ids) != limit or digest(ids) != expected:
        raise RuntimeError("Generated token IDs differ from the 0.20.0 reference.")
    after = model.expert_cache_stats()
    if (after["bypassed"] != before["bypassed"] or
            after["misses"] - before["misses"] != sum(r["loads"] for r in points)):
        raise RuntimeError("Incomplete streamed row accounting.")
    return points


def run(args):
    refs = reference(args.held_out, args.tokens)
    texts = HELD_OUT if args.held_out else CHANGES
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")
    from ramo import _mlx as mlx
    from ramo._layout import DirectBank

    sample()
    rows = []
    trace = Trace(args.mode == "probe", load_metal(args.metal_module) if args.mode == "metal" else None)
    info = dict(mode=args.mode, set="held" if args.held_out else "changes",
                tokens=args.tokens, sdk=version("ramo-sdk"), budget_mib=args.expert_cache_mib,
                mapped_layers=args.mapped_layers)
    model = mlx.MLXBackend(args.model.resolve(strict=True), 2048, stream=True,
                           expert_cache_mib=args.expert_cache_mib, async_experts=True, adaptive_cache=True)
    try:
        model.accelerate(mapped_layers=args.mapped_layers, native=True)
        with trace.install(mlx._CachedExperts, DirectBank, mlx.mx):
            for i in args.prompts:
                prompt = model.encode(texts[i])
                for case in ("changed", "warm"):
                    points = measure(model, prompt, args.tokens, trace, refs[i])
                    rows.extend(dict(**info, prompt=i, case=case, token_sha256=refs[i],
                                     active_mib=model.active_cache_mib, **p) for p in points)
    finally:
        model.close()
    return rows


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true", required=True)
    parser.add_argument("--gpu", action="store_true", required=True)
    parser.add_argument("--mode", choices=("native", "probe", "metal"), required=True)
    parser.add_argument("--metal-module", type=Path, help="Trusted local ramo_stream_metal.so for --mode metal")
    parser.add_argument("--tokens", type=int, choices=(32, 128), default=32)
    parser.add_argument("--held-out", action="store_true")
    parser.add_argument("--prompts", type=int, choices=range(len(CHANGES)), nargs="+",
                        default=range(len(CHANGES)))
    parser.add_argument("--expert-cache-mib", type=int, default=6000)
    parser.add_argument("--mapped-layers", type=int, default=3)
    args = parser.parse_args(argv)
    if args.mode == "metal":
        path = args.metal_module
        if not path or path.name != "ramo_stream_metal.so" or path.is_symlink() or not path.is_file():
            parser.error("Choose the local ramo_stream_metal.so built for this MLX environment.")
    elif args.metal_module is not None:
        parser.error("--metal-module is only for --mode metal.")
    if args.tokens == 128 and args.held_out:
        parser.error("Only the initial prompts have a 128-token reference.")
    if len(set(args.prompts)) != len(args.prompts):
        parser.error("Choose distinct prompts. The profiler already repeats each one.")
    if not (0 <= args.mapped_layers <= 47 and 324 * args.mapped_layers + 32 <= args.expert_cache_mib <= 65536):
        parser.error("Leave at least 32 MiB for the pool beyond the selected mapped layers.")
    return args


if __name__ == "__main__":
    args = parse()
    results = run(args)
    fields = FIELDS + METAL if args.mode == "metal" else FIELDS
    output = csv.DictWriter(sys.stdout, fields, lineterminator="\n")
    output.writeheader()
    output.writerows(results)
