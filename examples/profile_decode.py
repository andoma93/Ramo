"""Profile one local cached Qwen3 process at a time, with optional diagnostic barriers."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack, nullcontext
import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expert_stability import PROMPTS, snapshot, delta

MODES = ("natural", "traced", "sync")
TIMERS = ("layer", "route", "gather", "submit", "indices_eval", "output_eval")
DETAIL = ("calls", "active", "misses", "bypassed", "gathers", "logical_bytes", "submits") + tuple(
    name + suffix for name in TIMERS for suffix in ("_ns", "_thread_ns"))
FIELDS = ("kind", "mode", "repetition", "phase", "interval", "layer", "prompt_id", "prompt_tokens",
          "tokens", "token_sha256", "budget_mib", "async_experts", "mlx", "mlx_lm",
          "wall_ns", "thread_ns", "process_ns", "disk_read_bytes", "pageins", "pressure",
          "footprint_bytes", "mlx_peak_bytes", "natural_wall_ns", "delta_wall_ns", *DETAIL)


def tick():
    return time.monotonic_ns(), time.thread_time_ns()


def charge(dst, name, start):
    wall, cpu = tick()
    dst[name + "_ns"] += wall - start[0]
    dst[name + "_thread_ns"] += cpu - start[1]


class Trace:
    """Track work on the calling thread and the joined cache reader separately."""

    def __init__(self, mx, sync):
        self.mx, self.sync = mx, sync
        self.interval = 0
        self.layers = defaultdict(Counter)
        self.active = None

    @contextmanager
    def install(self, cached, cache, mapped):
        call, resolve = cached.__call__, cache.resolve
        reader, run, bypass = cached._read, cached._run, mapped._select

        def evaluate(dst, name, tensor):
            start = tick()
            self.mx.eval(tensor)
            charge(dst, name, start)

        def layer(bank, x, indices):
            start = tick()
            phase = "decode" if self.interval else (
                "first" if indices.size == indices.shape[-1] else "prefill")
            dst = self.layers[self.interval, phase, bank.layer]
            self.active = dst, start
            dst["calls"] += 1
            try:
                if self.sync:
                    evaluate(dst, "indices_eval", indices)
                value = call(bank, x, indices)
                if self.sync:
                    evaluate(dst, "output_eval", value)
                return value
            finally:
                charge(dst, "layer", start)
                self.active = None

        def lookup(pool, layer, ids, *args, **kwargs):
            dst, start = self.active
            charge(dst, "route", start)
            dst["active"] += len(ids)
            result = resolve(pool, layer, ids, *args, **kwargs)
            if result is None:
                dst["bypassed"] += len(ids)
            return result

        def gather(method, bank, ids):
            # Async resolves join the reader before the layer exits. The
            # reader owns these counters and only touches its current bucket.
            dst, _ = self.active
            start = tick()
            result = method(bank, ids)
            charge(dst, "gather", start)
            dst["gathers"] += 1
            dst["logical_bytes"] += len(ids) * bank.size
            if method is reader:
                dst["misses"] += len(ids)
            return result

        def build(bank, x, mapping):
            dst, _ = self.active
            start = tick()
            result = run(bank, x, mapping)
            charge(dst, "submit", start)
            dst["submits"] += 1
            return result

        with ExitStack() as stack:
            for cls, attr, fn in (
                (cached, "__call__", layer), (cache, "resolve", lookup),
                (cached, "_read", lambda bank, ids: gather(reader, bank, ids)),
                (mapped, "_select", lambda bank, ids: gather(bypass, bank, ids)),
                (cached, "_run", build),
            ):
                stack.enter_context(patch.object(cls, attr, fn))
            yield

    def aggregate(self):
        phases = defaultdict(Counter)
        intervals = defaultdict(Counter)
        for (interval, phase, layer), counts in self.layers.items():
            phases[phase, layer].update(counts)
            intervals[interval].update(counts)
        return phases, intervals


def sample():
    values = snapshot()
    values["thread_ns"] = time.thread_time_ns()
    if values["pressure_level"] != 1:
        raise RuntimeError("Profiling requires normal macOS memory pressure.")
    return values


def duration(a, b):
    diff = delta(a, b)
    return dict(wall_ns=diff["elapsed_ns"], thread_ns=b["thread_ns"]-a["thread_ns"],
                process_ns=diff["cpu_ns"], disk_read_bytes=diff["disk_read_bytes"],
                pageins=diff["pageins"], pressure=b["pressure_level"], footprint_bytes=b.get("footprint_bytes"))


def digest(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def detail(counts):
    return {key: counts[key] for key in DETAIL}


def measure(model, prompt, limit, trace=None):
    points, tokens = [sample()], []
    for token in model.tokens(prompt, limit):
        points.append(sample())
        tokens.append(token)
        if trace:
            trace.interval = len(tokens)
    end = sample()
    if len(tokens) != limit:
        raise RuntimeError("Output ended early. Choose a shorter run.")
    rows = []
    for phase, a, b in (("ttft", points[0], points[1]), ("decode", points[1], points[-1]),
                        ("tail", points[-1], end), ("total", points[0], end)):
        rows.append(dict(kind="phase", phase=phase, **duration(a, b)))
    rows[-1]["mlx_peak_bytes"] = model.peak_bytes()
    layers, steps = trace.aggregate() if trace else ({}, {})
    for index, (a, b) in enumerate(zip(points, points[1:])):
        timing = detail(steps[index]) if trace else {}
        rows.append(dict(kind="interval", phase="decode" if index else "ttft",
                         interval=index, **duration(a, b), **timing))
    for (phase, layer), counts in sorted(layers.items()):
        rows.append(dict(kind="layer", phase=phase, layer=layer, **detail(counts)))
    return digest(tokens), rows


def capture_step(model, prompt, limit, mlx, output):
    """Capture only the step between the first and second emitted tokens."""
    stream = model.tokens(prompt, limit)
    metal = mlx.mx.metal
    if not callable(getattr(metal, "start_capture", None)) or not callable(getattr(metal, "stop_capture", None)):
        raise RuntimeError("The installed MLX build lacks Metal capture support.")
    try:
        ids = [next(stream)]
        mlx.mx.synchronize(mlx.generation_stream)
        metal.start_capture(str(output))
        try:
            ids.append(next(stream))
            mlx.mx.synchronize(mlx.generation_stream)
        finally:
            metal.stop_capture()
        ids.extend(stream)
    finally:
        stream.close()
    if len(ids) != limit or not output.exists():
        raise RuntimeError("Metal capture did not complete.")
    return digest(ids)


def check_space(output, budget_mib, layers):
    # Metal can record the same shared tables on each resource binding.
    # Assume eight snapshots per layer and reserve another 8 GiB for the
    # system and unrelated buffers. This is a preflight, not a byte limit.
    estimate = 8 * layers * budget_mib * 1024**2 + 8 * 1024**3
    if shutil.disk_usage(output.parent).free < estimate:
        raise RuntimeError("Insufficient space for Metal capture. Try --expert-cache-mib 32 "
                           "or omit --capture and run the timing diagnostics alone.")


def run(args, mode):
    if mode == "capture":
        os.environ["MTL_CAPTURE_ENABLED"] = "1"
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")
    from ramo import _mlx as mlx
    if not hasattr(mlx, "_cached_decode"):
        raise RuntimeError("Use the matching Ramo SDK with single-step cached decode.")
    sample()
    model = mlx.MLXBackend(args.model.resolve(), 2048, stream=True,
                            expert_cache_mib=args.expert_cache_mib, async_experts=args.async_experts)
    reference, results = None, []
    try:
        if mode == "capture":
            check_space(args.capture, args.expert_cache_mib, len(model.model.model.layers))
        prompt = model.encode(PROMPTS[args.prompt])
        info = dict(mode=mode, budget_mib=args.expert_cache_mib, async_experts=int(args.async_experts),
                    prompt_id=args.prompt, prompt_tokens=len(prompt), tokens=args.tokens,
                    mlx=version("mlx"), mlx_lm=version("mlx-lm"))
        for rep in range(-args.warmups, 1 if mode == "capture" else args.repetitions):
            sample()
            if rep < 0:
                ids = list(model.tokens(prompt, args.tokens))
                if len(ids) != args.tokens:
                    raise RuntimeError("Output ended early during warm-up.")
                token_hash, rows = digest(ids), []
            elif mode == "capture":
                token_hash = capture_step(model, prompt, args.tokens, mlx, args.capture)
                rows = [dict(kind="capture")]
            else:
                trace = Trace(mlx.mx, mode == "sync") if mode != "natural" else None
                with (trace.install(mlx._CachedExperts, mlx.GlobalExpertCache, mlx._MappedExperts)
                      if trace else nullcontext()):
                    token_hash, rows = measure(model, prompt, args.tokens, trace)
            sample()
            if reference is not None and token_hash != reference:
                raise RuntimeError("Generated token IDs changed between repetitions.")
            reference = token_hash
            results.extend(dict(**info, repetition=rep, token_sha256=token_hash, **row) for row in rows)
    finally:
        model.close()
    return results


def compare(rows):
    if not rows or len({row["token_sha256"] for row in rows}) != 1:
        raise RuntimeError("Token digests differ. Discard these measurements.")
    base = {(r["repetition"], r["interval"]): int(r["wall_ns"]) for r in rows
            if r["mode"] == "natural" and r["kind"] == "interval"}
    for row in rows:
        if row["kind"] == "interval" and row["mode"] != "natural":
            key = row["repetition"], row["interval"]
            if key not in base:
                raise RuntimeError("Missing natural comparison interval.")
            row["natural_wall_ns"] = base[key]
            row["delta_wall_ns"] = int(row["wall_ns"]) - base[key]


def diagnostic(args):
    # The coordinator does not import MLX or keep any model resident.
    rows = []
    for mode in (*MODES, *(("capture",) if args.capture else ())):
        cmd = [sys.executable, *(["-I"] if sys.flags.isolated else []), "-B", str(Path(__file__).resolve()),
               "--model", str(args.model), "--cpu", "--gpu", "--tokens", str(args.tokens),
               "--prompt", str(args.prompt), "--expert-cache-mib", str(args.expert_cache_mib),
               "--repetitions", str(args.repetitions), "--warmups", str(args.warmups)]
        cmd.extend(["--capture", str(args.capture)] if mode == "capture" else ["--mode", mode])
        if args.async_experts:
            cmd.append("--async-experts")
        child = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE)
        reader = csv.DictReader(child.stdout.splitlines())
        if reader.fieldnames != list(FIELDS):
            raise RuntimeError("Unexpected profiler output.")
        part = list(reader)
        if not part or any(row["mode"] != mode for row in part):
            raise RuntimeError("Incomplete profiler output.")
        rows.extend(part)
    compare(rows)
    return rows


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true", required=True)
    parser.add_argument("--gpu", action="store_true", required=True)
    parser.add_argument("--expert-cache-mib", type=int, default=3240)
    parser.add_argument("--async-experts", action="store_true")
    parser.add_argument("--prompt", type=int, choices=range(len(PROMPTS)), default=0)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=2)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--mode", choices=MODES)
    group.add_argument("--diagnostic", action="store_true", help="Run all three modes in separate processes")
    parser.add_argument("--capture", type=Path, help="Record a private Metal trace of one decode step")
    args = parser.parse_args(argv)
    if not (32 <= args.expert_cache_mib <= 65536 and 2 <= args.tokens <= 128
            and 0 <= args.warmups <= 3 and 1 <= args.repetitions <= 8):
        parser.error("Choose 32–65536 MiB, 2–128 tokens, 0–3 warm-ups and 1–8 repetitions.")
    if args.capture and (args.mode or not args.capture.is_absolute() or args.capture.suffix != ".gputrace"
                         or args.capture.exists() or args.capture.is_symlink() or not args.capture.parent.is_dir()):
        parser.error("Use a new absolute .gputrace destination with no explicit --mode.")
    return args


def main():
    args = parse()
    rows = diagnostic(args) if args.diagnostic else run(args, "capture" if args.capture else args.mode or "natural")
    writer = csv.DictWriter(sys.stdout, FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
