"""Measure four independent layer checks, gating set reuse and replacement."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import MIB, PERMISSIONS, PLANE, examples, require

PAIRS = 12


def workload(fixtures):
    # Check dynamic routing, fixed routing and the exact reverse of each
    # fixed input first. The timer series then alternates prompts.
    cases = []
    for dynamic, fixed in (fixtures[:2], fixtures[2:]):
        reverse = {k: list(reversed(v)) for k, v in fixed["route"].items()}
        cases.extend([dynamic, fixed, dict(fixed, route=reverse)])
    return cases + [fixtures[1 if i % 2 == 0 else 3] for i in range(PAIRS)]


def execute(args, layer, packed, cases):
    cmd = [args.binary.resolve(), "--model", args.model.resolve(), *PERMISSIONS,
           "--layer", str(layer), "--cache-mib", "64", "--repeat", "2", "--emit-output"]
    if packed:
        cmd.append("--pack-gates")
    data = "".join(json.dumps(item, allow_nan=False) + "\n" for item in cases)
    run = subprocess.run(cmd, input=data, text=True, stdout=subprocess.PIPE,
                         timeout=120, check=True)
    records = [json.loads(line) for line in run.stdout.splitlines()]
    require(len(records) == 2 * len(cases), "Incomplete output.")
    old = set()
    seen = set()
    for i, result in enumerate(records):
        row, repeat = divmod(i, 2)
        case = cases[row]
        route = case.get("route", result["router"])
        require((result["layer"], result["row"], result["pass"], result["packed"]) ==
                (layer, row, repeat, packed), "Unexpected output identity.")
        require(route["ids"] == result["used"]["ids"] and
                all(abs(a-b) < 1e-7 for a, b in zip(route["weights"], result["used"]["weights"], strict=True)),
                "Routing changed.")
        if repeat:
            require(result["output"] == records[i-1]["output"], "Warm repeat changed the output.")
        selected = set(route["ids"])
        fresh = len(selected - seen)
        seen.update(selected)
        upload = packed and selected != old
        evictions = 16 if upload and old else 0
        old = selected
        misses = fresh + 16 * upload if packed else 3 * fresh
        resident = (len(seen) + 16 if packed else 3 * len(seen)) * PLANE
        stats = result["cache"]
        require(result["packed_upload"] == upload and stats["budget_mib"] == 64
                and stats["packed_bytes"] == 16 * PLANE * packed
                and stats["resident_bytes"] == resident <= 64*MIB
                and stats["misses"] == misses and stats["hits"] == 24 - misses
                and stats["evictions"] == evictions and stats["bytes_read"] == misses*PLANE,
                "Unexpected retained or transferred projection bytes.")
        require(result["metal_waits"] == (9 if packed else 25)
                and result["sync_points"] == (10 + upload if packed else 25),
                "Unexpected synchronization count.")
    return records


def norm_diff(a, b):
    import numpy as np
    x, y = (np.asarray(v, dtype=np.float64) for v in (a, b))
    require(x.shape == y.shape == (2048,) and np.all(np.isfinite(x)) and np.all(np.isfinite(y)),
            "Invalid MoE vectors.")
    return float(np.linalg.norm(x-y) / np.linalg.norm(y))


def compare(args):
    import mlx.core as mx
    fixtures = examples(args.model, 4)
    mx.clear_cache()
    rows = []
    times = {"changed": [], "reused": []}
    peaks = {"serial": [], "packed": []}
    for layer, references in enumerate(fixtures):
        cases = workload(references)
        # Separate processes are run sequentially. Alternate the first method
        # by layer to avoid always giving one method the first file reads.
        methods = (False, True) if layer % 2 == int(args.reverse) else (True, False)
        runs = {packed: execute(args, layer, packed, cases) for packed in methods}
        for packed, records in runs.items():
            peaks["packed" if packed else "serial"].append(max(r["process_peak_bytes"] for r in records))
        for i, (serial, packed) in enumerate(zip(runs[False], runs[True], strict=True)):
            row, repeat = divmod(i, 2)
            ref = cases[row]["reference"]
            require(serial["router"] == packed["router"], "Router changed between methods.")
            delta = norm_diff(packed["output"], serial["output"])
            require(delta <= 1e-4, "Packed path deviated from serial.")
            for result in (serial, packed):
                rel = norm_diff(result["output"], ref["output"])
                cmp = result["comparison"]
                require(abs(cmp["relative_l2"] - rel) <= 1e-6 and
                        cmp["top8_agree"] == len(set(result["router"]["ids"]) & set(ref["ids"])),
                        "Independent reference verification failed.")
                if "route" in cases[row]:
                    require(rel <= 0.01 and cmp["cosine"] >= 0.9999, "Fixed route mismatch.")
            if row < 6 and not repeat:
                mode = ("routed", "fixed", "reversed")[row % 3]
                if mode == "reversed":
                    for run in runs.values():
                        require(norm_diff(run[i]["output"],run[i-2]["output"]) < 1e-5,
                                "Output changed beyond tolerance when reversing expert order.")
                rows.append(dict(layer=layer, prompt=row//3, mode=mode, serial=serial["comparison"],
                                 packed=packed["comparison"], packed_vs_serial_l2=delta))
            if row >= 6:
                kind = "changed" if packed["packed_upload"] else "reused"
                times[kind].append(dict(layer=layer, pair=row-6, repeat=repeat,
                                        serial_ms=serial["elapsed_ms"], packed_ms=packed["elapsed_ms"],
                                        packed_bytes_read=packed["cache"]["bytes_read"],
                                        serial_bytes_read=serial["cache"]["bytes_read"]))
    summary = {}
    for kind, samples in times.items():
        if samples:
            summary[kind] = dict(count=len(samples), packed_wins=sum(s["packed_ms"] < s["serial_ms"] for s in samples),
                                 serial_ms=median(s["serial_ms"] for s in samples),
                                 packed_ms=median(s["packed_ms"] for s in samples))
    dynamic = [r for r in rows if r["mode"] == "routed"]
    matched = sum(r["serial"]["top8_agree"] == 8 for r in dynamic)
    return dict(layout="Qwen3-30B-A3B-4bit-G64", layers=4, budget_mib=64, reverse=args.reverse,
                dependencies={p:version(p) for p in ("mlx","mlx-lm","tokenizers","numpy")},
                mlx_peak_bytes=mx.get_peak_memory(), process_peak_bytes=peaks,
                top8_matches=matched, dynamic_rows=len(dynamic), comparisons=rows,
                median_ms=summary, observations=times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse", action="store_true", help="Reverse execution order within each layer")
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    for flag in PERMISSIONS:
        parser.add_argument(flag, action="store_true", required=True)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    report = compare(args)
    print(json.dumps(report, allow_nan=False, indent=2))
    if report["top8_matches"] != report["dynamic_rows"]:
        raise SystemExit("Some dynamic route sets differ from MLX. Inspect the report.")


if __name__ == "__main__":
    main()
