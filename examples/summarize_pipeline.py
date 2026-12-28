"""Compare saved full-model schedules without loading the model or contacting peers."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parallel_banks import check_run, choose


def compare(control, candidate):
    budget = control["cache_mib"]
    check_run(control, budget)
    check_run(candidate, budget)
    if control["name"] != "local":
        raise ValueError("Use the sequential local control for the same cache size.")
    rows = candidate["results"]
    total = candidate["wall_s"] + candidate["upload_s"]
    return {
        "kind": candidate["kind"], "mode": candidate["name"], "cache_mib": budget,
        "tokens": candidate["tokens"], "calls": candidate["calls"],
        "wall_s": candidate["wall_s"], "upload_s": candidate["upload_s"],
        "aggregate_tps": candidate["aggregate_tps"], "including_upload_tps": candidate["tokens"] / total,
        "change_pct": (control["wall_s"] / total - 1) * 100,
        "median_decode_tps": median((r["tokens"] - 1) * 1e9 / r["decode_ns"] for r in rows),
        "median_first_ms": median(r["first_ms"] for r in rows),
        "median_end_ms": median(r["elapsed_ms"] for r in rows),
        "exchange_ms": candidate["exchange_ms"], "overlap_ms": candidate["overlap_ms"],
        "throughput_choice": choose(control, candidate, budget),
        "latency_choice": choose(control, candidate, budget, goal="latency"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        control = json.loads(args.control.read_text())
        rows = [compare(control, control)]
        rows.extend(compare(control, json.loads(path.read_text())) for path in args.candidates)
    except (OSError, KeyError, TypeError, OverflowError, ValueError):
        parser.error("Use complete, comparable pipeline JSON files from this SDK and one cache budget.")
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    main()
