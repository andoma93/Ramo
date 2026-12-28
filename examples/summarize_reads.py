"""Check and summarize a merged expert_stability.py --read-counters schedule."""

import argparse
import csv
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_stability import combine


def summarize(rows, reference):
    """Check all schedules and budgets before returning any measurements."""
    runs = {}
    shape = None
    if len(reference) != 12:
        raise ValueError("Expected 12 reference replies.")
    for row in rows:
        record = row.copy()
        name = record.pop("run")
        if record.pop("comparable") != "1":
            raise ValueError("Unverified outputs in the merged data.")
        plan = tuple(record[key] for key in ("sdk", "policy", "active_mib", "native", "mapped_layers",
                                              "packed", "direct_groups", "dynamic_reserve", "reserve_round",
                                              "prefill_guard", "tokens"))
        if shape is None:
            shape = plan
        if plan != shape or record["native"] != "1" or int(record["bypassed"]):
            raise ValueError("Use the same active budget and native layout throughout.")
        runs.setdefault(name, []).append(record)
    if not runs:
        raise ValueError("Expected at least one measured schedule.")
    # Verify both within the new dataset and against the older, narrower schema.
    for row in combine(runs.items()):
        index = int(row["step"])
        if (len(runs[row["run"]]) != len(reference) or row["comparable"] != 1
                or any(row[key] != reference[index][key] for key in
                       ("case", "prompt", "prompt_tokens", "tokens", "token_sha256"))):
            raise ValueError(f"Different schedule or token IDs in {row['run']} at step {index}.")
    return [metrics(name, records) for name, records in runs.items()]


def metrics(name, rows):
    options = {(r["readers"], r["split_min"], r["cost_aware"], r.get("read_policy", "rows"),
                r.get("hint_window", "0")) for r in rows}
    if len(options) != 1:
        raise ValueError("Read settings changed during a run.")
    readers, split, cost, policy, window = options.pop()
    if (readers not in ("1", "2", "4") or not 1 <= int(split) <= 8 or cost not in ("0", "1")
            or policy not in ("rows", "projections", "adaptive") or (readers == "1" and policy != "rows")
            or window not in ("0", "2048", "4096", "8192")
            or any(int(r["decode_ns"]) <= 0 or int(r["decode_read_bytes"]) < 0
                   or int(r["decode_cpu_ns"]) < 0 or int(r["decode_copy_bytes"]) < 0
                   or any(not 0 < float(r[k]) < math.inf for k in ("elapsed_ms", "ttft_ms", "gap_p95_ms"))
                   or (split == "8" and int(r["overlap_batches"]))
                   or (cost == "0" and int(r["cost_saves"])) for r in rows)):
        raise ValueError("Missing or inconsistent read measurements.")

    def total(key):
        return sum(int(r[key]) for r in rows)

    tokens = total("tokens")
    gaps = tokens - len(rows)
    reads, copies = total("decode_read_bytes"), total("decode_copy_bytes")
    rates = [(int(r["tokens"]) - 1) * 1e9 / int(r["decode_ns"]) for r in rows]
    result = dict(run=name, readers=readers, split_min=split, cost_aware=cost, read_policy=policy, hint_window=window,
                  decode_tps=round(gaps * 1e9 / total("decode_ns"), 3), min_tps=round(min(rates), 3),
                  reached_35=sum(x >= 35 for x in rates),
                  generation_tps=round(tokens * 1000 / sum(float(r["elapsed_ms"]) for r in rows), 3),
                  ttft_ms=round(median(float(r["ttft_ms"]) for r in rows), 2),
                  p95_gap_ms=round(median(float(r["gap_p95_ms"]) for r in rows), 2),
                  cpu_ms_per_gap=round(total("decode_cpu_ns") / gaps / 1e6, 3),
                  read_mib_per_gap=round(reads / gaps / 2**20, 3),
                  copy_mib_per_gap=round(copies / gaps / 2**20, 3),
                  read_per_copy=round(reads / copies, 4) if copies else None)
    for count in range(1, 8):
        prefix = f"mixed_{count}_"
        for r in rows:
            samples, duration = int(r[prefix + "count"]), int(r[prefix + "ns"])
            if samples < 0 or duration < 0 or bool(samples) != bool(duration):
                raise ValueError("Invalid layer timings.")
        n = total(prefix + "count")
        result[prefix + "count"] = n
        result[prefix + "us"] = round(total(prefix + "ns") / n / 1000, 2) if n else None
    stages = ("queue", "advice", "copy", "submit", "wait")
    if "decode_queue_calls" in rows[0]:
        for r in rows:
            if not (r["decode_queue_calls"] == r["decode_wait_calls"] == r["decode_submit_calls"]):
                raise ValueError("Incomplete async decode intervals.")
            if int(r["decode_copy_bytes"]) and not int(r["decode_copy_calls"]):
                raise ValueError("Missing native copy timings.")
        for stage in stages:
            prefix = f"decode_{stage}_"
            for r in rows:
                calls, ns = int(r[prefix + "calls"]), int(r[prefix + "ns"])
                if calls < 0 or ns < 0 or (not calls and ns):
                    raise ValueError("Invalid decode intervals.")
            n = total(prefix + "calls")
            result[stage + "_calls"] = n
            result[stage + "_us"] = round(total(prefix + "ns") / n / 1000, 3) if n else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("merged", type=Path, help="Output of compare_stability.py for one schedule")
    parser.add_argument("reference", type=Path, help="First 12 rows of a verified reference CSV")
    args = parser.parse_args()
    with args.merged.open(newline="") as data, args.reference.open(newline="") as original:
        try:
            rows = summarize(csv.DictReader(data), list(csv.DictReader(original))[:12])
        except (ValueError, KeyError, TypeError, ZeroDivisionError) as error:
            parser.error(str(error))
    output = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator="\n")
    output.writeheader()
    output.writerows(rows)


if __name__ == "__main__":
    main()
