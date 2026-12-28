"""Verify one raw expert_stability.py --hint-profile CSV and summarize its batches.

The first phase includes prompt processing and the first generated token.
Means are microseconds per loaded batch, counting skipped advice as zero.
"""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import islice
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_stability import combine


ROW_BYTES = 2_654_208  # Qwen3-30B-A3B, affine 4-bit, group 64
PHASES = ("first", "decode")
REUSE = ("none", "some", "all")


def checked_batches(row, window):
    batches = json.loads(row["hint_batches"])
    if type(batches) is not list:
        raise ValueError("Expected a list of hint batches.")
    seen = set()
    for batch in batches:
        if type(batch) is not list or len(batch) != 8:
            raise ValueError("Invalid hint batch shape.")
        phase, misses, reuse, calls, recent, advised, advice_ns, copy_ns = batch
        if (phase not in PHASES or reuse not in REUSE
                or any(type(n) is not int for n in (misses, calls, recent, advised, advice_ns, copy_ns))
                or not 1 <= misses <= (8 if phase == "decode" else 128) or calls <= 0):
            raise ValueError("Invalid phase, miss count or sample count.")
        key = phase, misses, reuse
        if key in seen:
            raise ValueError("Duplicate hint bucket.")
        seen.add(key)
        loads = calls * misses
        if ((reuse == "none" and recent != 0) or (reuse == "all" and recent != loads)
                or (reuse == "some" and not calls <= recent <= loads - calls)
                or advised != (loads - recent if window else loads)):
            raise ValueError("Inconsistent recent or advised row counts.")
        if copy_ns <= 0 or advice_ns < 0 or bool(advice_ns) != bool(advised):
            raise ValueError("Missing or unexpected hint timings.")
        yield key, Counter(calls=calls, loads=loads, recent=recent, advised=advised,
                           advice_calls=calls if advised else 0, advice_ns=advice_ns, copy_ns=copy_ns)


def verify_totals(row, first, decode):
    total = first + decode
    prefill = int(row["prefill_loads"])
    if (total["loads"] != int(row["misses"]) or not 0 <= prefill <= first["loads"]
            or prefill + int(row["decode_loads"]) != total["loads"]
            or total["loads"] * ROW_BYTES != int(row["copied_bytes"])
            or decode["loads"] * ROW_BYTES != int(row["decode_copy_bytes"])
            or not total["advice_calls"] <= int(row["hints"]) <= 9 * total["advised"]):
        raise ValueError("Inconsistent row, copy or advice totals.")
    for name, value in (("advice_calls", decode["advice_calls"]), ("copy_calls", decode["calls"]),
                        ("advice_ns", decode["advice_ns"]), ("copy_ns", decode["copy_ns"])):
        if int(row["decode_" + name]) != value:
            raise ValueError(f"Inconsistent decode {name}.")
    for phase, counts in zip(PHASES, (first, decode)):
        # Gather is rounded to the nearest microsecond and includes both stages.
        gather_ns = round(float(row[phase + "_gather_ms"]) * 1e6)
        if counts["advice_ns"] + counts["copy_ns"] > gather_ns + 500:
            raise ValueError("Measured intervals exceed gather time.")


def summarize(rows, reference):
    if len(rows) != 12 or len(reference) != 12:
        raise ValueError("Expected 12 measured and 12 reference answers.")
    baseline = rows[0]
    mode, _, budget = baseline["policy"].partition("-")
    if mode not in ("async", "adaptive_async") or not budget.isdecimal() or not 32 <= int(budget) <= 65536:
        raise ValueError("Expected an asynchronous expert cache budget.")
    window = int(baseline["hint_window"])
    if window not in (0, 2048, 4096, 8192):
        raise ValueError("Invalid hint window.")
    settings = ("hint_window", "readers", "read_policy", "split_min", "cost_aware", "mapped_layers",
                "direct_groups", "packed", "dynamic_reserve", "reserve_round", "prefill_guard")
    answers = ("step", "case", "prompt", "prompt_tokens", "tokens", "token_sha256")
    groups = defaultdict(Counter)
    for row, expected in zip(combine([("profile", rows)]), reference, strict=True):
        if (expected["comparable"] != "1" or not row["comparable"]
                or any(row[k] != expected[k] for k in answers)):
            raise ValueError(f"Different schedule or token IDs at step {row['step']}.")
        if (row["native"] != "1" or row["active_mib"] != budget or int(row["bypassed"])
                or any(row[k] != baseline[k] for k in settings)):
            raise ValueError("Expected the requested active cache budget and a fixed native layout.")
        phases = {phase: Counter() for phase in PHASES}
        for (phase, misses, reuse), values in checked_batches(row, window):
            phases[phase].update(values)
            groups[phase, min(misses, 9), reuse].update(values)
        verify_totals(row, phases["first"], phases["decode"])
    if not groups:
        raise ValueError("Expected at least one measured batch.")
    output = []
    for phase in PHASES:
        for misses in range(1, 10):
            for reuse in REUSE:
                group = groups.get((phase, misses, reuse))
                if group:
                    calls = group["calls"]
                    output.append(dict(hint_window=window, phase=phase, misses="9+" if misses == 9 else misses,
                                       reuse=reuse, calls=calls, loads=group["loads"], recent=group["recent"],
                                       advised=group["advised"], advice_calls=group["advice_calls"],
                                       advice_us=round(group["advice_ns"] / calls / 1000, 3),
                                       copy_us=round(group["copy_ns"] / calls / 1000, 3)))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("reference", type=Path, help="Verified CSV with the same first 12 answers")
    args = parser.parse_args()
    try:
        with args.profile.open(newline="") as source, args.reference.open(newline="") as original:
            rows = summarize(list(csv.DictReader(source)), list(islice(csv.DictReader(original), 12)))
    except (OSError, ValueError, TypeError, KeyError, OverflowError, csv.Error) as error:
        parser.error(str(error))
    writer = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
