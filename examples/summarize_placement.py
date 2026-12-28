"""Estimate how much peer exchange time can fit within a measured local run."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_reads import summarize


HERE = Path(__file__).resolve().parent / "results"
PLACEMENTS = {"peer": (0, False), "streamed": (3, False), "prefill": (3, True)}


def work(row, prompt_only):
    """Expected calls and positions for the fixed Qwen3 bank protocol."""
    prefill = int(row["prompt_tokens"]) - 1
    if prompt_only and prefill < 2:
        return 0, 0
    single = 0 if prompt_only else int(row["tokens"])
    return (prefill + 31) // 32 + single, prefill + single


def schedules(paths, transfers):
    """Match both 12-prompt schedules to the reference, route and released lease."""
    if len(transfers) != 2 * len(PLACEMENTS):
        raise ValueError("Expected one upload per placement and schedule.")
    groups = {key: [] for key in PLACEMENTS}
    layout = None
    for name in ("changes", "held"):
        with paths[name].open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        with (HERE / f"decode-{name}-m5.csv").open(newline="") as stream:
            summaries = summarize(rows, list(csv.DictReader(stream))[:12])
        by_name = {r["run"]: r for r in summaries}
        local = [r for r in rows if r["run"] == "rows"]
        if len(local) != 12:
            raise ValueError("Expected a complete local rows control.")
        for arm, (bank, prompt_only) in PLACEMENTS.items():
            remote = [r for r in rows if r["run"] == arm]
            for row in local + remote:
                settings = tuple(row[k] for k in ("sdk", "policy", "active_mib", "mapped_layers", "readers",
                                                   "split_min", "cost_aware", "read_policy", "native"))
                if layout is None:
                    layout = settings
                if settings != layout or settings[3:] != ("3", "4", "1", "0", "rows", "1"):
                    raise ValueError("Use identical four-reader controls for both schedules.")
            matches = [t for t in transfers if t["schedule"] == name and t["run"] == arm]
            if len(remote) != 12 or len(matches) != 1:
                raise ValueError("Missing or duplicate placement data.")
            info = matches[0]
            calls, positions = map(sum, zip(*(work(r, prompt_only) for r in remote)))
            if (info["bank"] != bank or info["prefill_only"] is not prompt_only
                    or info["bank_bytes"] != 324 * 2**20 or info["calls"] != calls
                    or info["sent_bytes"] != 4120 * positions or info["received_bytes"] != 4096 * positions
                    or info["released"] is not True or info["route"]["selected"] is not True
                    or any(not 0 < info[k] < math.inf for k in ("upload_ms", "round_trip_ms"))
                    or not math.isclose(info["decode_tps"], by_name[arm]["decode_tps"], abs_tol=0.0006)):
                raise ValueError("Unverified transfer or inconsistent timing data.")
            groups[arm].append((local, remote, info))
    return groups


def compare(arm, groups):
    local_ms = remote_ms = upload_ms = exchange_ms = 0.0
    calls = wins = replies = 0
    for local, remote, info in groups:
        for a, b in zip(local, remote, strict=True):
            left, right = float(a["elapsed_ms"]), float(b["elapsed_ms"])
            local_ms += left
            remote_ms += right
            wins += right < left
            replies += 1
        calls += info["calls"]
        upload_ms += info["upload_ms"]
        exchange_ms += info["round_trip_ms"]
    # Hold the measured non-exchange work fixed. A nonpositive allowance means
    # even a zero-time request would fail to beat the measured local control.
    allowance = local_ms - (remote_ms - exchange_ms)
    if not calls or not replies or exchange_ms > remote_ms:
        raise ValueError("Expected serialized exchanges within generation time.")
    return dict(run=arm, replies=replies, wins=wins, calls=calls, local_s=round(local_ms / 1000, 3),
                generation_s=round(remote_ms / 1000, 3), with_upload_s=round((remote_ms + upload_ms) / 1000, 3),
                exchange_ms_per_call=round(exchange_ms / calls, 3),
                break_even_ms_per_call=round(allowance / calls, 3) if allowance > 0 else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("changes", "held"):
        parser.add_argument("--" + name, type=Path, default=HERE / f"latency-{name}-m5.csv")
    parser.add_argument("--transfers", type=Path, default=HERE / "latency-usb-m5-m2pro.json")
    args = parser.parse_args()
    try:
        groups = schedules(vars(args), json.loads(args.transfers.read_text()))
        results = [compare(name, group) for name, group in groups.items()]
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        parser.error(str(error))
    output = csv.DictWriter(sys.stdout, list(results[0]), lineterminator="\n")
    output.writeheader()
    output.writerows(results)


if __name__ == "__main__":
    main()
