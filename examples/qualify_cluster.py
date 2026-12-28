"""Check an ABBA comparison from parallel_banks.py without loading any model.

Pass four JSON files in measurement order: control, candidate, candidate,
control. The caller attests to the order. Reusing the same timing trace fails.
Both physical runs need a matching --transport and a route_evidence object
with transport and four true fields (verified, selected, active, ip). Record
these only after verifying the selected IP path for that run. Never infer a
physical link from its speed, name, or a connected cable. Thunderbolt also
requires the provider and transport timing breakdown.

One 324 MiB bank upload serves 24 answers. Each equally sized schedule is
charged half, and each answer gets 1/24 for amortized latency comparisons.
Qualification is for measured throughput. Median first-token times exclude
upload. The first answer's startup time includes the entire upload. The
35 token/s floor uses each answer's 31 gaps. Break-even values hold other
measured work constant.
They are strict thresholds, not predictions for a different link.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import median

RESULTS = Path(__file__).resolve().parent / "results"
LOCAL = ("local", "interleaved", "dual", "grouped")
CALLS = {"serial": 792, "overlap": 792, "prefill": 24, "grouped_peer": 408, "independent": 396, "hybrid": 12}
TRANSPORTS = ("unknown", "usb", "wifi", "ethernet", "thunderbolt")
BANK_MIB = 324
TARGET = 35
SETS = ("changes", "held")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(value, *, positive=False):
    require(type(value) in (float, int) and math.isfinite(value) and (value > 0 if positive else value >= 0),
            "Expected a finite nonnegative measurement.")
    return value


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6)


def reference():
    rows = []
    for group in SETS:
        with (RESULTS / f"decode-{group}-m5.csv").open(newline="") as file:
            group_rows = list(csv.DictReader(file))[:12]
        require(len(group_rows) == 12 and all(r["comparable"] == "1" and int(r["step"]) == i
                and r["tokens"] == "32" and re.fullmatch("[0-9a-f]{64}", r["token_sha256"])
                for i, r in enumerate(group_rows)), "Incomplete reference.")
        rows.extend(group_rows)
    return rows


def validate_costs(costs, calls, seconds, kind):
    require(type(costs["calls"]) is int and costs["calls"] == calls, "Unexpected number of bank calls.")
    exchange, wait, overlap = (number(costs[k]) for k in ("exchange_ms", "wait_ms", "overlap_ms"))
    require(overlap <= exchange <= seconds * 1000 and wait <= seconds * 1000
            and (exchange > 0) == bool(calls) and (calls or wait == 0), "Invalid exchange timing.")
    provider, transport = costs.get("provider_ms"), costs.get("transport_ms")
    if provider is None:
        require(transport is None and costs.get("bridge_ms") is None, "Incomplete provider timing.")
    else:
        provider = number(provider, positive=True)
        if kind == "helper":
            require(transport is None, "A helper cannot measure network transport.")
            transport = 0
        else:
            transport = number(transport)
        require(provider + transport <= exchange + 1e-6, "Timing components exceed the exchange.")
        if costs.get("bridge_ms") is not None:
            require(close(provider + transport + number(costs["bridge_ms"]), exchange),
                    "Inconsistent exchange components.")


def validate(run, refs):
    name, kind = run["name"], run["kind"]
    require(name in LOCAL + tuple(CALLS) and kind in ("local", "peer", "helper")
            and (name in LOCAL) == (kind == "local") and not run.get("profiles"),
            "Expected an unprofiled benchmark run.")
    budget = run["cache_mib"]
    require(type(budget) is int and 4096 <= budget <= 6000 and run.get("active_mib", budget) == budget
            and re.fullmatch(r"\d+\.\d+\.\d+", run["sdk"]) and run["released"] is True,
            "Missing release, SDK version or active cache budget.")
    local = kind == "local"
    size = 0 if local else BANK_MIB * 2**20
    require((number(run["upload_s"]) == 0) == local and run.get("bank_bytes", size) == size,
            "Invalid expert upload.")
    rows, times, wall = run["results"], run["set_seconds"], number(run["wall_s"], positive=True)
    require(type(rows) is list and len(rows) == run["answers"] == 24 and run["tokens"] == 768
            and type(times) is list and len(times) == 2 and close(sum(number(x, positive=True) for x in times), wall)
            and close(number(run["aggregate_tps"], positive=True), 768 / wall), "Incomplete or inconsistent schedule.")
    calls = CALLS.get(name, 0)
    validate_costs(run, calls, wall, kind)
    if "set_costs" in run:
        costs = run["set_costs"]
        require(type(costs) is list and len(costs) == 2, "Expected two sets of timing counters.")
        for item, seconds in zip(costs, times):
            validate_costs(item, calls // 2, seconds, kind)
        for key in ("exchange_ms", "wait_ms", "overlap_ms", "provider_ms", "transport_ms"):
            if run.get(key) is None:
                require(all(s.get(key) is None for s in costs), "Unexpected per-set timing.")
            else:
                require(close(sum(s[key] for s in costs), run[key]), "Inconsistent per-set timings.")
    for row, expected in zip(rows, refs):
        require(all(str(row[k]) == expected[k] for k in ("case", "step", "tokens", "prompt_tokens", "token_sha256"))
                and row.get("active_mib", budget) == budget, "Changed prompt, answer or budget.")
        require(type(row["decode_ns"]) is int and row["decode_ns"] > 0
                and close(number(row["first_ms"], positive=True) + row["decode_ns"] / 1e6,
                          number(row["elapsed_ms"], positive=True)), "Inconsistent answer timing.")
    width = 1 if name in ("local", "serial", "prefill") else 2
    for i, seconds in enumerate(times):
        # Answers in a pair share the same start. Charging both durations
        # would double count overlapped work.
        elapsed = sum(max(r["elapsed_ms"] for r in rows[j:j + width]) for j in range(12 * i, 12 * i + 12, width))
        require(elapsed <= 1000 * seconds + 1e-6, "Answer timings exceed schedule duration.")
    require(close(number(run["first_ms"]), median(r["first_ms"] for r in rows))
            and close(number(run["median_tps"]), median(31e9 / r["decode_ns"] for r in rows)),
            "Mismatched first-token or decode median.")


def stats(rows, seconds, upload):
    rates = [31e9 / r["decode_ns"] for r in rows]
    return dict(wall_s=seconds, upload_s=upload, aggregate_tps=32 * len(rows) / seconds,
                including_upload_tps=32 * len(rows) / (seconds + upload),
                median_first_ms=median(r["first_ms"] for r in rows),
                median_decode_tps=median(rates), floor_tps=min(rates),
                target_hits=sum(x >= TARGET for x in rates),
                slowest_reply_ms=max(r["elapsed_ms"] for r in rows))


def break_even(control_s, candidate_s, upload_s, costs, fraction=1):
    """Residual exchange excludes time hidden by local work, capped by observed waits.

    Never count all of the residual as transport. It can include compute,
    serialization and IPC. Only estimate the exposed transport range if
    provider timing was available. No allocation of total costs across sets.
    """
    if upload_s == 0:
        return None
    gap = control_s - candidate_s
    out = dict(min_upload_mib_s=BANK_MIB * fraction / gap if gap > 0 else None)
    if not costs:
        return out
    calls = costs["calls"]
    visible = min(costs["wait_ms"], costs["exchange_ms"] - costs["overlap_ms"])
    warm = visible + 1000 * gap
    cold = warm - 1000 * upload_s
    wire = costs.get("transport_ms")
    out.update(residual_ms_per_call=visible / calls,
               break_even_ms_per_call=warm / calls if warm > 0 else None,
               with_upload_break_even_ms_per_call=cold / calls if cold > 0 else None,
               max_exposed_transport_ms_per_call=None if wire is None else min(visible, wire) / calls)
    return out


def compare(control, candidate, order):
    sets = []
    upload = candidate["upload_s"]
    for i, group in enumerate(SETS):
        s = slice(12 * i, 12 * i + 12)
        left, right = control["results"][s], candidate["results"][s]
        a, b = control["set_seconds"][i], candidate["set_seconds"][i]
        x, y = stats(left, a, 0), stats(right, b, upload / 2)
        sets.append(dict(schedule=group, control=x, candidate=y,
                         gain_pct=100 * (a / (b + upload / 2) - 1),
                         wins_with_upload=b + upload / 2 < a,
                         faster_first_token=y["median_first_ms"] < x["median_first_ms"],
                         faster_replies=sum(r["elapsed_ms"] + upload * 1000 / 24 < l["elapsed_ms"]
                                            for l, r in zip(left, right)),
                         break_even=break_even(a, b, upload / 2, candidate.get("set_costs", [None] * 2)[i], .5)))
    return dict(order=order, sets=sets, control=stats(control["results"], control["wall_s"], 0),
                candidate=stats(candidate["results"], candidate["wall_s"], upload),
                control_startup_first_ms=control["results"][0]["first_ms"],
                candidate_startup_first_ms=candidate["results"][0]["first_ms"] + 1000 * upload,
                break_even=break_even(control["wall_s"], candidate["wall_s"], upload, candidate))


def route_ok(run, transport):
    evidence = run.get("route_evidence")
    return (transport != "unknown" and isinstance(evidence, dict)
            and evidence.get("transport") == run.get("transport", transport) == transport
            and all(evidence.get(k) is True for k in ("verified", "selected", "active", "ip")))


def qualify(forward_control, forward_candidate, reverse_candidate, reverse_control, *, transport="unknown"):
    """Return separate throughput, per-reply latency, route and decode verdicts."""
    runs = forward_control, forward_candidate, reverse_candidate, reverse_control
    require(transport in TRANSPORTS, "Unknown transport.")
    refs = reference()
    try:
        for run in runs:
            validate(run, refs)
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError("Invalid benchmark data.") from error
    require(len({(r["sdk"], r["cache_mib"]) for r in runs}) == 1, "Match SDK versions and active cache budgets.")
    require(forward_control["kind"] == reverse_control["kind"] == "local"
            and forward_control["name"] == reverse_control["name"] != forward_candidate["name"]
            and forward_candidate["name"] == reverse_candidate["name"]
            and forward_candidate["kind"] == reverse_candidate["kind"], "Expected an ABBA comparison.")
    for start in (0, 12):
        traces = {tuple((r["first_ms"], r["decode_ns"]) for r in run["results"][start:start + 12])
                  for run in runs}
        require(len(traces) == 4, "Four independent runs are required. Do not reuse a measurement.")
    orders = [compare(forward_control, forward_candidate, "forward"),
              compare(reverse_control, reverse_candidate, "reverse")]
    sets = [s for order in orders for s in order["sets"]]
    kind = forward_candidate["kind"]
    peers = (forward_candidate, reverse_candidate)
    verified = kind == "peer" and all(route_ok(r, transport) for r in peers)
    timed = kind == "peer" and all(r.get("transport_ms") is not None for r in peers)
    wins = all(s["wins_with_upload"] for s in sets)
    cold = None
    if any("process_s" in r for r in runs):
        require(all(number(r.get("process_s"), positive=True) >= r["wall_s"] + r["upload_s"]
                    for r in runs), "Incomplete process timings.")
        cold = (forward_candidate["process_s"] < forward_control["process_s"]
                and reverse_candidate["process_s"] < reverse_control["process_s"])
    reasons = []
    if not wins:
        reasons.append("The candidate must beat the control on both sets in both orders including upload.")
    if cold is False:
        reasons.append("The candidate did not recover process startup and teardown in both orders.")
    if kind == "helper":
        reasons.append("A same-host helper is diagnostic only.")
    if kind == "peer" and not verified:
        reasons.append("Both physical runs need matching verified active IP route evidence.")
    if transport == "thunderbolt" and not timed:
        reasons.append("Thunderbolt qualification requires measured provider and transport times.")
    if transport != "unknown" and kind != "peer":
        reasons.append("A local comparison cannot verify a physical network.")
    rates = [s["break_even"]["min_upload_mib_s"] for s in sets if s["break_even"]]
    return dict(sdk=forward_control["sdk"], cache_mib=forward_control["cache_mib"],
                control=forward_control["name"], candidate=forward_candidate["name"], kind=kind,
                orders=orders, wins_both_orders=wins, faster_process=cold, qualified=not reasons, reasons=reasons,
                faster_first_token=all(s["faster_first_token"] for s in sets),
                latency_qualified=not reasons and all(s["faster_replies"] == 12 for s in sets),
                slowest_reply_ms=max(s["candidate"]["slowest_reply_ms"] for s in sets),
                floor_tps=min(s["candidate"]["floor_tps"] for s in sets),
                meets_target=all(s["candidate"]["floor_tps"] >= TARGET for s in sets),
                min_upload_mib_s=max(rates) if rates and None not in rates else None,
                transport=transport if verified else "unknown", timed_provider=timed,
                thunderbolt_qualified=not reasons and verified and transport == "thunderbolt")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("forward_control", "forward_candidate", "reverse_candidate", "reverse_control"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--transport", choices=TRANSPORTS, default="unknown")
    args = vars(parser.parse_args(argv))
    transport = args.pop("transport")
    try:
        report = qualify(**{name: json.loads(path.read_text(encoding="utf-8")) for name, path in args.items()},
                         transport=transport)
    except (OSError, ValueError) as error:
        parser.error(str(error) if type(error) is ValueError else "Could not read the benchmark files.")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
