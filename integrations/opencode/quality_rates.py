"""Measure solved OpenCode tasks per minute from quality_trials.score_pair.

Use evaluate on each pair with unique public run labels, then summarize one
model, build and prompt style at a time. Pass the original ordered prompt lists
to verify workload identity. Archived scores with only token counts still
yield descriptive rates. No prompt or generated source is returned.
"""

import argparse
import json
from pathlib import Path
import re

import quality_trials

STANDARD = {(128, 128), (256, 256), (512, 512)}
EXTENDED = {(256, 512)}
ORDERS = {"LOCAL", "CLUSTER"}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _count(n, minimum, maximum):
    return type(n) is int and minimum <= n <= maximum


def _side(group, suite, cap, *, coder=False):
    cases = quality_trials.CASES[suite]
    size = len(cases)
    elapsed = group["elapsed_ms"]
    _require(type(elapsed) is int and elapsed > 0, "Invalid elapsed time.")
    _require(all(len(group[key]) == size for key in ("tasks", "completion_tokens", "prompt_tokens", "finish"))
             and all(_count(n, 1, cap) for n in group["completion_tokens"])
             and all(_count(n, 1, 448) for n in group["prompt_tokens"]), "Missing child or invalid token count.")
    remote, recovered = group["remote_jobs"], group["recovered"]
    _require(_count(remote, 0, size) and _count(group["hedges"], 0, remote)
             and _count(recovered, 0, group["hedges"]) and _count(group["remote_completions"], 0, remote)
             and group["remote_completions"] == remote - recovered
             and type(group["local_pair_available"]) is bool
             and (_count(group["local_max_slots"], 0 if remote == size else 1, 2)
                  or coder and _count(group["local_max_slots"], 4, 4)),
             "Inconsistent worker placement.")
    for (name, tests), task, finish in zip(cases.items(), group["tasks"], group["finish"]):
        _require(task["task"] == name and task["cases"] == len(tests)
                 and _count(task["passed"], 0, len(tests))
                 and type(task["code_only"]) is bool and type(task["documented"]) is bool
                 and finish in ("length", "stop")
                 and (finish == "length") == (task["status"] == "truncated")
                 and (finish == "stop" or not task["passed"])
                 and (task["status"] == "pass") == (task["passed"] == len(tests)),
                 "Task, case count or completion status does not match the workload.")
        solved = task["status"] == "pass" and task["code_only"] and (suite == 128 or task["documented"])
        _require(task["solved"] is solved, "Inconsistent task grade.")
    solved = sum(t["solved"] for t in group["tasks"])
    truncated = group["finish"].count("length")
    _require(solved == group["solved"] and truncated == group["truncated"], "Inconsistent group totals.")
    return dict(elapsed_ms=elapsed, tasks=size, solved=solved, truncated=truncated,
                passed=sum(t["passed"] for t in group["tasks"]), cases=sum(map(len, cases.values())),
                completion_tokens=sum(group["completion_tokens"]), remote_completions=group["remote_completions"])


def compare_rates(local, cluster):
    """Compute throughput from solved counts and non-overlapping wall time."""
    local, cluster = local.copy(), cluster.copy()
    for side in (local, cluster):
        _require(type(side["elapsed_ms"]) is int and side["elapsed_ms"] > 0 and
                 type(side["solved"]) is int and side["solved"] >= 0, "Invalid throughput totals.")
    # Compare the exact ratios. A 40% rate gain is different from 40% less time.
    for side in (local, cluster):
        side["solved_per_minute"] = round(60_000 * side["solved"] / side["elapsed_ms"], 6)
    a = local["solved"] * cluster["elapsed_ms"]
    b = cluster["solved"] * local["elapsed_ms"]
    delta = 60_000 * (b - a) / (local["elapsed_ms"] * cluster["elapsed_ms"])
    return dict(local=local, cluster=cluster, zero_baseline=a == 0, delta_per_minute=round(delta, 6),
                gain_percent=round(100 * (b - a) / a, 4) if a else None,
                over_40_percent=bool(a) and 5 * b > 7 * a)


def _regressed(a, b, suite):
    return (a["solved"] and not b["solved"] or a["passed"] > b["passed"]
            or a["status"] != "truncated" and b["status"] == "truncated"
            or a["code_only"] and not b["code_only"]
            or suite != 128 and a["documented"] and not b["documented"])


def evaluate(pair, *, model, build, local_id, cluster_id, style="original",
             local_prompts=None, cluster_prompts=None):
    """Analyze one timed pair. Run labels identify actual timed groups, never answer content."""
    _require(all(isinstance(x, str) and x.strip() == x and x for x in (model, build, local_id, cluster_id))
             and local_id != cluster_id and style in ("original", "concise"), "Invalid run labels or style.")
    try:
        cap = pair["max_tokens"]
        suite = pair.get("workload", cap)
        _require(type(cap) is int and type(suite) is int and (suite, cap) in STANDARD | EXTENDED
                 and pair["first"] in ORDERS, "Unsupported tasks, token budget or order.")
        n = len(quality_trials.CASES[suite])
        _require(pair["children"] == n and _count(pair["identical_texts"], 0, n), "Invalid child count.")
        a, b = pair["local"], pair["cluster"]
        for field, value in (("model", model), ("build", build), ("style", style)):
            _require(all(group.get(field, value) == value for group in (pair, a, b)), "Conflicting run metadata.")
        coder = model == quality_trials.parallel.QWEN_CODER_MODEL["modelID"]
        local, cluster = _side(a, suite, cap, coder=coder), _side(b, suite, cap, coder=coder)
        _require(a["remote_jobs"] == 0 and a["prompt_tokens"] == b["prompt_tokens"],
                 "Local offload or prompt length mismatch.")
        verified = local_prompts is not None or cluster_prompts is not None
        if verified:
            expected = quality_trials.workload(suite, style == "concise")
            _require(local_prompts == expected == cluster_prompts, "Both groups must use the exact ordered prompts.")
        mixed = 0 < b["remote_completions"] and b["remote_jobs"] < n
        capacity = (a["local_pair_available"] == b["local_pair_available"]
                    and a["local_max_slots"] == b["local_max_slots"])
        regressions = [x["task"] for x, y in zip(a["tasks"], b["tasks"]) if _regressed(x, y, suite)]
        rates = compare_rates(local, cluster)
        comparable = verified and mixed and capacity
        return dict(model=model, build=build, style=style, local_id=local_id, cluster_id=cluster_id,
                    workload=suite, max_tokens=cap, first=pair["first"], inputs_verified=verified,
                    identical_texts=pair["identical_texts"], same_output_lengths=a["completion_tokens"] == b["completion_tokens"],
                    mixed=mixed, same_capacity=capacity, comparable=comparable, regressions=regressions,
                    quality_preserved=not regressions, qualifies=comparable and not regressions and rates["over_40_percent"],
                    **rates)
    except (KeyError, TypeError) as error:
        raise ValueError("Incomplete or malformed quality score.") from error


def _aggregate(rows, required):
    if not rows:
        return None

    def total(side):
        keys = ("elapsed_ms", "tasks", "solved", "truncated", "passed", "cases", "completion_tokens",
                "remote_completions")
        return {key: sum(r[side][key] for r in rows) for key in keys}

    rates = compare_rates(total("local"), total("cluster"))
    seen = {(r["workload"], r["max_tokens"], r["first"]) for r in rows}
    repeated = all((suite, cap, first) in seen for suite, cap in required for first in ORDERS)
    return dict(pairs=len(rows), both_orders=repeated, identical_texts=sum(r["identical_texts"] for r in rows),
                comparable=all(r["comparable"] for r in rows),
                quality_preserved=all(r["quality_preserved"] for r in rows),
                all_over_40_percent=all(r["over_40_percent"] for r in rows),
                stable_over_40_percent=repeated and rates["over_40_percent"] and all(r["qualifies"] for r in rows),
                **rates)


def summarize(rows):
    """Pool solved counts and wall times. Include every run, even local-only placements and losses."""
    rows = list(rows)
    _require(rows, "No timed comparisons.")
    if len({(r["model"], r["build"], r["style"]) for r in rows}) != 1:
        raise ValueError("Separate models, builds and prompt styles.")
    labels = [r[k] for r in rows for k in ("local_id", "cluster_id")]
    _require(len(set(labels)) == len(labels), "A timed group was counted twice.")
    standard = _aggregate([r for r in rows if (r["workload"], r["max_tokens"]) in STANDARD], STANDARD)
    extended = _aggregate([r for r in rows if (r["workload"], r["max_tokens"]) in EXTENDED], EXTENDED)
    overall = _aggregate(rows, STANDARD | EXTENDED)
    buckets = sorted({(r["workload"], r["max_tokens"]) for r in rows})
    by_budget = []
    for suite, cap in buckets:
        subset = [r for r in rows if (r["workload"], r["max_tokens"]) == (suite, cap)]
        by_budget.append(dict(workload=suite, max_tokens=cap, **_aggregate(subset, {(suite, cap)})))
    return dict(model=rows[0]["model"], build=rows[0]["build"], style=rows[0]["style"],
                standard=standard, extended=extended, overall=overall, by_budget=by_budget,
                stable_over_40_percent=overall["stable_over_40_percent"])


def from_trials(pairs):
    """Process the DeepSeek CLI's build-tagged receipts. Do not mix builds."""
    rows = []
    for pair in pairs:
        label = pair.get("pair_id")
        _require(isinstance(label, str) and re.fullmatch("[a-f0-9]{24}", label)
                 and pair["model"] == quality_trials.parallel.Q4_MODEL["modelID"],
                 "Expected a fresh DeepSeek receipt recorded with --build.")
        prompts = quality_trials.workload(pair["workload"], pair["style"] == "concise")
        _require(quality_trials.prompt_digest(prompts) == pair["prompt_digest"], "Workload has changed.")
        rows.append(evaluate(pair, model=pair["model"], build=pair["build"], style=pair["style"],
                             local_id=label + "-L", cluster_id=label + "-C",
                             local_prompts=prompts, cluster_prompts=prompts))
    return dict(summary=summarize(rows), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare solved tasks per minute from DeepSeek quality trials.")
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        trials = [json.loads(line) for path in args.files for line in path.read_text().splitlines() if line.strip()]
        print(json.dumps(from_trials(trials), indent=2))
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        parser.error(f"Cannot combine receipts: {error}")
