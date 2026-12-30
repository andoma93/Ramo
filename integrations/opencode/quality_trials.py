"""Measure four OpenCode children per side and test each completed Python answer.

Use the temporary Q4 LAN requester. Enter the indicated modes there, then
paste MODE and WORKER lines here. Docker scoring starts after all timed groups.
No prompt, generated code, test input or session ID appears in the report.
"""

import argparse
import hashlib
import http.client
import json
from pathlib import Path
import re
import secrets
import sys

import long_trials
import parallel
from quality_cases import CASES
from quality_runner import DEFAULT_IMAGE, check, resolve_image


def _source(text):
    """Allow a single Python fence. Count surrounding prose separately."""
    if "```" not in text:
        return text.strip(), True
    block = re.search(r"```(?:python3?|py)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```", text, re.S | re.I)
    if not block or text.count("```") != 2:
        return "", False
    return block[1], text.strip() == block[0]


def score_group(cap, rows, elapsed_ms, image=DEFAULT_IMAGE, *, suite=None):
    suite = cap if suite is None else suite
    if (cap not in CASES or suite not in CASES or len(rows) != len(CASES[suite])
            or type(elapsed_ms) is not int or elapsed_ms <= 0):
        raise ValueError("Expected one timed four-child group at a supported budget.")
    scores = []
    for row, (name, cases) in zip(rows, CASES[suite].items()):
        finish, tokens, text = row["finish"], row["completion_tokens"], row["text"]
        if (finish not in ("stop", "length") or type(tokens) is not int or not 1 <= tokens <= cap
                or not isinstance(text, str) or not text.strip()):
            raise ValueError("Missing or invalid OpenCode result.")
        code, clean = _source(text)
        if finish == "length" or not code:
            status, documented, passed = ("truncated" if finish == "length" else "format"), False, 0
        else:
            status, documented, passed = check(image, name, cases, code)
        solved = status == "pass" and clean and (suite == 128 or documented)
        scores.append(dict(task=name, status=status, passed=passed, cases=len(cases), code_only=clean,
                           documented=documented, solved=solved))
    solved = sum(s["solved"] for s in scores)
    return dict(elapsed_ms=elapsed_ms, completion_tokens=[r["completion_tokens"] for r in rows],
                finish=[r["finish"] for r in rows], truncated=sum(r["finish"] == "length" for r in rows),
                functional=sum(s["status"] == "pass" for s in scores), solved=solved,
                solved_per_minute=round(60000 * solved / elapsed_ms, 4), tasks=scores)


def _placement(run, inputs, local_slots=2):
    rows = run.get("placements", [])
    def valid_slots(row):
        if local_slots == 4 and row["remote"] == "false":
            return row["slots"] == "4"
        return row["slots"] in ("1", "2")

    if (local_slots not in (2, 4) or len(rows) != len(inputs) or sorted(int(r["prompt"]) for r in rows) != sorted(inputs)
            or any(not valid_slots(r) or any(r[key] not in ("true", "false")
                   for key in ("remote", "parallel", "hedge", "recovered")) for r in rows)):
        raise ValueError("Incomplete worker placement data.")
    local = [r for r in rows if r["remote"] == "false"]
    if (len(rows) - len(local) != run["remote_jobs"]
            or any(r["hedge"] == "true" for r in local)
            or any(r["recovered"] == "true" and r["hedge"] != "true" for r in rows)):
        raise ValueError("Inconsistent recovery or remote job counts.")
    recovered = sum(r["recovered"] == "true" for r in rows)
    return dict(local_max_slots=max((int(r["slots"]) for r in local), default=0),
                local_parallel_jobs=sum(r["parallel"] == "true" for r in local),
                hedges=sum(r["hedge"] == "true" for r in rows), recovered=recovered,
                remote_completions=run["remote_jobs"] - recovered)


def score_pair(cap, local, cluster, first, image=DEFAULT_IMAGE, *, suite=None, local_slots=2):
    """Score paired parallel.run receipts augmented with verified placement metadata."""
    if first not in ("LOCAL", "CLUSTER"):
        raise ValueError("Unknown group order.")
    suite = cap if suite is None else suite
    samples = []
    for run in (local, cluster):
        pair, remote = run["local_pair_available"], run["remote_jobs"]
        inputs = [r["prompt_tokens"] for r in run["results"]]
        if (type(pair) is not bool or type(remote) is not int or not 0 <= remote <= len(inputs)
                or any(type(n) is not int or not 1 <= n <= 448 for n in inputs)):
            raise ValueError("Invalid placement or input lengths.")
        samples.append(dict(local_pair_available=pair, remote_jobs=remote, prompt_tokens=inputs,
                            **_placement(run, inputs, local_slots)))
    a, b = samples
    if a["remote_jobs"] or a["prompt_tokens"] != b["prompt_tokens"]:
        raise ValueError("Local offload or prompt length mismatch.")
    for run, sample in zip((local, cluster), samples):
        sample.update(score_group(cap, run["results"], run["elapsed_ms"], image, suite=suite))
    count = len(CASES[suite])
    base, elapsed = a["elapsed_ms"], b["elapsed_ms"]
    same_lengths = a["completion_tokens"] == b["completion_tokens"]
    equal = sum(x["text"] == y["text"] for x, y in zip(local["results"], cluster["results"]))
    comparable = (0 < b["remote_completions"] < count and a["local_pair_available"] == b["local_pair_available"]
                  and a["local_max_slots"] == b["local_max_slots"] and same_lengths)
    return dict(max_tokens=cap, workload=suite, children=count, first=first, local=a, cluster=b,
                identical_texts=equal, same_output_lengths=same_lengths,
                comparable=comparable, full_length=min(a["completion_tokens"] + b["completion_tokens"]) >= 128,
                quality_preserved=a["solved"] == b["solved"] == count,
                time_saved_percent=round(100 * (base - elapsed) / base, 2),
                over_40_percent=5 * elapsed < 3 * base)


def workload(cap, concise=False):
    tasks = json.loads(Path(__file__).with_name("quality_workloads.json").read_text(encoding="utf-8"))[str(cap)]
    if not concise or cap == 128:
        return tasks
    suffix = " Use just one short line for the docstring. Keep the code compact, with no comments or examples."
    return [task + suffix for task in tasks]


def prompt_digest(prompts):
    """Record the exact public task order without emitting prompts or answers."""
    return hashlib.sha256(json.dumps(prompts, separators=(",", ":")).encode()).hexdigest()


def summarize(pairs):
    """A stable time claim requires both orders at every cap and no failed task."""
    if not pairs:
        raise ValueError("No complete comparisons.")
    if len({p.get("style", "original") for p in pairs}) != 1:
        raise ValueError("Compare only one prompt style at a time.")

    def aggregate(side):
        groups = [p[side] for p in pairs]
        elapsed = sum(g["elapsed_ms"] for g in groups)
        solved = sum(g["solved"] for g in groups)
        return dict(elapsed_ms=elapsed, solved=solved, tasks=sum(len(g["tasks"]) for g in groups),
                    functional=sum(g["functional"] for g in groups),
                    truncated=sum(g["truncated"] for g in groups),
                    solved_per_minute=round(60000 * solved / elapsed, 4))

    a, b = aggregate("local"), aggregate("cluster")
    orders = {(p["max_tokens"], p["first"]) for p in pairs}
    standard = all(p.get("workload", p["max_tokens"]) == p["max_tokens"] for p in pairs)
    repeated = standard and all((cap, order) in orders for cap in CASES for order in ("LOCAL", "CLUSTER"))
    comparable = all(p["comparable"] for p in pairs)
    quality = all(p["quality_preserved"] for p in pairs)
    # A 128-token cap leaves no space for an EOS after the 128th token.
    # Treat it as a short control. The larger budgets can contain genuine
    # completed replies of 128+ tokens. Never count truncated text as solved.
    long_runs = [p for p in pairs if p["max_tokens"] > 128]
    full_length = bool(long_runs) and all(p["full_length"] for p in long_runs)
    won = all(p["over_40_percent"] for p in pairs)
    identical = sum(p["identical_texts"] for p in pairs)
    budget_win = repeated and comparable and quality and identical == a["tasks"] and won
    return dict(local=a, cluster=b, time_saved_percent=round(100 * (1 - b["elapsed_ms"] / a["elapsed_ms"]), 2),
                pairs=len(pairs), both_orders_all_caps=repeated, comparable=comparable, full_length=full_length,
                identical_texts=identical, quality_preserved=quality, all_over_40_percent=won,
                budget_stable_over_40_percent=budget_win, stable_over_40_percent=budget_win and full_length)


def _measure(port, password, prompts, mode):
    info, answers = long_trials.measure(port, password, prompts, mode, detailed=True)
    rows = [dict(text=text, finish=finish, prompt_tokens=prompt, completion_tokens=count)
            for text, finish, prompt, count in zip(answers, info["finish"], info["prompt_tokens"],
                                                   info["completion_tokens"])]
    return dict(info, results=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--ramo-port", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, choices=tuple(CASES), required=True)
    parser.add_argument("--workload", type=int, choices=tuple(CASES),
                        help="Keep a particular set of tasks and checks while varying the output budget.")
    parser.add_argument("--rounds", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--build", help="Public build label shared by both nodes, e.g. a commit ID")
    parser.add_argument("--cluster-first", action="store_true")
    parser.add_argument("--concise", action="store_true", help="Request a one-line docstring at 256 and 512.")
    parser.add_argument("--image", default=DEFAULT_IMAGE, help="Local Linux Python image for grading only.")
    args = parser.parse_args(argv)
    if args.build is not None and not re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", args.build):
        parser.error("Use a short public version label.")
    cap = args.max_tokens
    suite = args.workload or cap
    prompts = workload(suite, args.concise)
    trials = []
    try:
        # Fail before a long inference run if the local image is missing.
        image, _ = resolve_image(args.image)
        with parallel.isolated(args.ramo_port, q4=True, max_tokens=cap) as (port, password):
            for i in range(args.rounds):
                reverse = args.cluster_first != bool(i % 2)
                order = ("CLUSTER", "LOCAL") if reverse else ("LOCAL", "CLUSTER")
                groups = {mode: _measure(port, password, prompts, mode) for mode in order}
                trials.append((groups, order[0]))
        for i, (groups, first) in enumerate(trials, 1):
            result = score_pair(cap, groups["LOCAL"], groups["CLUSTER"], first, image, suite=suite)
            if args.build:
                result.update(build=args.build, model=parallel.Q4_MODEL["modelID"], pair_id=secrets.token_hex(12),
                              prompt_digest=prompt_digest(prompts))
            print(json.dumps(dict(round=i, style="concise" if args.concise else "original", **result)), flush=True)
    except ValueError as exc:
        parser.error(str(exc))
    except (OSError, EOFError, http.client.HTTPException):
        parser.error("Incomplete trial. Check the agents, OpenCode and Docker.")


if __name__ == "__main__":
    main()
