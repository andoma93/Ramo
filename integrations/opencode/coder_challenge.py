"""Measure eight or twelve distinct 512-token programming tasks through OpenCode.

Use --transfer to add four more tasks to the original eight. All groups
start together. Every answer is graded. No
background load, answer, prompt, device or session identifier is exported.
Compare against the same bridge with peer work forbidden on the local side.
Optional review runs only in the cluster and is included in elapsed time.

Example
  python3 coder_challenge.py --local-port 19427 --cluster-port 19427 --warmup --review
"""

import argparse
import http.client
import json
import sys

import coder_holdout
import coder_validation
import coder_transfer
import native_coder as native
import quality_trials


CAP = coder_holdout.CAP
SETS = {"regression": coder_holdout, "validation": coder_validation}
SIDES = ("local", "cluster")
RECEIPTS = ("finish", "arrival_ms", "end_ms", "queue_ms", "run_ms", "estimate_ms",
            "review", "review_ms", "review_tokens", "draft_tokens")


def measure(port, local, review, *, sets=SETS, qwen35=False, shared=False):
    relays = {}
    for key, dataset in sets.items():
        relay = native.Relay(port, local, CAP, review=review and not local, qwen35=qwen35)
        relay.prompts = dataset.PROMPTS
        relays[key] = relay
    return native.measure_wave(relays, shared=shared)


def counts(tasks, elapsed):
    return dict(native.total(tasks, elapsed),
                reviews_skipped=sum(x.get("review") == "skipped" for x in tasks),
                reviews_kept=sum(x.get("review") == "kept" for x in tasks),
                reviews_revised=sum(x.get("review") == "revised" for x in tasks),
                review_ms=sum(x.get("review_ms", 0) for x in tasks),
                review_tokens=sum(x.get("review_tokens", 0) for x in tasks),
                draft_tokens=sum(x.get("draft_tokens", x["completion_tokens"]) for x in tasks))


def score_pair(cycle, first, sides, image, *, sets=SETS):
    details, totals = {}, []
    for side in SIDES:
        elapsed, groups = sides[side]
        if set(groups) != set(sets) or any(len(group) != 4 for group in groups.values()):
            raise native.TrialError("Expected four long tasks in every selected group.")
        tasks = []
        for key, dataset in sets.items():
            for name, row in zip(dataset.TASKS, groups[key], strict=True):
                grade = coder_holdout.grade(image, name, row, dataset=dataset)
                info = {k: row[k] for k in RECEIPTS if k in row}
                tasks.append(dict(grade, group=key, cap=CAP, **info))
        details[side] = tasks
        totals.append(counts(tasks, elapsed))
    same = sum(x["text"] == y["text"] for key in sets for x, y in
               zip(sides["local"][1][key], sides["cluster"][1][key], strict=True))
    return native.compare_receipts(cycle, first, details, totals, same, complete=True)


def summarize(rows, *, sets=SETS):
    expected = [(group, task, CAP) for group, data in sets.items() for task in data.TASKS]
    for row in rows:
        for side in SIDES:
            observed = [(item.get("group"), item.get("task"), item.get("cap"))
                        for item in row["details"][side]]
            if observed != expected:
                raise native.TrialError("Mismatched tasks in the selected long-task groups.")
    summary = native.summarize_pairs(rows, (CAP,), complete=True)
    by_group = {}
    for key in sets:
        by_group[key] = {}
        for side in SIDES:
            tasks = [x for row in rows for x in row["details"][side] if x["group"] == key]
            totals = counts(tasks, 0)
            del totals["elapsed_ms"]  # All groups share one clock.
            by_group[key][side] = totals
    return dict(summary, by_group=by_group)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--local-port", required=True, type=int)
    parser.add_argument("--cluster-port", required=True, type=int)
    parser.add_argument("--cycles", type=int, choices=range(1, 9), help="Default 3, or 1 for --single-order.")
    parser.add_argument("--single-order", action="store_true")
    parser.add_argument("--cluster-first", action="store_true")
    parser.add_argument("--shared-server", action="store_true",
                        help="Use one isolated OpenCode process per side with independent parent groups.")
    parser.add_argument("--qwen35", action="store_true", help="Require Qwen3.5 9B for both sides.")
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--review", action="store_true", help="Request optional review on the cluster only.")
    parser.add_argument("--image", default=quality_trials.DEFAULT_IMAGE)
    parser.add_argument("--transfer", action="store_true", help="Include the separate four-task transfer set.")
    args = parser.parse_args(argv)
    sets = dict(SETS, transfer=coder_transfer) if args.transfer else SETS
    ports = dict(local=args.local_port, cluster=args.cluster_port)
    if not all(1 <= port <= 65535 for port in ports.values()):
        parser.error("Choose valid loopback ports.")
    cycles = args.cycles or (1 if args.single_order else 3)
    orders = SIDES[::-1] if args.cluster_first else SIDES
    timed, warmups = [], {}
    try:
        image, _ = quality_trials.resolve_image(args.image)
        if args.warmup:
            for side in orders:
                warmups[side] = native.warmup(ports[side], side == "local", qwen35=args.qwen35)
                print("Warmup", side, warmups[side], file=sys.stderr, flush=True)
        for cycle in range(1, cycles + 1):
            for first in orders[:1] if args.single_order else orders:
                sides = {}
                for side in (first, "cluster" if first == "local" else "local"):
                    elapsed, groups = sides[side] = measure(
                        ports[side], side == "local", args.review, sets=sets,
                        qwen35=args.qwen35, shared=args.shared_server)
                    tasks = [x for group in groups.values() for x in group]
                    remote = sum(x["placement"] == "remote" for x in tasks)
                    revised = sum(x.get("review") == "revised" for x in tasks)
                    print(f"Cycle {cycle} {side} {elapsed} ms, {remote} remote, {revised} revised",
                          file=sys.stderr, flush=True)
                timed.append((cycle, first, sides))
        print("Scoring in isolated containers.", file=sys.stderr, flush=True)
        rows = [score_pair(*trial, image, sets=sets) for trial in timed]
        digests = {key: quality_trials.prompt_digest(data.PROMPTS) for key, data in sets.items()}
        print(json.dumps(dict(model=native.coder_model(args.qwen35), cap=CAP, review_requested=args.review,
                              shared_server=args.shared_server, prompt_digests=digests, warmups=warmups, rows=rows,
                              summary=summarize(rows, sets=sets)), indent=2))
    except native.TrialError as error:
        parser.error(str(error))
    except (ValueError, KeyError, TypeError, AttributeError, OSError, http.client.HTTPException, RecursionError):
        parser.error("Incomplete trial. Check Ramo, the OpenCode profile and the local Docker image.")


if __name__ == "__main__":
    main()
