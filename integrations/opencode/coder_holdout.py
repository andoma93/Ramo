"""Check long Qwen Coder answers on a separate set of four programming tasks.

Run after choosing the model, prompt and scheduling policy. Use the same
loopback port for both placements. --validation selects the second independent
set of four tasks. --with-load interleaves four unscored
public 512-token tasks to exercise a wider queue. Always check actual placement.
The report contains only grades and metadata. Elapsed time includes any load
tasks. Use the standard mixed benchmark for speed and stability claims.

Example
  python3 coder_holdout.py --local-port 19427 --cluster-port 19427 --with-load
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import http.client
import json
import sys
import time

import coder_validation
import native_coder as native
import parallel
import quality_rates
import quality_trials


CAP = 512
INSTRUCTIONS = (" Include a short docstring explaining the algorithm, edge cases and time complexity."
                " Only output the function, without imports, tests or prose.")
TASKS = {
    "openings": (
        "Write one Python function openings(start, stop, busy, minimum) for a meeting room. All times "
        "are integer minutes and intervals include the left end but exclude the right. Within [start, stop) "
        "find the maximal free intervals. The busy list contains unsorted [begin, end] lists that may overlap "
        "or extend outside this window. Ignore entries with begin >= end. Return a dictionary with 'minutes' "
        "equal to all free minutes and 'slots' holding the free [begin, end] lists of positive length at least "
        "minimum in increasing order. Shorter gaps still count toward minutes. If stop <= start return zero "
        "minutes and no slots."
    ),
    "rollout": (
        "Write one Python function rollout(deps) for planning deployments. The dictionary maps each known "
        "service name to a list of prerequisite service names. Ignore repeated prerequisites. In each wave "
        "deploy every remaining service whose prerequisites all finished in earlier waves. Stop when no "
        "service can deploy. Unknown prerequisites are never available. Return a dictionary with 'waves' "
        "holding a list of waves, each a sorted list of names, 'blocked' holding a sorted list of all known "
        "services left undeployed, and 'missing' holding a sorted list of distinct unknown names mentioned "
        "in deps. Names are case-sensitive strings. Cycles must not prevent unrelated deployments."
    ),
    "read_fields": (
        "Write one Python function read_fields(line) to parse a single string from a pipe-delimited export. "
        "Each field is either unquoted, containing no pipe or double quote, or enclosed in double quotes. "
        "Inside a quoted field a pipe is literal and a pair of consecutive double quotes represents one "
        "literal double quote. No extra characters are allowed before the opening or after the closing quote "
        "in that field. Keep spaces and empty fields, including a trailing empty field. An empty line means "
        "one empty field. Return the decoded fields as a list of strings. Return [] for any malformed line, "
        "including unclosed quotes. The line contains no newline characters."
    ),
    "equipment": (
        "Write one Python function equipment(events, quota) to track loans. Each event is a list of three "
        "strings [action, user, item]. Start with no loans. A 'borrow' succeeds only if the item is currently "
        "unassigned and that user holds fewer than quota items. A 'return' succeeds only if that user holds "
        "the item. A 'clear' always succeeds and releases all items held by that user, ignoring item. Process "
        "events in order and leave all loans unchanged on failure. Names are case-sensitive. Nonpositive "
        "quotas forbid borrowing. Return a dictionary with 'failed' holding failed zero-based event indices "
        "in input order, 'loans' mapping only users with active loans to sorted item lists, and 'peak' equal "
        "to the greatest total number of simultaneous loans across all users, or zero for no loans."
    ),
}
PROMPTS = [task + INSTRUCTIONS for task in TASKS.values()]

# Each case has a list of positional arguments and the expected plain result.
# Only PROMPTS is sent to OpenCode. Expected values stay outside the evaluator.
CASES = {
    "openings": [
        ([5, 5, [], 1], {"minutes": 0, "slots": []}),
        ([-3, 5, [], 8], {"minutes": 8, "slots": [[-3, 5]]}),
        ([0, 10, [[7, 15], [-2, 1]], 3], {"minutes": 6, "slots": [[1, 7]]}),
        ([0, 12, [[4, 8], [2, 5], [6, 7]], 3], {"minutes": 6, "slots": [[8, 12]]}),
        ([1, 8, [[2, 5], [5, 7], [5, 7]], 0], {"minutes": 2, "slots": [[1, 2], [7, 8]]}),
        ([2, 9, [[-3, 1], [4, 4], [8, 3], [9, 15]], 10], {"minutes": 7, "slots": []}),
        ([0, 9, [[6, 7], [-8, 16]], -1], {"minutes": 0, "slots": []}),
    ],
    "rollout": [
        ([{}], {"waves": [], "blocked": [], "missing": []}),
        ([{"z": [], "A": [], "a": []}], {"waves": [["A", "a", "z"]], "blocked": [], "missing": []}),
        ([{"web": ["db", "db"], "db": []}], {"waves": [["db"], ["web"]], "blocked": [], "missing": []}),
        ([{"a": [], "b": ["a"], "c": ["a"], "d": ["c", "b"]}],
         {"waves": [["a"], ["b", "c"], ["d"]], "blocked": [], "missing": []}),
        ([{"b": ["a"], "a": ["b"], "c": ["b"], "d": []}],
         {"waves": [["d"]], "blocked": ["a", "b", "c"], "missing": []}),
        ([{"api": ["db", "auth"], "ui": ["api", "db"], "other": []}],
         {"waves": [["other"]], "blocked": ["api", "ui"], "missing": ["auth", "db"]}),
        ([{"a": ["a"], "b": ["B"]}], {"waves": [], "blocked": ["a", "b"], "missing": ["B"]}),
    ],
    "read_fields": [
        ([""], [""]),
        (["|a | b||"], ["", "a ", " b", "", ""]),
        (['"x|y"|""|z'], ["x|y", "", "z"]),
        (['"a""b"|""""'], ['a"b', '"']),
        (['a|"open'], []),
        (['"done" |b'], []),
        (['a"b"|x'], []),
    ],
    "equipment": [
        ([[], 2], {"failed": [], "loans": {}, "peak": 0}),
        ([[["borrow", "a", "x"], ["clear", "a", "y"]], 0], {"failed": [0], "loans": {}, "peak": 0}),
        ([[["borrow", "a", "x"], ["borrow", "b", "x"], ["return", "b", "x"]], 2],
         {"failed": [1, 2], "loans": {"a": ["x"]}, "peak": 1}),
        ([[["borrow", "a", "x"], ["borrow", "a", "y"], ["borrow", "A", "y"]], 1],
         {"failed": [1], "loans": {"a": ["x"], "A": ["y"]}, "peak": 2}),
        ([[["return", "a", "x"], ["borrow", "a", "x"], ["borrow", "a", "x"], ["return", "a", "x"]], 2],
         {"failed": [0, 2], "loans": {}, "peak": 1}),
        ([[["borrow", "a", "x"], ["return", "a", "x"], ["borrow", "b", "x"], ["borrow", "b", "a"]], 2],
         {"failed": [], "loans": {"b": ["a", "x"]}, "peak": 2}),
        ([[["borrow", "a", "x"], ["borrow", "a", "y"], ["borrow", "b", "z"], ["clear", "a", "z"],
           ["borrow", "b", "x"], ["return", "a", "y"]], 2],
         {"failed": [5], "loans": {"b": ["x", "z"]}, "peak": 3}),
    ],
}


def measure(port, local, with_load, *, dataset=None):
    prompts = (PROMPTS if dataset is None else dataset.PROMPTS) + (quality_trials.workload(CAP) if with_load else [])
    groups = ((0, 4, 1, 5), (2, 6, 3, 7)) if with_load else ((0, 1, 2, 3),)
    with ExitStack() as stack:
        jobs = []
        for indexes in groups:
            relay = native.Relay(port, local, CAP)
            relay.prompts = [prompts[i] for i in indexes]
            jobs.append((indexes, relay, stack.enter_context(relay.server())))
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(jobs)))

        def run(job):
            indexes, relay, (server, password) = job
            answer = parallel.run(server, relay.prompts, password=password, qwen_coder=True)
            return indexes, relay.validate(origin, answer["results"])

        origin = time.monotonic_ns()
        rows = {i: row for indexes, group in pool.map(run, jobs) for i, row in zip(indexes, group, strict=True)}
        elapsed = round((time.monotonic_ns() - origin) / 1e6)
    return elapsed, [rows[i] for i in range(len(prompts))]


def grade(image, name, row, *, dataset=None):
    # Same completion, formatting and documentation requirements as the
    # standard long group. The holdout never edits the standard case table.
    cases = (CASES if dataset is None else dataset.CASES)[name]
    code, clean = quality_trials._source(row["text"])
    if row["finish"] == "length" or not code:
        status, doc, passed = ("truncated" if row["finish"] == "length" else "format"), False, 0
    else:
        status, doc, passed = quality_trials.check(image, name, cases, code)
    return dict(task=name, status=status, passed=passed, cases=len(cases), code_only=clean, documented=doc,
                solved=status == "pass" and clean and doc, completion_tokens=row["completion_tokens"],
                prompt_tokens=row["prompt_tokens"], placement=row["placement"])


def evaluate(sides, image, with_load, *, dataset=None):
    local, cluster = (sides[side][1] for side in ("local", "cluster"))
    prompts, names = (PROMPTS, TASKS) if dataset is None else (dataset.PROMPTS, dataset.TASKS)
    count = len(prompts)
    if (len(local) != len(cluster) or len(local) != count * (2 if with_load else 1)
            or any(row["placement"] != "local" for row in local)
            or any(a["prompt_tokens"] != b["prompt_tokens"] for a, b in zip(local, cluster))):
        raise native.TrialError("Missing or mismatched holdout receipts.")
    scores = {}
    for side, (elapsed, rows) in sides.items():
        tasks = [grade(image, name, row, dataset=dataset)
                 for name, row in zip(names, rows[:count], strict=True)]
        scores[side] = dict(details=tasks, load_remote_completions=sum(
            r["placement"] == "remote" for r in rows[count:]), **native.total(tasks, elapsed))
    regressions = [a["task"] for a, b in zip(scores["local"]["details"], scores["cluster"]["details"])
                   if quality_rates._regressed(a, b, CAP)]
    return dict(model=native.MODEL, cap=CAP, first=next(iter(sides)),
                holdout_digest=quality_trials.prompt_digest(prompts),
                load_digest=quality_trials.prompt_digest(quality_trials.workload(CAP)) if with_load else None,
                load_tasks=len(local) - count, identical_texts=sum(
                    a["text"] == b["text"] for a, b in zip(local[:count], cluster[:count])),
                regressions=regressions, **scores)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--local-port", type=int, required=True)
    parser.add_argument("--cluster-port", type=int, required=True)
    parser.add_argument("--image", default=quality_trials.DEFAULT_IMAGE)
    parser.add_argument("--cluster-first", action="store_true")
    parser.add_argument("--validation", action="store_true", help="Use the second independent set of four tasks.")
    parser.add_argument("--with-load", action="store_true", help="Run four extra public tasks without scoring them.")
    args = parser.parse_args(argv)
    ports = {"local": args.local_port, "cluster": args.cluster_port}
    if not all(1 <= port <= 65535 for port in ports.values()):
        parser.error("Choose valid loopback ports.")
    try:
        image, _ = quality_trials.resolve_image(args.image)
        order = ("cluster", "local") if args.cluster_first else ("local", "cluster")
        dataset = coder_validation if args.validation else None
        sides = {side: measure(ports[side], side == "local", args.with_load, dataset=dataset) for side in order}
        print(json.dumps(evaluate(sides, image, args.with_load, dataset=dataset), indent=2))
    except native.TrialError as error:
        parser.error(str(error))
    except (ValueError, KeyError, TypeError, AttributeError, OSError, http.client.HTTPException, RecursionError):
        parser.error("Incomplete quality check. Check Ramo, the OpenCode profile and the local Docker image.")


if __name__ == "__main__":
    main()
