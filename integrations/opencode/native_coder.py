"""Measure Qwen2.5 Coder or Qwen3.5 9B on Ramo's native OpenCode bridge.

Start local-only and cluster trials on the same bridge by choosing the same
port twice. The local side always sends X-Ramo-Local-Only. Only the original
public tasks are submitted. Grading starts after all timed trials.
Only a full mixed-budget run can qualify for the strict 80% target.

Example
  python3 native_coder.py --local-port 19427 --cluster-port 19427 --warmup
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import http.client
import http.server
import json
import re
import statistics
import sys
import threading
import time

import coder_trials
import parallel
import quality_rates
import quality_trials


MODEL = parallel.QWEN_CODER_MODEL["modelID"]
CAPS = (512, 256, 128)
MAX_STREAM = 1 << 20


class TrialError(RuntimeError):
    """Fixed diagnostic messages that exclude untrusted input and output."""


def coder_model(qwen35):
    return parallel.QWEN35_MODEL["modelID"] if qwen35 else MODEL


def parse_stream(raw, cap, *, model=MODEL):
    """Accept only the bridge's text-only stream ending in one usage event."""
    text, finish, usage, done = [], None, None, False
    for line in raw.decode("utf-8").split("\n"):
        line = line.rstrip("\r")
        if not line or line.startswith(":"):
            continue
        if done or not line.startswith("data: "):
            raise TrialError("Unexpected event after or outside the Ramo stream.")
        if line == "data: [DONE]":
            done = True
            continue
        frame = json.loads(line[6:])
        if (frame["model"] != model or frame["object"] != "chat.completion.chunk"
                or frame.get("error") or usage is not None):
            raise TrialError("Unexpected model, stream error or repeated usage.")
        if not frame["choices"]:
            if frame["choices"] != [] or finish is None:
                raise TrialError("Unexpected usage event.")
            usage = frame["usage"]
            continue
        choice, = frame["choices"]
        delta = choice["delta"]
        if (finish is not None or choice["index"] != 0 or set(delta) - {"role", "content"}
                or delta.get("role", "assistant") != "assistant"):
            raise TrialError("Unexpected assistant content.")
        text.append(delta.get("content", ""))
        finish = choice["finish_reason"]
    answer = "".join(text)
    if not done or not answer.strip() or finish not in ("stop", "length") or not usage:
        raise TrialError("Incomplete Ramo completion or missing usage.")
    prompt, reply = usage["prompt_tokens"], usage["completion_tokens"]
    if (type(prompt) is not int or not 1 <= prompt <= parallel.CODER_PROMPT_TOKENS or type(reply) is not int or not 1 <= reply <= cap
            or finish == "length" and reply != cap or usage["total_tokens"] != prompt + reply):
        raise TrialError("Invalid token usage or requested ceiling exceeded.")
    return dict(text=answer, finish=finish, prompt_tokens=prompt, completion_tokens=reply)


def forward(port, local, prompt, cap, *, review=False, qwen35=False):
    # Rebuild the validated envelope. No credentials, working directory,
    # session identifiers or other OpenCode environment data cross this hop.
    model = coder_model(qwen35)
    payload = dict(model=model, stream=True, max_tokens=cap, stream_options={"include_usage": True},
                   messages=[dict(role="system", content=parallel.Q4_INSTRUCTION), dict(role="user", content=prompt)])
    headers = {"Content-Type": "application/json"}
    if review:
        if local or cap < 384:
            raise TrialError("Peer review requires a long cluster request.")
        headers["X-Ramo-Review"] = "1"
    if local:
        headers["X-Ramo-Local-Only"] = "1"
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1810)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(payload), headers)
        res = conn.getresponse()
        if res.status != 200 or res.headers.get_content_type() != "text/event-stream":
            raise TrialError(f"Expected a Ramo stream, received HTTP {res.status}.")
        placement = res.getheader("X-Ramo-Placement")
        if placement not in ("local", "remote") or local and placement != "local":
            raise TrialError("Missing or unexpected Ramo placement.")
        timing = dict(placement=placement)
        for key in ("Queue", "Run", "Estimate"):
            value = res.getheader("X-Ramo-" + key + "-Ms")
            if value is not None:
                if not re.fullmatch(r"[0-9]{1,7}", value):
                    raise TrialError("Invalid Ramo timing header.")
                timing[key.lower() + "_ms"] = int(value)
        if review:
            timing["review"] = res.getheader("X-Ramo-Review")
            if timing["review"] not in ("skipped", "kept", "revised"):
                raise TrialError("Missing or invalid review status.")
            for key in ("Review-Ms", "Review-Tokens", "Draft-Tokens"):
                value = res.getheader("X-Ramo-" + key)
                if not value or not re.fullmatch(r"[0-9]{1,7}", value):
                    raise TrialError("Missing or invalid review receipt.")
                timing[key.lower().replace("-", "_")] = int(value)
            if (not 1 <= timing["draft_tokens"] <= cap or timing["review_tokens"] > cap
                    or (timing["review"] == "skipped") != (timing["review_tokens"] == 0)
                    or placement == "remote" and timing["review"] != "skipped"):
                raise TrialError("Invalid review token count.")
        elif res.getheader("X-Ramo-Review") is not None:
            raise TrialError("Unexpected peer review.")
        raw = res.read(MAX_STREAM + 1)
        if len(raw) > MAX_STREAM:
            raise TrialError("Oversized Ramo stream.")
        answer = parse_stream(raw, cap, model=model)
        if review:
            source = "review_tokens" if timing["review"] == "revised" else "draft_tokens"
            if answer["completion_tokens"] != timing[source]:
                raise TrialError("Review receipt differs from the delivered answer.")
        return raw, answer, timing
    finally:
        conn.close()


def warmup(port, local, *, qwen35=False):
    start = time.monotonic_ns()

    def request(i):
        _, _, timing = forward(port, local, f"Reply with only the number {i}.", 16, qwen35=qwen35)
        return timing["placement"]

    with ThreadPoolExecutor(max_workers=6) as pool:
        placements = list(pool.map(request, range(1, 7)))
    return dict(elapsed_ms=round((time.monotonic_ns()-start)/1e6), remote_completions=placements.count("remote"))


class Relay:
    """One loopback-only observer per budget. All scheduling belongs to Ramo."""

    def __init__(self, port, local, cap, *, review=False, qwen35=False):
        self.port, self.local, self.cap = port, local, cap
        self.review = review
        self.qwen35 = qwen35
        self.profile = {"qwen35": True} if qwen35 else {"qwen_coder": True}
        self.prompts = quality_trials.workload(cap)
        self.lock = threading.Lock()
        self.receipts = {}
        self.error = None

    def dispatch(self, doc):
        try:
            index = coder_trials.task_id(doc, self.prompts, self.cap, model=coder_model(self.qwen35))
            with self.lock:
                if index in self.receipts:
                    raise TrialError("Duplicate OpenCode child request.")
                self.receipts[index] = None
            start = time.monotonic_ns()
            options = {"review": True} if self.review else {}
            if self.qwen35:
                options["qwen35"] = True
            raw, answer, timing = forward(self.port, self.local, self.prompts[index], self.cap, **options)
            end = time.monotonic_ns()
            with self.lock:
                self.receipts[index] = (answer, start, end, timing)
            return raw
        except (ValueError, KeyError, TypeError, AttributeError, OSError, http.client.HTTPException,
                RecursionError, TrialError) as err:
            with self.lock:
                if self.error is None:
                    self.error = err if isinstance(err, TrialError) else TrialError("Invalid or missing Ramo receipt.")
            raise self.error from None

    @contextmanager
    def server(self):
        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), coder_trials.Handler) as server:
            server.dispatch = self.dispatch
            threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
            try:
                with parallel.isolated(server.server_port, max_tokens=self.cap, **self.profile) as credentials:
                    yield credentials
            finally:
                server.shutdown()

    def validate(self, origin, results):
        if self.error:
            raise self.error
        if len(results) != 4 or len(self.receipts) != 4 or not all(self.receipts.values()):
            raise TrialError("Missing child completion.")
        rows = []
        for i, row in enumerate(results):
            answer, start, end, timing = self.receipts[i]
            if (start < origin or end <= start or answer["text"].strip() != row["text"].strip()
                    or any(row[k] != answer[k] for k in ("finish", "prompt_tokens", "completion_tokens"))):
                raise TrialError("OpenCode result differs from the measured Ramo completion.")
            rows.append(dict(answer, **timing, arrival_ms=round((start-origin)/1e6, 3),
                             end_ms=round((end-origin)/1e6, 3)))
        return rows


def measure(port, local, caps, *, qwen35=False, shared=False):
    # Each parent has its own output ceiling. Include all session creation
    # from the common start through the last child response.
    return measure_wave({cap: Relay(port, local, cap, qwen35=qwen35) for cap in caps}, shared=shared)


@contextmanager
def shared_server(relays):
    """Use one temporary OpenCode process and keep each group's receipts separate."""
    first = next(iter(relays.values()))
    routes = {}
    for relay in relays.values():
        if (relay.profile != first.profile or relay.port != first.port or relay.local != first.local
                or len(relay.prompts) != 4 or relay.cap not in CAPS):
            raise TrialError("Inconsistent shared OpenCode groups.")
        for prompt in relay.prompts:
            key = (relay.cap, prompt)
            if key in routes:
                raise TrialError("Ambiguous shared OpenCode request.")
            routes[key] = relay

    def dispatch(doc):
        try:
            relay = routes[doc["max_tokens"], doc["messages"][1]["content"]]
        except (KeyError, TypeError, IndexError):
            raise TrialError("Unknown shared OpenCode request.") from None
        # The selected relay checks the full envelope and exact model ID.
        return relay.dispatch(doc)

    class Server(http.server.ThreadingHTTPServer):
        request_queue_size = 32

    with Server(("127.0.0.1", 0), coder_trials.Handler) as server:
        server.dispatch = dispatch
        threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
        try:
            with parallel.isolated(server.server_port, max_tokens=512, **first.profile, shared=True) as credentials:
                yield credentials
        finally:
            server.shutdown()


def measure_wave(relays, *, shared=False):
    """Start independent parents together and stop after the last answer."""
    caps = tuple(relays)
    with ExitStack() as stack:
        if shared:
            servers = dict.fromkeys(caps, stack.enter_context(shared_server(relays)))
        else:
            servers = {cap: stack.enter_context(relay.server()) for cap, relay in relays.items()}
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(caps)))

        def run(cap):
            server, password = servers[cap]
            relay = relays[cap]
            profile = dict(relay.profile, shared_cap=relay.cap) if shared else relay.profile
            result = parallel.run(server, relay.prompts, password=password, **profile)
            return time.monotonic_ns(), result

        origin = time.monotonic_ns()
        try:
            groups = dict(zip(caps, pool.map(run, caps)))
        except (ValueError, OSError, http.client.HTTPException):
            for relay in relays.values():
                if relay.error:
                    raise relay.error from None
            raise
        elapsed = round((max(end for end, _ in groups.values()) - origin)/1e6)
        if shared:
            ids = [r["parent_id"] for _, r in groups.values()]
            ids.extend(x["session_id"] for _, r in groups.values() for x in r["results"])
            if len(set(ids)) != 5 * len(caps):
                raise TrialError("Shared OpenCode sessions must be distinct.")
        replies = {cap: relays[cap].validate(origin, result["results"]) for cap, (_, result) in groups.items()}
    return elapsed, replies


def total(tasks, elapsed):
    return dict(elapsed_ms=elapsed, tasks=len(tasks), solved=sum(x["solved"] for x in tasks),
                solved_at_least_128_tokens=sum(x["solved"] and x["completion_tokens"] >= 128 for x in tasks),
                solved_at_least_256_tokens=sum(x["solved"] and x["completion_tokens"] >= 256 for x in tasks),
                solved_at_least_384_tokens=sum(x["solved"] and x["completion_tokens"] >= 384 for x in tasks),
                passed=sum(x["passed"] for x in tasks), cases=sum(x["cases"] for x in tasks),
                truncated=sum(x["status"] == "truncated" for x in tasks),
                completion_tokens=sum(x["completion_tokens"] for x in tasks),
                remote_completions=sum(x["placement"] == "remote" for x in tasks))


def rates(local, cluster):
    result = quality_rates.compare_rates(local, cluster)
    # Compare exact throughput ratios before rounding the displayed rates.
    baseline = local["solved"] * cluster["elapsed_ms"]
    measured = cluster["solved"] * local["elapsed_ms"]
    result["over_60_percent"] = baseline > 0 and 5 * measured > 8 * baseline
    result["over_80_percent"] = baseline > 0 and 5 * measured > 9 * baseline
    return result


def valid_timing(task, elapsed):
    """Queue and execution must fit inside the observed request and batch."""
    run, queue = task.get("run_ms"), task.get("queue_ms")
    start, end = task.get("arrival_ms"), task.get("end_ms")
    review = task.get("review_ms", 0)
    return (type(run) is int and run > 0 and type(queue) is int and queue >= 0
            and type(review) is int and review >= 0
            and type(start) in (float, int) and type(end) in (float, int)
            and 0 <= start < end <= elapsed + 0.5 and queue + run + review <= end - start + 1)


def score_pair(cycle, first, sides, caps, image):
    details = {}
    totals = []
    for side in ("local", "cluster"):
        elapsed, groups = sides[side]
        tasks = []
        for cap in caps:
            rows = groups[cap]
            grades = quality_trials.score_group(cap, rows, elapsed, image)["tasks"]
            for row, grade in zip(rows, grades):
                info = {k: row[k] for k in ("finish", "prompt_tokens", "completion_tokens", "placement",
                                            "arrival_ms", "end_ms", "queue_ms", "run_ms", "estimate_ms") if k in row}
                tasks.append(dict(grade, cap=cap, **info))
        totals.append(total(tasks, elapsed))
        details[side] = tasks
    same = sum(x["text"] == y["text"] for cap in caps for x, y in
               zip(sides["local"][1][cap], sides["cluster"][1][cap]))
    return compare_receipts(cycle, first, details, totals, same, complete=sorted(caps) == sorted(CAPS))


def compare_receipts(cycle, first, details, totals, same, *, complete):
    if totals[0]["remote_completions"]:
        raise TrialError("The local control sent work to a peer.")
    pairs = list(zip(details["local"], details["cluster"]))
    matching = all(a["prompt_tokens"] == b["prompt_tokens"] for a, b in pairs)
    regressions = [a["task"] for a, b in pairs if quality_rates._regressed(a, b, a["cap"])]
    # Bound the active window conservatively. The measured round trip can
    # include queueing and transport. A run must start no later than end-run
    # and end no earlier than arrival+queue+run, allowing 1ms for rounding.
    def active(x):
        # A separate review follows primary execution. Its time counts in
        # wall time, but never as evidence of overlapping primary requests.
        return (x["end_ms"] - x.get("review_ms", 0) - x["run_ms"] + 1,
                x["arrival_ms"] + x["queue_ms"] + x["run_ms"] - 1)

    verified = {side: [x for x in details[side] if valid_timing(x, total["elapsed_ms"])]
                for side, total in zip(("local", "cluster"), totals, strict=True)}
    timing_verified = all(len(verified[side]) == len(details[side]) for side in details)

    def peak(side):
        spans = [active(x) for x in verified[side]]
        return max((sum(start <= t < end for start, end in spans) for t, _ in spans), default=0)

    local = [active(x) for x in verified["cluster"] if x["placement"] == "local"]
    remote = [active(x) for x in verified["cluster"] if x["placement"] == "remote"]
    mixed = any(max(a, c) < min(b, d) for a, b in remote for c, d in local)
    # Both timestamps come from the same client. A positive gap means the
    # last local response arrived later. This does not measure GPU idle time.
    gap = None
    if timing_verified and mixed and not any(x.get("review") for x in details["cluster"]):
        def last(place):
            return max(x["end_ms"] for x in details["cluster"] if x["placement"] == place)
        gap = round(last("local") - last("remote"), 3)
    peaks = {side: peak(side) for side in details}
    result = rates(*totals)
    comparable = mixed and peaks["local"] == 4 and matching and not regressions
    return dict(cycle=cycle, first=first, details=details, identical_texts=same, matching_prompt_tokens=matching,
                mixed_in_flight=mixed, concurrent_runs=peaks, timing_verified=timing_verified, regressions=regressions,
                last_local_minus_remote_ms=gap, qualifies=comparable and result["over_60_percent"],
                qualifies_80=comparable and timing_verified and complete and result["over_80_percent"],
                **result)


def summarize(rows, caps):
    return summarize_pairs(rows, caps, complete=sorted(caps) == sorted(CAPS))


def long_answers(tasks):
    """Include truncated answers in the denominator, even when none passed."""
    counts = total([x for x in tasks if x["completion_tokens"] >= 384], 0)
    return {k: counts[k] for k in ("tasks", "solved", "passed", "cases", "truncated")}


def placement_diagnostics(rows):
    """Compare each cluster job with its own local control. Remote jobs
    are pooled because the reports omit provider identities. A change in
    score cannot establish which device or scheduling decision caused it.
    """
    groups = {"local": [], "remote": []}
    for row in rows:
        # A reviewer may have replaced the original answer.
        if (row.get("last_local_minus_remote_ms") is None or not row["matching_prompt_tokens"]
                or not row["timing_verified"] or not row["mixed_in_flight"]):
            return None
        details = row["details"]
        if len(details["local"]) != len(details["cluster"]):
            return None
        for a, b in zip(details["local"], details["cluster"]):
            if (a["placement"] != "local" or b["placement"] not in groups or b.get("review")
                    or not valid_timing(a, row["local"]["elapsed_ms"])
                    or not valid_timing(b, row["cluster"]["elapsed_ms"])
                    or any(a.get(k) != b.get(k) for k in ("task", "group", "cap", "prompt_tokens"))):
                return None
            groups[b["placement"]].append((a, b))
    result = {}
    for place, pairs in groups.items():
        if not pairs:
            return None
        tasks = [b for _, b in pairs]
        # Forecasts exclude queueing. Missing estimates are not zeroes.
        errors = [x["run_ms"] - x["estimate_ms"] for x in tasks
                  if type(x.get("estimate_ms")) is int and x["estimate_ms"] > 0]
        direction = 1 if place == "local" else -1
        gaps = (direction * r["last_local_minus_remote_ms"] for r in rows)
        late = [gap for gap in gaps if gap > 0]
        result[place] = dict(
            tasks=len(tasks), at_least_384_tokens=long_answers(tasks),
            regressions=sum(quality_rates._regressed(a, b, a["cap"]) for a, b in pairs),
            checks_delta=sum(b["passed"] - a["passed"] for a, b in pairs),
            solved_delta=sum(b["solved"] - a["solved"] for a, b in pairs),
            median_run_ms=statistics.median(x["run_ms"] for x in tasks),
            median_queue_ms=statistics.median(x["queue_ms"] for x in tasks),
            estimates=len(errors), median_run_minus_estimate_ms=statistics.median(errors) if errors else None,
            median_absolute_error_ms=statistics.median(map(abs, errors)) if errors else None,
            finished_last=len(late), median_late_by_ms=round(statistics.median(late), 4) if late else None)
    return result


def summarize_pairs(rows, caps, *, complete):
    if not rows:
        raise TrialError("No complete native comparisons.")
    summary = rates(*[{k: sum(row[side][k] for row in rows) for k in rows[0][side] if k != "solved_per_minute"}
                      for side in ("local", "cluster")])
    by_budget = {}
    for cap in caps:
        by_budget[cap] = {}
        for side in ("local", "cluster"):
            tasks = [x for row in rows for x in row["details"][side] if x["cap"] == cap]
            counts = total(tasks, 0)
            del counts["elapsed_ms"]  # Overlapping budget groups have no separate rate.
            by_budget[cap][side] = counts
    cycles = {r["cycle"] for r in rows}
    repeated = len(cycles) >= 3 and len(rows) == len(cycles)*2 and (
        {(r["cycle"], r["first"]) for r in rows} == {(c, s) for c in cycles for s in ("local", "cluster")})
    gaps = [abs(r["last_local_minus_remote_ms"]) for r in rows if r.get("last_local_minus_remote_ms") is not None]
    return dict(pairs=len(rows), both_orders_three_cycles=repeated, by_budget=by_budget,
                at_least_384_tokens={side: long_answers(x for r in rows for x in r["details"][side])
                                     for side in ("local", "cluster")},
                by_cluster_placement=placement_diagnostics(rows),
                median_finish_gap_ms=statistics.median(gaps) if len(gaps) == len(rows) else None,
                identical_texts=sum(r["identical_texts"] for r in rows),
                quality_preserved=all(not r["regressions"] for r in rows),
                stable_over_60_percent=repeated and summary["over_60_percent"] and all(r["qualifies"] for r in rows),
                stable_over_80_percent=(repeated and complete and summary["over_80_percent"]
                                        and all(r.get("qualifies_80", False) for r in rows)),
                **summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--local-port", required=True, type=int)
    parser.add_argument("--cluster-port", required=True, type=int)
    parser.add_argument("--cycles", type=int, choices=range(1, 9), help="Default 3, or 1 for --single-order.")
    parser.add_argument("--single-order", action="store_true", help="Run just the first pair of each cycle.")
    parser.add_argument("--cluster-first", action="store_true")
    parser.add_argument("--suite", choices=CAPS, type=int, help="Test one four-child group instead of the full queue.")
    parser.add_argument("--shared-server", action="store_true",
                        help="Use one isolated OpenCode process per side with independent parent groups.")
    parser.add_argument("--qwen35", action="store_true", help="Require Qwen3.5 9B for both sides.")
    parser.add_argument("--warmup", action="store_true", help="Send six separate short prompts per side before timing.")
    parser.add_argument("--image", default=quality_trials.DEFAULT_IMAGE)
    args = parser.parse_args(argv)
    ports = {"local": args.local_port, "cluster": args.cluster_port}
    if not all(1 <= port <= 65535 for port in ports.values()):
        parser.error("Choose valid loopback ports.")
    caps = (args.suite,) if args.suite else CAPS
    cycles = args.cycles or (1 if args.single_order else 3)
    orders = ("cluster", "local") if args.cluster_first else ("local", "cluster")
    timed, warmups = [], {}
    try:
        image, _ = quality_trials.resolve_image(args.image)
        if args.warmup:
            for side in orders:
                warmups[side] = warmup(ports[side], side == "local", qwen35=args.qwen35)
                print("Warmup", side, warmups[side], file=sys.stderr, flush=True)
        for cycle in range(1, cycles+1):
            for first in orders[:1] if args.single_order else orders:
                sides = {}
                for side in (first, "cluster" if first == "local" else "local"):
                    elapsed, replies = sides[side] = measure(
                        ports[side], side == "local", caps, qwen35=args.qwen35, shared=args.shared_server)
                    remote = sum(r["placement"] == "remote" for rows in replies.values() for r in rows)
                    print("Cycle", cycle, side, elapsed, "ms,", remote, "remote", file=sys.stderr, flush=True)
                timed.append((cycle, first, sides))
        print("Scoring in isolated containers.", file=sys.stderr, flush=True)
        rows = [score_pair(*trial, caps, image) for trial in timed]
        digests = {cap: quality_trials.prompt_digest(quality_trials.workload(cap)) for cap in caps}
        print(json.dumps(dict(model=coder_model(args.qwen35), shared_server=args.shared_server,
                              prompt_digests=digests, warmups=warmups, rows=rows,
                              summary=summarize(rows, caps)), indent=2))
    except TrialError as error:
        parser.error(str(error))
    except (ValueError, KeyError, TypeError, AttributeError, OSError, http.client.HTTPException, RecursionError):
        parser.error("Incomplete trial. Check Ramo, the OpenCode profile and the local Docker image.")


if __name__ == "__main__":
    main()
