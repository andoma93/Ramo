"""Compare matched groups of Q4 OpenCode children using the temporary LAN test.

Enter each requested mode in the requester terminal. Copy its MODE line here,
then its WORKER lines when the group finishes. Standard output contains one
JSON record per completed comparison, without prompts, answers or identifiers.
"""

import argparse
import http.client
import json
from pathlib import Path
import re
import sys

import parallel


def measure(port, password, prompts, mode, *, detailed=False):
    print(f"Enter {mode} in the requester, then paste its MODE line here.", file=sys.stderr)
    header = re.fullmatch(rf"MODE {mode} pair=(true|false) available=\d+", input().strip())
    if not header:
        raise ValueError(f"Expected confirmation of {mode}.")
    group = parallel.run(port, prompts, password=password, q4=True)
    rows = group["results"]
    lines = "PLACEMENT and WORKER pairs" if detailed else "WORKER lines"
    print(f"Paste the {len(rows)} {lines} for this group.", file=sys.stderr)
    inputs = []
    placements = []
    remote = 0
    for _ in rows:
        if detailed:
            detail = re.fullmatch(r"PLACEMENT prompt=\d+ remote=(?:true|false) slots=[12] "
                                  r"parallel=(?:true|false) calibration=(?:true|false) wait_ms=\d+ "
                                  r"run_ms=\d+ reused=(?:true|false) hedge=(?:true|false) recovered=(?:true|false)",
                                  input().strip())
            if not detail:
                raise ValueError("Expected PLACEMENT. Start the requester with RAMO_TEST_LAN_METRICS=1.")
            placements.append(dict(field.split("=") for field in detail[0].split()[1:]))
        match = re.fullmatch(r"WORKER remote=(true|false) prompt=(\d+) ms=\d+ q4=true bytes=\d+ read_ms=\d+",
                             input().strip())
        if not match:
            raise ValueError("Expected a Q4 worker measurement.")
        if detailed and (placements[-1]["remote"], placements[-1]["prompt"]) != match.groups():
            raise ValueError("Placement and worker lines disagree.")
        remote += int(match[1] == "true")
        inputs.append(int(match[2]))
    if sorted(inputs) != sorted(r["prompt_tokens"] for r in rows) or (mode == "LOCAL" and remote):
        raise ValueError("Worker placements or input lengths do not match this group.")
    if group["elapsed_ms"] <= 0 or len(rows) != len(prompts):
        raise ValueError("Incomplete group timing.")
    details = dict(placements=placements) if detailed else {}
    return dict(**details, elapsed_ms=group["elapsed_ms"], local_pair_available=header[1] == "true", remote_jobs=remote,
                prompt_tokens=[r["prompt_tokens"] for r in rows],
                completion_tokens=[r["completion_tokens"] for r in rows],
                finish=[r["finish"] for r in rows]), [r["text"] for r in rows]


def compare(port, password, prompts, limit, cluster_first):
    modes = ("CLUSTER", "LOCAL") if cluster_first else ("LOCAL", "CLUSTER")
    samples, answers = {}, {}
    for mode in modes:
        samples[mode], answers[mode] = measure(port, password, prompts, mode)
    local, cluster = samples["LOCAL"], samples["CLUSTER"]
    if local["prompt_tokens"] != cluster["prompt_tokens"]:
        raise ValueError("Prompt token counts changed between runs.")
    base, elapsed = local["elapsed_ms"], cluster["elapsed_ms"]
    return dict(max_tokens=limit, children=len(prompts), first=modes[0], local=local, cluster=cluster,
                identical_texts=sum(x == y for x, y in zip(answers["LOCAL"], answers["CLUSTER"])),
                same_output_lengths=local["completion_tokens"] == cluster["completion_tokens"],
                time_saved_percent=round(100 * (base - elapsed) / base, 2),
                over_40_percent=5 * elapsed < 3 * base)


def time_target(rounds):
    """Check repeated latency wins on comparable workloads, independently of quality."""
    if len({r["first"] for r in rounds}) < 2:
        return "unconfirmed (repeat in the other order)"
    if not all(r["over_40_percent"] for r in rounds):
        return "missed"
    for r in rounds:
        local, cluster = r["local"], r["cluster"]
        if (not 0 < cluster["remote_jobs"] < r["children"]
                or local["local_pair_available"] != cluster["local_pair_available"]
                or not r["same_output_lengths"] or min(cluster["completion_tokens"]) < 128):
            return "unconfirmed (check placement, capacity and output lengths)"
    return "met for these timings (inspect answer quality separately)"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--ramo-port", type=int, required=True, help="Port from the temporary BRIDGE line.")
    parser.add_argument("--max-tokens", type=int, choices=(128, 256, 512), required=True)
    parser.add_argument("--children", type=int, choices=(2, 4), default=4)
    parser.add_argument("--rounds", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--cluster-first", action="store_true", help="Reverse the starting order.")
    args = parser.parse_args(argv)
    workloads = json.loads(Path(__file__).with_name("long_workloads.json").read_text(encoding="utf-8"))
    prompts = workloads[str(args.max_tokens)][:args.children]
    try:
        with parallel.isolated(args.ramo_port, q4=True, max_tokens=args.max_tokens) as (port, password):
            rounds = []
            for i in range(args.rounds):
                result = compare(port, password, prompts, args.max_tokens, args.cluster_first != bool(i % 2))
                rounds.append(result)
                print(json.dumps(dict(round=i + 1, **result)), flush=True)
            print("Saving over 40% in both orders", time_target(rounds), file=sys.stderr)
    except ValueError as exc:
        parser.error(str(exc))
    except (OSError, EOFError, http.client.HTTPException):
        parser.error("Incomplete trial. Check the temporary test agents and OpenCode.")


if __name__ == "__main__":
    main()
