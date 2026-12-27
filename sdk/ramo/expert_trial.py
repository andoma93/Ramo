"""Alternate local and delegated Qwen3 inference with a single weight upload."""

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

from .client import Client, RamoError, Terms, _integer
from ._expert_wire import STAGE_GRANTS
from .model import LocalModel

PROMPT = "The capital of Italy is"
UNSEEN = "The largest planet in the Solar System is"


def _measure(model, prompt, limit, reference=None, storage=None):
    if storage is not None:
        before = (storage.calls, storage.sent_bytes, storage.received_bytes, storage.compute_ms)
    start = time.perf_counter()
    result = model.generate(prompt, max_tokens=limit)
    wall = (time.perf_counter() - start) * 1000
    ids = result.token_ids
    if (not isinstance(ids, tuple) or not 2 <= len(ids) <= limit or
            any(type(i) is not int or not 0 <= i < 2**31 for i in ids)):
        raise RamoError("Missing, short or invalid generation. No speed comparison is valid.")
    if reference is not None and ids != reference:
        # A mismatch invalidates the run. Never log the prompt or generated IDs.
        common = next((i for i, (a, b) in enumerate(zip(ids, reference)) if a != b),
                      min(len(ids), len(reference)))
        raise RamoError(f"Different outputs after {common} matching tokens "
                        f"(expected {len(reference)}, got {len(ids)}). No speed comparison is valid.")
    row = dict(ttft_ms=result.ttft_ms, elapsed_ms=result.elapsed_ms, decode_tps=result.decode_tps,
               peak_bytes=result.peak_bytes, wall_ms=wall)
    if (any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for v in row.values())
            or result.elapsed_ms < result.ttft_ms):
        raise RamoError("Missing or invalid MLX measurements.")
    if storage is not None:
        row.update(calls=storage.calls - before[0], sent=storage.sent_bytes - before[1],
                   received=storage.received_bytes - before[2], wait_ms=storage.compute_ms - before[3])
    return ids, row


def _stats(rows):
    return {key: median(r[key] for r in rows) for key in rows[0]}


def _sample(model, storage, mode, prompt, limit, reference):
    model._run("placement", mode=mode)
    ids, row = _measure(model, prompt, limit, reference, storage)
    if mode == "local":
        if any(row[key] != 0 for key in ("calls", "sent", "received", "wait_ms")):
            raise RamoError("The local control used a peer.")
    elif min(row[key] for key in ("calls", "sent", "received", "wait_ms")) <= 0:
        raise RamoError("The peer did not execute the selected layer.")
    return ids, row


def compare(model, storage, reference, *, limit=8, repetitions=10):
    """Use a retained local control, then drop it to measure actual MLX savings."""
    _integer(repetitions, 2, 20)
    _integer(limit, 2, 128)
    if repetitions % 2:
        raise ValueError("Provide an even number of pairs.")
    _, first = _sample(model, storage, "remote", PROMPT, limit, reference)
    samples = {"local": [], "remote": []}
    for i in range(repetitions):
        for mode in (("local", "remote") if i % 2 == 0 else ("remote", "local")):
            _, row = _sample(model, storage, mode, PROMPT, limit, reference)
            samples[mode].append(row)
    other, here = _sample(model, storage, "local", UNSEEN, limit, None)
    _, there = _sample(model, storage, "remote", UNSEEN, limit, other)
    _, dropped = _sample(model, storage, "release_control", PROMPT, limit, reference)
    local, remote = map(_stats, (samples["local"], samples["remote"]))
    wins = sum(r["wall_ms"] < l["wall_ms"] for l, r in zip(samples["local"], samples["remote"]))
    return dict(pairs=repetitions, paired_wins=wins, same_ids=True, tokens=len(reference),
                unseen_tokens=len(other), load_ms=model.load_ms, upload_ms=storage.upload_ms,
                bank_bytes=storage.bytes_written, first_remote=first,
                remote_start_ms=model.load_ms + storage.upload_ms + first["wall_ms"],
                local=local, remote=remote, held_out=dict(local=here, remote=there),
                payload_per_output_token=(remote["sent"] + remote["received"]) / len(reference),
                wall_change_percent=100 * (remote["wall_ms"] / local["wall_ms"] - 1),
                after_drop=dropped, mlx_peak_reduction_bytes=local["peak_bytes"] - dropped["peak_bytes"],
                samples=samples)


def _terms(stage_layers):
    if stage_layers is None:
        return Terms(384, 600, "qwen", model=True, cpu=True, gpu=True)
    count = _integer(stage_layers, 1, len(STAGE_GRANTS))
    return Terms(STAGE_GRANTS[count - 1], 600, "stage", model=True, cpu=True, gpu=True)


def _request(client, link, terms, *, adaptive=False):
    from .__main__ import accept, verify, _peer_label
    client.select([link], browse=True)
    nearby = client.discover(4)
    if not nearby:
        raise RamoError("No compatible provider on this link.")
    for i, peer in enumerate(nearby, 1):
        print(f"{i}. {_peer_label(peer)}")
    n = _integer(int(input("Provider number: ")), 1, len(nearby))
    return client.request(nearby[n - 1], terms, link=link, verify=verify, accept=accept if adaptive else None)


def _auto_options(parser):
    parser.add_argument("--auto-stage", type=int, choices=range(1, len(STAGE_GRANTS) + 1),
                        help="Measure the approved route and delegate up to this many consecutive layers")
    parser.add_argument("--target-mib", type=int, help="Local weights to offload in MiB, default uses live memory")
    parser.add_argument("--max-rtt-ms", type=float, help="Maximum p95 latency for automatic placement (default 15)")


def _check_auto(args):
    if args.auto_stage is None:
        if args.target_mib is not None or args.max_rtt_ms is not None:
            raise ValueError("Placement targets require --auto-stage.")
        return
    if not (args.resident_layers and 0 <= args.layer < args.resident_layers <= 48
            and args.layer + args.auto_stage <= args.resident_layers):
        raise ValueError("The maximum stage must fit in the resident Qwen3 layers.")
    if args.target_mib is not None and not 0 <= args.target_mib <= 65536:
        raise ValueError("Choose a target between 0 and 65536 MiB.")
    if args.max_rtt_ms is not None and not 0 < args.max_rtt_ms <= 1000:
        raise ValueError("Choose a positive p95 latency up to 1000 ms.")


def _choose(args, lease):
    from .placement import plan_stage
    plan = plan_stage(lease, resident_layers=args.resident_layers, layer=args.layer,
                      max_layers=args.auto_stage, target_mib=args.target_mib or 0,
                      max_rtt_ms=args.max_rtt_ms or 15.0)
    print(f"Selected {plan.layers} remote layers. {plan.reason}", flush=True)
    return plan


def trial(args):
    terms = replace(_terms(args.stage_layers or args.auto_stage), unlimited=args.unlimited)
    with Client(args.agent, persistent=args.persistent, reconnect=args.persistent) as client:
        if not client.budget["maximumMiB"]:
            raise RamoError("No available memory headroom.")
        with LocalModel("mlx", args.model, cpu=True, gpu=True, stream=True,
                        resident_layers=args.resident_layers, timeout=600) as model:
            reference, cold = _measure(model, PROMPT, args.max_tokens)
            print("Local baseline complete. Select a trusted provider.", flush=True)
            lease = _request(client, args.link, terms, adaptive=bool(args.auto_stage))
            try:
                plan = _choose(args, lease) if args.auto_stage else None
                if plan and not plan.remote:
                    if lease.status()["used"]:
                        raise RamoError("Unexpected provider allocation.")
                    return dict(placement=asdict(plan), stage_layers=0, cold_local=cold, pairs=0)
                count = plan.layers if plan else args.stage_layers
                options = dict(layer=args.layer, share_weights=True, share_activations=True, compare=True)
                placement = (model.remote_stage(lease, layers=count, **options)
                             if count else model.remote_experts(lease, **options))
                with placement as storage:
                    print("Weights uploaded. Comparing placements.", flush=True)
                    report = compare(model, storage, reference, limit=args.max_tokens,
                                     repetitions=args.repetitions)
                    report.update(cold_local=cold, local_start_ms=model.load_ms + cold["wall_ms"],
                                  layer=args.layer, resident_layers=args.resident_layers,
                                  workload=terms.workload, stage_layers=count, grant_mib=lease.terms.mib,
                                  unlimited=lease.terms.unlimited)
                    if plan:
                        report["placement"] = asdict(plan)
                    if lease.status()["route"] != args.link or lease.status()["used"] != storage.bytes_written:
                        raise RamoError("Unexpected route or provider allocation.")
                    report["route_metrics"] = [{k: v for k, v in rec.items() if k != "link"}
                                               for rec in lease.metrics if rec["selected"]]
                if lease.status()["used"] != 0:
                    raise RamoError("Provider release could not be verified.")
            finally:
                lease.close()
            if client.total_mib:
                raise RamoError("Grant still active.")
            report["released_bytes_in_use"] = 0
            return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    _auto_options(parser)
    parser.add_argument("--agent")
    identity = parser.add_mutually_exclusive_group()
    identity.add_argument("--persistent", action="store_true", default=True,
                          help="Use the stable SDK identity shared by this OS account (default)")
    identity.add_argument("--temporary", action="store_false", dest="persistent",
                          help="Use a one-time identity without saved trust")
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--unlimited", action="store_true", default=True,
                          help="Request no time limit if trusted, otherwise 600 s (default)")
    duration.add_argument("--timed", action="store_false", dest="unlimited", help="Always request 600 s")
    parser.add_argument("--model", required=True, help="Local MLX Qwen3 MoE directory")
    parser.add_argument("--link", required=True, help="One trusted interface ID")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--stage-layers", type=int, choices=range(1, len(STAGE_GRANTS) + 1),
                        help="Delegate this many complete decoder layers starting at --layer.")
    parser.add_argument("--resident-layers", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--repetitions", type=int, choices=range(2, 21, 2), default=10)
    for flag in ("cpu", "gpu", "share-weights", "share-activations"):
        parser.add_argument("--" + flag, action="store_true", required=True)
    parser.add_argument("--report", type=Path, help="New local JSON file without prompts or identities")
    args = parser.parse_args(argv)
    try:
        _check_auto(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.auto_stage and args.stage_layers:
        parser.error("Choose either --auto-stage or --stage-layers.")
    if (not 0 <= args.layer < args.resident_layers <= 255 or not 2 <= args.max_tokens <= 128
            or args.repetitions % 2):
        parser.error("Choose a resident expert layer and 2 to 128 tokens.")
    if args.stage_layers and (args.layer + args.stage_layers > args.resident_layers or args.resident_layers > 48):
        parser.error("The full stage must be resident within the 48-layer model.")
    try:
        if args.report and args.report.exists():
            raise ValueError("Choose a new report file.")
        count = args.stage_layers or args.auto_stage
        if args.persistent:
            print("Using the stable Ramo tools identity shared by this OS account. Use --temporary for one-time access.")
        if count:
            print(f"Sharing up to {count} full decoder layers and hidden states with a trusted provider. "
                  f"Inputs can reveal tokens. The provider holds KV state. Requesting {_terms(count).mib} MiB.")
        else:
            print("One bank and input activations will be shared. Use only a trusted provider and model.")
        data = json.dumps(trial(args), allow_nan=False)
        if args.report:
            with args.report.open("x", encoding="utf-8") as out:
                out.write(data + "\n")
        print(data)
        return 0
    except (RamoError, ValueError, OSError, EOFError, KeyboardInterrupt) as exc:
        print(str(exc) if isinstance(exc, RamoError) else "Trial interrupted or invalid input.",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
