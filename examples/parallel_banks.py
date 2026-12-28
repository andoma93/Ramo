"""Measure two independent Qwen3 answers with one shared pool and one bank.

Each run uses one model and the same two public 12-prompt schedules. A helper
is a single-Mac IPC control. A physical peer requires an existing trusted
desktop pairing and explicit permission to share weights and activations.
"""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
from time import monotonic_ns as now
from types import SimpleNamespace

from ramo import RamoError
from ramo._bank_pipeline import BankQueue, overlap_ns, pipeline
from ramo._expert_wire import MAX_ROWS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cluster_reads as cluster
import expert_stability as local


LOCAL = ("local", "interleaved", "dual", "grouped")
REMOTE = ("serial", "prefill", "overlap", "grouped_peer", "independent", "hybrid")
PAIRED = ("dual", "interleaved", "grouped", "grouped_peer", "overlap", "independent", "hybrid")


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--model", type=Path, required=True)
    for flag in ("cpu", "gpu"):
        p.add_argument("--" + flag, action="store_true", required=True)
    p.add_argument("--cache-mib", type=int, default=5120)
    p.add_argument("--mode", choices=LOCAL + REMOTE + ("auto",), required=True)
    p.add_argument("--helper", type=Path, help="Local control with a trusted packaged ramo-expert")
    p.add_argument("--agent", type=Path)
    p.add_argument("--link")
    p.add_argument("--fingerprint", type=cluster.fingerprint)
    p.add_argument("--requester-fingerprint", type=cluster.fingerprint)
    p.add_argument("--share-weights", action="store_true")
    p.add_argument("--share-activations", action="store_true")
    p.add_argument("--timed-provider", action="store_true", help="Both agents must support timing opcode 7")
    p.add_argument("--require-transport", choices=("usb", "wifi", "thunderbolt"),
                   help="Check the active macOS path before upload and after release")
    p.add_argument("--control", type=Path, help="Verified local result JSON for automatic placement")
    p.add_argument("--candidate", type=Path, help="Matching physical peer result JSON for automatic placement")
    p.add_argument("--calibration", type=Path, help="Four fresh runs from cluster_trial.py on this route")
    p.add_argument("--goal", choices=("throughput", "latency"), help="Automatic placement goal (default throughput)")
    p.add_argument("--profile-pairs", action="store_true", help="Profile local pairs in a separate run")
    args = p.parse_args(argv)
    if args.profile_pairs and args.mode not in LOCAL:
        p.error("Pair profiling requires a local control.")
    if not 4096 <= args.cache_mib <= 6000:
        p.error("Use a cache between 4,096 and 6,000 MiB.")
    peer = (args.agent, args.link, args.fingerprint, args.requester_fingerprint,
            args.share_weights, args.share_activations)
    if args.mode == "auto":
        goal = args.goal or "throughput"
        if args.helper:
            p.error("Auto requires physical peer measurements.")
        if args.calibration:
            if not args.require_transport or args.control or args.candidate:
                p.error("Use a single calibration file and its verified transport.")
            args.mode = calibrated(json.loads(args.calibration.read_text()), args.cache_mib,
                                   args.require_transport, goal)
        else:
            if not (args.control and args.candidate) or args.require_transport:
                p.error("Use --calibration for verified routes or both legacy measurement files.")
            args.mode = choose(json.loads(args.control.read_text()), json.loads(args.candidate.read_text()),
                               args.cache_mib, goal=goal)
    elif args.control or args.candidate or args.calibration or args.goal:
        p.error("Only auto uses calibration files.")
    elif args.mode in LOCAL and (args.helper or any(peer) or args.timed_provider or args.require_transport):
        p.error("Local controls do not use a provider or sharing permissions.")
    if args.mode in REMOTE:
        if args.helper:
            if any(peer) or args.require_transport:
                p.error("Choose either a local helper or a physical peer.")
            args.timed_provider = True
        elif not all(peer):
            p.error("Select an agent, one link, both fingerprints and both sharing permissions.")
        if args.require_transport == "thunderbolt" and not args.timed_provider:
            p.error("Use --timed-provider on two updated agents for the Thunderbolt comparison.")
    return args


def schedules():
    for held, prompts in ((False, local.CHANGES), (True, local.HELD_OUT)):
        ref = cluster.reference(SimpleNamespace(held_out=held, tokens=32))
        yield list(zip(prompts, ref, strict=True))


def grouped_experts(mlp, inputs):
    """Keep the one-token router and reduction on each side of a shared gather."""
    import mlx.core as mx

    slots, weights = [], []
    for x in inputs:
        gates = mx.softmax(mlp.gate(x), axis=-1, precise=True)
        route = mx.stop_gradient(mx.argpartition(gates, kth=-8, axis=-1)[..., -8:])
        scores = mx.take_along_axis(gates, route, axis=-1)
        slots.append(route)
        weights.append(scores / mx.sum(scores, axis=-1, keepdims=True))
    y = mlp.switch_mlp(mx.concatenate(inputs, axis=1), mx.concatenate(slots, axis=1))
    return [(v * score[..., None]).sum(axis=-2).astype(v.dtype)
            for v, score in zip(mx.split(y, 2, axis=1), weights)]


def combine_frames(frames):
    """Pack two single-row frames as planes of states, expert IDs and scores."""
    if len(frames) != 2 or any(rows != 1 or len(data) != 4120 or n != 4096 for rows, data, n in frames):
        raise ValueError("Expected two BF16 Qwen3 routes.")
    data = b"".join(frame[a:b] for a, b in ((0, 4096), (4096, 4104), (4104, 4120))
                    for _, frame, _ in frames)
    return 2, data, 8192


def calls_for(mode, answers):
    if mode in LOCAL:
        return 0
    if mode == "prefill":
        return answers
    if mode == "hybrid":
        return answers // 2
    if mode == "independent":
        return answers // 2 * 33
    if mode == "grouped_peer":
        return answers + answers // 2 * 32
    return answers * 33


def check_run(run, budget):
    """Validate the calibration against the public schedules and measured work."""
    refs = [ref for group in schedules() for _, ref in group]
    name = run["name"]
    kind = run["kind"]
    expected_calls = calls_for(name, len(refs))
    if (run.get("profiles") or name not in LOCAL + REMOTE or kind not in ("local", "helper", "peer")
            or (name in LOCAL) != (kind == "local") or run["released"] is not True
            or run["sdk"] != version("ramo-sdk") or run["cache_mib"] != budget
            or run["calls"] != expected_calls or len(run["results"]) != run["answers"] or run["answers"] != len(refs)
            or run["tokens"] != len(refs) * 32 or len(run["set_seconds"]) != 2
            or not all(0 < t < math.inf for t in run["set_seconds"])
            or not math.isclose(sum(run["set_seconds"]), run["wall_s"])
            or not math.isclose(run["wall_s"] * run["aggregate_tps"], run["tokens"])
            or not 0 <= run["overlap_ms"] <= run["exchange_ms"] <= run["wall_s"] * 1000
            or not 0 <= run["upload_s"] < math.inf or (run["upload_s"] == 0) != (kind == "local")):
        raise ValueError("Invalid pipeline calibration.")
    for row, ref in zip(run["results"], refs):
        if (any(str(row[k]) != ref[k] for k in ("case", "step", "tokens", "prompt_tokens", "token_sha256"))
                or not 0 < row["first_ms"] < row["elapsed_ms"] < math.inf
                or not math.isclose(row["first_ms"] + row["decode_ns"] / 1e6, row["elapsed_ms"])):
            raise ValueError("Mismatched answer or duration in calibration.")


def calibrated(document, budget, transport, goal):
    """Recompute the four-run verdict. Never trust a saved recommendation."""
    from qualify_cluster import qualify

    try:
        trials = document["runs"]
        if len(trials) != 4 or goal not in ("latency", "throughput"):
            return "local"
        for record in trials:
            check_run(record, budget)
        verdict = qualify(*trials, transport=transport)
        if verdict["kind"] != "peer" or verdict["control"] not in ("local", "grouped"):
            return "local"
        fallback = verdict["control"] if goal == "throughput" else "local"
        if goal == "latency" and (verdict["control"] != "local" or not verdict["latency_qualified"]):
            return fallback
        if not verdict["qualified"] or verdict["transport"] != transport:
            return fallback
        return verdict["candidate"]
    except (KeyError, TypeError, ValueError, OverflowError):
        return "local"


def choose(control, candidate, budget, *, goal="throughput"):
    """For a fresh grant prefer local unless both measured sets recover upload."""
    try:
        check_run(control, budget)
        check_run(candidate, budget)
        if (goal not in ("latency", "throughput") or control["name"] != "local" or candidate["kind"] != "peer"
                or candidate.get("route_evidence", {}).get("transport") == "thunderbolt"):
            return "local"
        upload_ms = candidate["upload_s"] * 1000 / candidate["answers"]
        for index, (a, b) in enumerate(zip(control["set_seconds"], candidate["set_seconds"])):
            if b + candidate["upload_s"] / 2 >= a:
                return "local"
            if goal == "latency":
                span = slice(index * 12, (index + 1) * 12)
                for left, right in zip(control["results"][span], candidate["results"][span]):
                    if right["elapsed_ms"] + upload_ms >= left["elapsed_ms"]:
                        return "local"
        return candidate["name"]
    except (KeyError, TypeError, ValueError, OverflowError):
        return "local"


@contextmanager
def connection(args, metadata):
    if args.helper:
        from local_expert import LocalExpert
        with LocalExpert(args.helper) as lease:
            yield lease
    else:
        import benchmark_route
        from ramo.placement import plan_independent

        with cluster.PairedClient(args.agent, persistent=True, reconnect=True) as client:
            with client.paired(args) as lease:
                before = benchmark_route.inspect(client, lease, args.link)
                required = args.require_transport
                if required and (before["transport"] != required or not before["ip"] or not before["active"]):
                    raise ValueError("Selected transport unavailable. No weights sent.")
                metadata["replica"] = asdict(plan_independent(lease))
                yield lease
                after = benchmark_route.inspect(client, lease, args.link)
                evidence = benchmark_route.evidence(before, after, lease, args.link)
                if required and not evidence["verified"]:
                    raise ValueError("Could not verify the same selected route throughout the trial.")
                metadata["route_evidence"] = evidence


class Forward:
    """Expose the point between routing and joining the fourth expert bank."""

    def __init__(self, model, original, queue, mode):
        self.model = model
        self.layers = model.model.layers
        self.original = original
        self.queue = queue
        self.mode = mode
        self.active = []
        self.profile = None
        self.pack_ns = self.convert_ns = self.wait_ns = 0

    def mark(self, task):
        if self.profile:
            if task.prefill:
                self.profile.prefill()
            else:
                self.profile.step(task.lane, len(task.ids))

    def begin(self, task):
        import mlx.core as mx
        from mlx_lm.models.base import create_attention_mask

        self.mark(task)
        start = now()
        x = self.model.model.embed_tokens(task.inputs)
        mask = create_attention_mask(x, task.cache[0])
        for i in range(3):
            x = self.layers[i](x, mask, task.cache[i])
        layer = self.layers[3]
        residual = x + layer.self_attn(layer.input_layernorm(x), mask, task.cache[3])
        x = layer.post_attention_layernorm(residual)
        if (self.queue is None or (self.mode == "prefill" and not task.prefill)
                or (self.mode in ("independent", "hybrid") and task.lane == 1)):
            values = self.original(x)
            self.active.append((start, now()))
            return residual, mask, values, None
        # The public prompts fit one frame, including multi-position prefill.
        # Evaluate dependencies here so the pack timer excludes earlier layers.
        mx.eval(x)
        before = now()
        request, = self.layers[3].mlp.encode(x)
        packed = now()
        self.pack_ns += packed - before
        self.active.append((start, packed))
        return residual, mask, None, self.queue.submit(self.layers[3].mlp.evaluate, request)

    def finish(self, task, state):
        import mlx.core as mx
        # Another lane may have started while this one was pending.
        self.mark(task)
        residual, mask, values, pending = state
        if pending is not None:
            wait = now()
            answer = pending.result()
            start = now()
            self.wait_ns += start - wait
            values = self.layers[3].mlp.decode(residual.shape, [answer])
            self.convert_ns += now() - start
        else:
            start = now()
        x = residual + values
        for i in range(4, len(self.layers)):
            x = self.layers[i](x, mask, task.cache[i])
        if task.prefill:
            mx.eval([entry.state for entry in task.cache])
            mx.clear_cache()
            task.prefill = False
            task.inputs = task.last
        else:
            self.sample(task, x)
        self.active.append((start, now()))
        if local.snapshot()["pressure_level"] != 1:
            raise MemoryError("Memory pressure changed during inference.")
        return len(task.ids) == 32


    def sample(self, task, x):
        import mlx.core as mx
        from mlx_lm.sample_utils import greedy_sampler

        x = self.model.model.norm(x)
        head = self.model.model.embed_tokens.as_linear if self.model.args.tie_word_embeddings else self.model.lm_head
        logits = head(x)[:, -1, :]
        token = greedy_sampler(logits - mx.logsumexp(logits, keepdims=True))
        task.ids.append(token.item())
        task.ticks.append(now())
        task.inputs = token.reshape(1, 1)

    def grouped(self, tasks):
        """Keep attention separate. Only combine the stateless feed-forward inputs."""
        import mlx.core as mx

        if self.mode == "hybrid":
            # Hide the first prefix's remote bank behind the second full prefix.
            first, second = tasks
            pending = self.begin(first)
            self.finish(second, self.begin(second))
            self.finish(first, pending)
        else:
            for task in tasks:
                self.finish(task, self.begin(task))
        for index in range(32):
            if self.profile:
                self.profile.step(None, index)
            start = now()
            states = [self.model.model.embed_tokens(t.inputs) for t in tasks]
            for i, block in enumerate(self.layers):
                # Each task has its own rotary offset and one causal query.
                residuals = [x + block.self_attn(block.input_layernorm(x), None, t.cache[i])
                             for t, x in zip(tasks, states)]
                inputs = [block.post_attention_layernorm(h) for h in residuals]
                if i == 3 and self.mode == "grouped_peer":
                    mx.eval(inputs)
                    before = now()
                    request = combine_frames([next(block.mlp.encode(x)) for x in inputs])
                    packed = now()
                    self.pack_ns += packed - before
                    self.active.append((start, packed))
                    pending = self.queue.submit(block.mlp.evaluate, request)
                    wait = now()
                    answer = pending.result()
                    start = now()
                    self.wait_ns += start - wait
                    output = mx.split(block.mlp.decode((1, 2, 2048), [answer]), 2, axis=1)
                    self.convert_ns += now() - start
                else:
                    output = grouped_experts(self.original if i == 3 else block.mlp, inputs)
                states = [r + a for r, a in zip(residuals, output)]
            for task, h in zip(tasks, states):
                self.sample(task, h)
            self.active.append((start, now()))
            if local.snapshot()["pressure_level"] != 1:
                raise MemoryError("Memory pressure changed during inference.")


def run_tasks(forward, tasks):
    """The first lane of an independent pair owns the remote bank."""
    if forward.mode in ("grouped", "grouped_peer", "hybrid"):
        forward.grouped(tasks)
    elif forward.mode == "dual":
        # Hold both prefixes live, then decode one answer at a time.
        for task in tasks:
            forward.finish(task, forward.begin(task))
        for task in tasks:
            pipeline([task], forward.begin, forward.finish)
    elif forward.mode == "independent":
        first, second = tasks
        while True:
            pending = forward.begin(first)
            right = forward.finish(second, forward.begin(second))
            left = forward.finish(first, pending)
            if left != right:
                raise ValueError("Mismatched independent answer lengths.")
            if left:
                break
    else:
        pipeline(tasks, forward.begin, forward.finish)


def verified_answer(task, start):
    ref = task.reference
    digest = hashlib.sha256(json.dumps(task.ids, separators=(",", ":")).encode()).hexdigest()
    if digest != ref["token_sha256"] or len(task.ids) != int(ref["tokens"]):
        raise ValueError(f"Different token IDs at {ref['case']} step {ref['step']}. Discard this run.")
    return dict(case=ref["case"], step=int(ref["step"]), prompt_tokens=int(ref["prompt_tokens"]),
                token_sha256=digest, tokens=len(task.ids), first_ms=(task.ticks[0] - start) / 1e6,
                elapsed_ms=(task.ticks[-1] - start) / 1e6, decode_ns=task.ticks[-1] - task.ticks[0])


def generate(model, forward, group, lane=0):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    model._rebalance()
    start = now()
    tasks = []
    for prompt, ref in group:
        ids = model.encode(prompt)
        if len(ids) != int(ref["prompt_tokens"]) or not 2 <= len(ids) <= MAX_ROWS + 1:
            raise ValueError("Unexpected public input length.")
        tokens = mx.array(ids)[None]
        tasks.append(SimpleNamespace(lane=lane + len(tasks), inputs=tokens[:, :-1], last=tokens[:, -1:], reference=ref,
                                     ticks=[], ids=[], cache=make_prompt_cache(model.model), prefill=True))
    run_tasks(forward, tasks)
    if forward.profile:
        forward.profile.kv(*(t.cache for t in tasks))
    return [verified_answer(task, start) for task in tasks]


def run(args):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      HF_HUB_DISABLE_TELEMETRY="1")
    import mlx.core as mx
    from ramo._mlx import MLXBackend, generation_stream, wired_limit

    size = 2 if args.mode in PAIRED else 1
    profiles, costs, metadata = [], [], {}
    kind = "local" if args.mode in LOCAL else "helper" if args.helper else "peer"
    groups = list(schedules())
    results, elapsed = [], []
    remote = queue = None
    with ExitStack() as stack:
        backend = MLXBackend(args.model.resolve(strict=True), 2048,
                             **local.options(f"adaptive_async-{args.cache_mib}"))
        stack.callback(backend.close)
        if backend.active_cache_mib != args.cache_mib or len(backend.model.model.layers) != 48:
            raise ValueError("Check Qwen3 and available cache capacity.")
        backend.accelerate(mapped_layers=3, native=True, readers=4, read_policy="adaptive")
        original = backend.model.model.layers[3].mlp
        if kind != "local":
            queue = stack.enter_context(BankQueue.open(lambda: connection(args, metadata)))
            if local.snapshot()["pressure_level"] != 1:
                raise MemoryError("Stopped before bank upload.")
            remote = stack.enter_context(cluster.delegate(backend, queue, 3, timed=args.timed_provider))
            stack.callback(queue.drain)
        else:
            backend._budget = cluster.MatchedBudget(backend._budget)
        forward = Forward(backend.model, original, queue, args.mode)
        with wired_limit(backend.model, [generation_stream]), mx.stream(generation_stream):
            for group in groups:
                previous = len(queue.exchanges) if queue else 0
                waited, busy = forward.wait_ns, len(forward.active)
                timed = remote and args.timed_provider
                provider, socket = (remote.provider_ns, remote.socket_ns) if timed else (0, 0)
                start = now()
                if args.profile_pairs:
                    from pair_profile import observe
                    for index in range(0, len(group), 2):
                        with observe(backend) as profile:
                            forward.profile = profile
                            for lane in range(0, 2, size):
                                offset = index + lane
                                results.extend(generate(backend, forward, group[offset:offset + size], lane))
                        forward.profile = None
                        profiles.append(profile.report())
                else:
                    for index in range(0, len(group), size):
                        results.extend(generate(backend, forward, group[index:index + size]))
                elapsed.append((now() - start) / 1e9)
                intervals = queue.exchanges[previous:] if queue else []
                costs.append(dict(
                    calls=len(intervals),
                    exchange_ms=sum(b - a for a, b in intervals) / 1e6,
                    wait_ms=(forward.wait_ns - waited) / 1e6,
                    overlap_ms=overlap_ns(forward.active[busy:], intervals) / 1e6,
                    provider_ms=(remote.provider_ns - provider) / 1e6 if timed else None,
                    transport_ms=((remote.socket_ns - socket - remote.provider_ns + provider) / 1e6
                                  if timed and kind == "peer" else None)))
                if remote and queue.status()["used"] != remote.bytes_written:
                    raise ValueError("Expected the same uploaded bank across sets.")
        if backend.expert_cache_stats()["bypassed"]:
            raise ValueError("Incomplete cache measurements.")
        if remote:
            expected = calls_for(args.mode, len(results))
            if remote.calls != expected or len(queue.exchanges) != expected:
                raise ValueError("Missing or repeated bank work.")
    # All futures have finished, the grant is closed and all outputs verified.
    intervals = queue.exchanges if queue else []
    exchange = sum(stop - start for start, stop in intervals)
    timed = remote and args.timed_provider
    total = sum(elapsed)
    n = sum(r["tokens"] for r in results)
    return dict(name=args.mode, kind=kind, sdk=version("ramo-sdk"), cache_mib=args.cache_mib,
                answers=len(results), tokens=n, wall_s=total, set_seconds=elapsed, aggregate_tps=n / total,
                median_tps=median((r["tokens"] - 1) * 1e9 / r["decode_ns"] for r in results),
                first_ms=median(r["first_ms"] for r in results), upload_s=remote.upload_ms / 1000 if remote else 0,
                calls=len(intervals), overlap_ms=overlap_ns(forward.active, intervals) / 1e6,
                exchange_ms=exchange / 1e6, pack_ms=forward.pack_ns / 1e6,
                convert_ms=forward.convert_ns / 1e6, wait_ms=forward.wait_ns / 1e6,
                provider_ms=remote.provider_ns / 1e6 if timed else None,
                transport_ms=(remote.socket_ns - remote.provider_ns) / 1e6 if timed and kind == "peer" else None,
                bridge_ms=(exchange - remote.socket_ns) / 1e6 if timed else None,
                released=True, results=results, profiles=profiles, set_costs=costs, **metadata)


def main():
    try:
        record = run(options())
    except (RamoError, ValueError, MemoryError) as error:
        raise SystemExit(str(error)) from None
    except OSError:
        raise SystemExit("Check the model, trusted executable and selected link.") from None
    print(json.dumps(record, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
