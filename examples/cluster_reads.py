"""Measure full cached Qwen3 inference with one expert bank on a trusted peer.

The provider can see 324 MiB of weights and the public prompts' hidden states.
Three local mappings remain charged to the cache. Only benchmark an existing
Ramo pairing on a single explicitly selected link. No new pairing is offered.
"""

import argparse
from contextlib import contextmanager, closing
from copy import copy
import csv
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback
from types import SimpleNamespace

from ramo import Client, RamoError, RemoteExperts, Terms
from ramo._expert_wire import CHUNK, LAYOUTS, MAX_ROWS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import expert_stability as local


def fingerprint(raw):
    value = "".join(raw.split()).upper()
    if not re.fullmatch("[0-9A-F]{64}", value):
        raise argparse.ArgumentTypeError("Enter a full SHA-256 certificate fingerprint.")
    return value


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for flag in ("cpu", "gpu", "share-weights", "share-activations"):
        parser.add_argument("--" + flag, action="store_true", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--agent", type=Path, required=True)
    parser.add_argument("--link", required=True)
    parser.add_argument("--fingerprint", type=fingerprint, required=True, help="Paired provider fingerprint")
    parser.add_argument("--requester-fingerprint", type=fingerprint, help="Also check the local desktop identity")
    parser.add_argument("--read-policy", choices=("rows", "projections", "adaptive"), default="rows")
    parser.add_argument("--bank", type=int, choices=(0, 3), default=0,
                        help="Delegate the first mapped (0) or first streamed (3) expert bank")
    parser.add_argument("--cache-mib", type=int, default=6000, help="Exact active local budget from 4096 to 6000")
    parser.add_argument("--tokens", type=int, choices=(32, 128), default=32)
    parser.add_argument("--prefill-only", action="store_true",
                        help="Delegate multi-position prompt processing only. Keep each single position local.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--changes", action="store_true", help="First set of 12 changing inputs (default)")
    group.add_argument("--held-out", action="store_true", help="Second set with 32-token replies")
    args = parser.parse_args(argv)
    if not args.link or not 4096 <= args.cache_mib <= 6000 or (args.held_out and args.tokens != 32):
        parser.error("Provide one link, a 4096–6000 MiB cache and a supported prompt schedule.")
    args.changes = not args.held_out
    args.policy = f"adaptive_async-{args.cache_mib}"
    args.long_tokens = 0
    args.read_counters = args.stream_counters = args.decode_counters = True
    args.read_profile = False
    args.readers, args.split_min, args.cost_aware = 4, 1, False
    args.mapped_layers, args.native_metal = 3, True
    args.reserve_round = args.dynamic_reserve = args.prefill_guard = False
    args.direct_groups, args.packed_experts = 0, None
    return args


def reference(args):
    name = "held" if args.held_out else "long" if args.tokens == 128 else "changes"
    path = Path(__file__).resolve().parent / "results" / f"decode-{name}-m5.csv"
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))[:12]
    if len(rows) != 12 or any(row["comparable"] != "1" or int(row["step"]) != i
                              or int(row["tokens"]) != args.tokens for i, row in enumerate(rows)):
        raise ValueError("Missing canonical 12-reply reference.")
    return rows


def check_row(row, expected, mib, read_policy):
    if (row["active_mib"] != mib or row["pressure_before"] != 1 or row["pressure_after"] != 1
            or row["read_policy"] != read_policy or row["mapped_layers"] != 3 or row["native"] != 1
            or row["readers"] != 4 or row["split_min"] != 1 or row["cost_aware"] or row["bypassed"]):
        raise ValueError("The active layout, budget or memory pressure changed.")
    if any(str(row[k]) != expected[k] for k in ("step", "case", "prompt", "prompt_tokens", "tokens", "token_sha256")):
        raise ValueError(f"Different schedule or token IDs at step {row['step']}. Discard this run.")


class PairedClient(Client):
    """Check the selected certificate before sending a permission confirmation."""

    def _send(self, op, **fields):
        if op == "confirm":
            row = self._rows[fields["id"]]
            if (row["state"] != "verify" or row["fingerprint"].upper() != self.provider
                    or row.get("known") is not True or row.get("reconnect") is not True
                    or row.get("caller") != "sdk" or row.get("requestedUnlimited") is not True
                    or row.get("peer") != self.target or row.get("route") != self.link):
                raise RamoError("No matching trusted reconnect on the selected link.")
        return super()._send(op, **fields)

    @contextmanager
    def paired(self, args):
        if (self._screen.get("sdkComputer") is not True or self._screen.get("supportsReconnect") is not True
                or self._screen.get("callerPersistent") is not True
                or args.requester_fingerprint and self.fingerprint.upper() != args.requester_fingerprint):
            raise RamoError("Expected the enabled Ramo desktop identity.")
        self.provider, self.link = args.fingerprint, args.link
        self.select([self.link], browse=True)
        peers = self.discover(3) or self.discover(4)
        if (len(peers) != 1 or peers[0].links != (self.link,) or self._selected != (self.link,)
                or peers[0].compatible is not True or peers[0].protocol_version != "3" or not peers[0]._peer):
            raise RamoError("Expected exactly one compatible provider on this link.")
        self.target = peers[0]._peer
        terms = Terms(384, 600, "qwen", model=True, cpu=True, gpu=True, unlimited=True)
        with closing(self.request(peers[0], terms, link=self.link, verify=lambda *_: False)) as lease:
            status = lease.status()
            if (lease.fingerprint.upper() != self.provider or lease.trusted is not True or lease.terms != terms
                    or status["route"] != self.link or status["remaining"] or status["used"]):
                raise RamoError("Expected a fresh trusted Qwen3 grant on the selected link.")
            yield lease
            status = lease.status()
            if status["used"] != 0 or status["route"] != self.link:
                raise RamoError("The bank was not released on the selected link.")
        if self.total_mib:
            raise RamoError("The benchmark grant is still active.")


class BankStream:
    """Consume the fixed, chunk-aligned mapped planes without staging a second bank."""

    def __init__(self, tensors):
        self.chunks = (view[start:start + CHUNK] for view in tensors for start in range(0, len(view), CHUNK))

    def read(self, size):
        chunk = next(self.chunks, None)
        if chunk is None or len(chunk) != size:
            raise ValueError("Expected a complete Qwen3 tensor chunk.")
        return bytes(chunk)


class MatchedBudget:
    """Stop before a resize could rebind the mapped layer during delegation."""

    def __init__(self, budget):
        self.original = budget
        self.ceiling, self.changes = budget.ceiling, budget.changes

    def choose(self, *args, **kwargs):
        if self.original.choose(*args, **kwargs) != self.ceiling:
            raise MemoryError("Insufficient headroom to preserve the matched cache budget.")
        return self.ceiling


def streamed_source(mlp):
    """Borrow the original planes for upload. Never read or replace a pooled slot."""
    import mlx.core as mx
    import numpy as np
    from ramo._mlx import _CachedExperts

    bank = mlp.switch_mlp
    layout = LAYOUTS[2]
    if (not isinstance(bank, _CachedExperts) or bank.layer != 3 or bank.count != layout.count
            or bank.packed_span is not None or len(bank.fields) != 9 or len(bank.spans) != 9):
        raise ValueError("Expected the first streamed bank from the original Qwen3 checkpoint.")
    source = copy(bank.bank)
    for name in ("gate_proj", "up_proj", "down_proj"):
        source[name] = copy(bank.bank[name])
    for field, span, expected in zip(bank.fields, bank.spans, layout.tensors(), strict=True):
        _, key, _, width, shape, dtype, name = field
        data, offset, stride = span
        if (stride != width or (name, key, (bank.count, *shape), stride * bank.count) != expected
                or offset < 0 or offset + expected[-1] > len(data)):
            raise ValueError("Unexpected Qwen3 tensor plane.")
        plane = np.frombuffer(data, np.uint8, expected[-1], offset)
        if plane.flags.writeable:
            raise ValueError("Expected read-only checkpoint storage.")
        tensor = mx.from_dlpack(plane, copy=False).view(dtype).reshape(bank.count, *shape)
        if not np.shares_memory(plane, np.asarray(tensor.view(mx.uint8))):
            raise ValueError("The upload cannot borrow the original tensor storage.")
        source[name][key] = tensor
    return SimpleNamespace(switch_mlp=source, gate=mlp.gate, num_experts=mlp.num_experts,
                           top_k=mlp.top_k, norm_topk_prob=mlp.norm_topk_prob, sharding_group=mlp.sharding_group)


def place_prefill(local_mlp, peer_mlp):
    """Keep the original single-position path, including the final prompt token."""
    def dispatch(x):
        return peer_mlp(x) if x.shape[1] > 1 else local_mlp(x)

    return dispatch


def expected_calls(row, prefill_only):
    positions = row["prompt_tokens"] - 1
    bulk = (positions + MAX_ROWS - 1) // MAX_ROWS
    return (bulk if positions > 1 else 0) if prefill_only else bulk + row["tokens"]


@contextmanager
def delegate(model, lease, bank_index=0, *, prefill_only=False, timed=False):
    from ramo._mlx import _RemoteMLP
    from ramo._layout import DirectBank

    if bank_index not in (0, 3):
        raise ValueError("Choose bank 0 or 3.")
    block = model.model.model.layers[bank_index]
    mlp = block.mlp
    bank = mlp.switch_mlp
    if bank_index == 0 and not isinstance(bank, DirectBank):
        raise ValueError("Layer zero must use a complete mapped expert bank.")
    remote = RemoteExperts(lease)

    def upload(identifier, tensors):
        if identifier != 2:
            raise ValueError("Expected the Qwen3-30B-A3B expert layout.")
        start = time.monotonic_ns()
        stream = BankStream(tensors)
        try:
            remote._upload(stream, identifier)
        finally:
            # The last chunk can leave its parent plane suspended at yield.
            stream.chunks.close()
        remote.upload_ms = (time.monotonic_ns() - start) / 1e6

    def evaluate(rows, data, size):
        answer = remote._evaluate(io.BytesIO(data), rows, timed=timed)
        if len(answer) != size:
            raise ValueError("Incomplete expert output.")
        return answer

    budget = model._budget
    ready = False
    try:
        if bank_index == 3:
            # The worker retains only gate, layout and evaluator. The temporary
            # upload views go out of scope before the first prompt runs.
            worker = _RemoteMLP(streamed_source(mlp), upload, evaluate)
            if (bank.pool is not model._pool or mlp.switch_mlp is not bank
                    or any(proj[key] is not tensor for (proj, key, *_), tensor in
                           zip(bank.fields, model._pool.tensors, strict=True))):
                raise ValueError("The local expert pool changed during upload.")
        else:
            try:
                mlp.switch_mlp = bank.bank
                worker = _RemoteMLP(mlp, upload, evaluate)
            finally:
                mlp.switch_mlp = bank
        if remote.bytes_written != LAYOUTS[2].bank_bytes:
            raise RamoError("Incomplete expert bank upload.")
        if model.active_cache_mib != budget.ceiling:
            raise MemoryError("The cache budget changed during upload.")
        model._budget = MatchedBudget(budget)
        block.mlp = place_prefill(mlp, worker) if prefill_only else worker
        ready = True
        yield remote
    except BaseException as error:
        if not ready:
            # Constructor and upload frames can still own DLPack views when
            # the outer stack closes the checkpoint. Keep the original error
            # and traceback locations while dropping the unwound frame locals.
            traceback.clear_frames(error.__traceback__)
        raise
    finally:
        block.mlp = mlp
        model._budget = budget
        # A partial upload aborts by closing the grant in paired().
        if remote.bytes_written == LAYOUTS[2].bank_bytes:
            try:
                remote._release()
            except (RamoError, OSError):
                # The grant can already be gone after the final acknowledgement.
                if ready:
                    raise


def benchmark(args):
    expected = reference(args)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")
    from ramo._mlx import MLXBackend, _CachedExperts, _MappedExperts
    if local.snapshot()["pressure_level"] != 1:
        raise MemoryError("Expected normal macOS memory pressure.")
    timer = [0]
    kwargs = local.options(args.policy)
    config = dict(device=False, prefetch=False, fused=False)
    adaptive = dict(topic=False, speculative=False, automatic=False)
    read, select = _CachedExperts._read, _MappedExperts._select
    _CachedExperts._read, _MappedExperts._select = local.timed(read, timer), local.timed(select, timer)
    try:
        start = time.monotonic_ns()
        with closing(MLXBackend(args.model.resolve(strict=True), 2048, **kwargs)) as model:
            model.accelerate(mapped_layers=3, native=True, readers=4, read_policy=args.read_policy)
            load_ms = round((time.monotonic_ns() - start) / 1e6, 3)
            if model.active_cache_mib != args.cache_mib:
                raise MemoryError("The full selected budget is unavailable.")
            with PairedClient(args.agent, persistent=True, reconnect=True) as client, client.paired(args) as lease:
                if local.snapshot()["pressure_level"] != 1:
                    raise MemoryError("Stopped before upload under memory pressure.")
                with delegate(model, lease, args.bank, prefill_only=args.prefill_only) as remote:
                    def verify(row):
                        check_row(row, expected[row["step"]], args.cache_mib, args.read_policy)

                    rows = local.collect_rows(model, args, kwargs, config, adaptive, load_ms, timer, on_row=verify)
                    calls = sum(expected_calls(r, args.prefill_only) for r in rows)
                    if not calls or len(rows) != len(expected) or remote.calls != calls:
                        raise ValueError("Incomplete delegated schedule.")
                    metrics = lease.metrics
                    if len(metrics) != 1 or metrics[0]["link"] != args.link or not metrics[0]["selected"]:
                        raise ValueError("Expected a single measured data route.")
                    route = {k: v for k, v in metrics[0].items() if k != "link"}
    finally:
        _CachedExperts._read, _MappedExperts._select = read, select
    gaps = sum(row["tokens"] - 1 for row in rows)
    stats = dict(bank=args.bank, prefill_only=args.prefill_only, bank_bytes=remote.bytes_written,
                 upload_ms=round(remote.upload_ms, 3),
                 calls=remote.calls, sent_bytes=remote.sent_bytes, received_bytes=remote.received_bytes,
                 round_trip_ms=round(remote.compute_ms, 3), mean_round_trip_ms=round(remote.compute_ms / calls, 3),
                 route=route, released=True, decode_tps=round(gaps * 1e9 / sum(row["decode_ns"] for row in rows), 4))
    return rows, stats


def main():
    args = options()
    try:
        rows, stats = benchmark(args)
    except OSError:
        raise SystemExit("Check the installed SDK, trusted local files and selected link.") from None
    except (RamoError, ValueError, MemoryError) as error:
        raise SystemExit(str(error)) from None
    print(json.dumps(stats, allow_nan=False), file=sys.stderr)
    output = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator="\n")
    output.writeheader()
    output.writerows(rows)


if __name__ == "__main__":
    main()
