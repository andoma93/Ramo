"""Measure local Qwen3 mixed precision with teacher forcing.

Use --reference FILE to create a private temporary archive, then --compare FILE
--mixed PATH in a separate process with the same model, suite and settings.
Delete the archive after comparison. Only the comparison prints CSV.

Continuation scores measure fidelity to the 4-bit model. They include a final
EOS prediction if one occurs. Corpus scores use original English text as the
target, independent of both models. This small sample cannot establish general
task accuracy. Pool means by weighting rows by their scored token counts.
NLL and KL are means in nats per token. The delta is mixed minus reference.
Agreement, top-five inclusion and target accuracy are counts. Top-five checks
whether the candidate's five highest logits include the original greedy ID.
"""

import argparse
from contextlib import contextmanager
import csv
from email.parser import HeaderParser
import hashlib
from importlib.metadata import distribution, version
import json
import os
from pathlib import Path
import struct
import sys

from expert_stability import CHANGES, HELD_OUT, snapshot


# Encode each complete passage once, then withhold its last N tokens. This
# avoids changing subword boundaries by tokenizing the suffix independently.
CORPUS = (
    "Every Friday the caretaker walked the length of the pier, checking the bolts "
    "and replacing broken planks. By the time the first ferry arrived, the path "
    "to the ticket office was clear and the benches were dry.",
    "A school garden needs a plan for the summer holidays. Our class divided the "
    "weeks among six families and left a watering can beside the gate so that "
    "each volunteer could easily reach the youngest plants.",
    "When the power failed during rehearsal, the musicians continued to play from "
    "memory. The conductor put down her baton and listened to the sound of the "
    "strings drifting through the open windows into the courtyard.",
    "The parcel was too wide for the slot in the door. After ringing the bell "
    "twice, the courier carried it back down the steps and left it with the "
    "owner of the small shop across the street.",
    "On the first day of the survey we drew a map of the stream and marked each "
    "bend with a number. The following morning we returned with glass jars to "
    "collect a sample of water at every numbered point.",
    "A second coat of paint will hide most of the scratches on the cabinet. "
    "Before you begin, wipe the surface with a damp cloth and wait until the wood "
    "is completely dry before opening the tin of paint.",
)


def cases(held_out):
    prompts = HELD_OUT if held_out else CHANGES
    passages = CORPUS[3:] if held_out else CORPUS[:3]
    return [("continuation", x) for x in prompts] + [("corpus", x) for x in passages]


def guard():
    if snapshot()["pressure_level"] != 1:
        raise MemoryError("Normal macOS memory pressure is required for every step.")


def wheel_identity(name):
    """The same MLX release can ship distinct macOS 15 and 27 builds."""
    installed = distribution(name)
    tags = HeaderParser().parsestr(installed.read_text("WHEEL") or "").get_all("Tag", [])
    if not tags or not all(tag.strip() for tag in tags):
        raise ValueError(f"Missing wheel tags for {name}.")
    return installed.version, sorted(tag.strip() for tag in tags)


def identity(args, sdk):
    digest = hashlib.sha256()
    for name in ("config.json", "tokenizer.json"):
        digest.update(hashlib.sha256((args.model / name).read_bytes()).digest())
    runtime = [sdk, wheel_identity("mlx"), wheel_identity("mlx-metal"), version("mlx-lm")]
    digest.update(json.dumps([runtime, args.tokens, args.cache_mib, cases(args.held_out)]).encode())
    return b"Ramo-quality-v2\0" + digest.digest()


@contextmanager
def archive(path, writing, header):
    """Fixed-width records. No pickles, paths or executable metadata."""
    if writing:
        stream = open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600))
        try:
            with stream:
                stream.write(header)
                yield stream
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    else:
        with path.open("rb") as stream:
            if stream.read(len(header)) != header:
                raise ValueError("Reference format, settings, runtime, tokenizer or suite differ.")
            yield stream
            if stream.read(1):
                raise ValueError("Unexpected trailing reference data.")


@contextmanager
def decoder(backend, prefix):
    """Match _cached_decode prefill and rounded greedy choice, one fresh KV per case."""
    from ramo._mlx import generation_stream, greedy_sampler, make_prompt_cache, mx, wired_limit

    backend._rebalance()
    with wired_limit(backend.model, [generation_stream]):
        cache = make_prompt_cache(backend.model)
        with mx.stream(generation_stream):
            if len(prefix) > 1:  # Every case fits in one 2048-token prefill chunk.
                backend.model(mx.array(prefix[:-1])[None], cache=cache)
                mx.eval([entry.state for entry in cache])
                mx.clear_cache()

        def step(previous):
            with mx.stream(generation_stream):
                logits = backend.model(mx.array([[previous]]), cache=cache)[:, -1, :]
                greedy = greedy_sampler(logits - mx.logsumexp(logits, keepdims=True))
                raw = logits[0].astype(mx.float32)
                mx.eval(greedy, raw)
                return int(greedy.item()), raw

        yield step
    mx.clear_cache()


def log_probs(raw):
    import numpy as np
    # Compute full-vocabulary metrics before greedy sampling rounds logprobs.
    shifted = raw.astype(np.float64) - float(raw.max())
    return shifted - np.log(np.exp(shifted).sum())


def score(reference, mixed, target, label, prediction):
    import numpy as np
    ref, cand = log_probs(reference), log_probs(mixed)
    # Resolve exact logit ties by increasing vocabulary index.
    rank = np.count_nonzero(cand > cand[label]) + np.count_nonzero(cand[:label] == cand[label])
    return dict(agreed=int(label == prediction), ref_in_top5=int(rank < 5), ref_target_correct=int(target == label),
                target_correct=int(target == prediction),
                ref_nll=float(-ref[target]), mixed_nll=float(-cand[target]),
                kl_ref_mixed=max(0.0, float((np.exp(ref) * (ref - cand)).sum())))


def evaluate(backend, stream, writing, held_out, limit):
    import numpy as np

    digest = hashlib.sha256()
    rows = []
    vocab = backend.vocab
    for case, (kind, text) in enumerate(cases(held_out)):
        guard()
        ids = backend.encode(text)
        corpus = kind == "corpus"
        prefix, targets = (ids[:-limit], ids[-limit:]) if corpus else (ids, None)
        if not prefix or len(prefix) + limit > 2048 or any(not 0 <= t < vocab for t in ids):
            raise ValueError("Invalid input length or vocabulary.")
        previous = prefix[-1]
        totals = dict(agreed=0, ref_in_top5=0, ref_target_correct=0, target_correct=0,
                      ref_nll=0., mixed_nll=0., kl_ref_mixed=0.)
        with decoder(backend, prefix) as step:
            for i in range(limit):
                prediction, raw = step(previous)
                guard()
                logits = np.asarray(raw, dtype="<f4")
                if logits.shape != (vocab,) or not np.isfinite(logits).all() or not 0 <= prediction < vocab:
                    raise ValueError("Invalid model output.")
                if writing:
                    label = prediction
                    record = struct.pack("<I", label) + logits.tobytes()
                    stream.write(record)
                else:
                    record = stream.read(4 + 4 * vocab)
                    if len(record) != 4 + 4 * vocab:
                        raise ValueError("Truncated reference archive.")
                    label = struct.unpack_from("<I", record)[0]
                    reference = np.frombuffer(record, "<f4", offset=4)
                    if label >= vocab or not np.isfinite(reference).all():
                        raise ValueError("Invalid reference record.")
                digest.update(record)
                # A candidate disagreement, including early EOS, must not change
                # any later context or shorten the reference continuation.
                previous = targets[i] if corpus else label
                if not writing:
                    for key, value in score(reference, logits, previous, label, prediction).items():
                        totals[key] += value
                if not corpus and label in backend.eos:
                    break
        if not writing:
            n = i + 1
            for key in ("ref_nll", "mixed_nll", "kl_ref_mixed"):
                totals[key] /= n
            rows.append(dict(kind=kind, case=case, prompt_tokens=len(prefix), tokens=n,
                             **totals, nll_delta=totals["mixed_nll"] - totals["ref_nll"]))
    if writing:
        stream.write(digest.digest())
    elif stream.read(digest.digest_size) != digest.digest():
        raise ValueError("Reference integrity check failed.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local Qwen3-30B-A3B 4-bit directory")
    parser.add_argument("--cpu", action="store_true", required=True)
    parser.add_argument("--gpu", action="store_true", required=True)
    parser.add_argument("--tokens", default=12, type=int, help="Scored tokens per input, 1–16")
    parser.add_argument("--held-out", action="store_true")
    parser.add_argument("--cache-mib", type=int, default=6000)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference", type=Path, help="New private file for greedy IDs and logits")
    mode.add_argument("--compare", type=Path, help="Read a private reference archive")
    parser.add_argument("--mixed", type=Path, help="Local mixed-precision weights for comparison")
    args = parser.parse_args()
    if bool(args.compare) != bool(args.mixed):
        parser.error("Use --mixed with --compare only.")
    if not 1 <= args.tokens <= 16 or not 32 <= args.cache_mib <= 65536:
        parser.error("Use 1–16 tokens and 32–65536 MiB.")
    if not args.model.is_dir() or (args.mixed and not args.mixed.exists()):
        parser.error("Choose existing local model and mixed-precision paths.")
    config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    expected = dict(model_type="qwen3_moe", num_hidden_layers=48, num_experts=128, num_experts_per_tok=8,
                    hidden_size=2048, moe_intermediate_size=768)
    if any(config.get(k) != v for k, v in expected.items()):
        parser.error("Use a local Qwen3-30B-A3B 4-bit checkpoint.")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")
    guard()
    sdk = version("ramo-sdk")
    writing = args.reference is not None
    with archive(args.reference or args.compare, writing, identity(args, sdk)) as stream:
        # Bind the archive to the exact original shards using the sidecar's
        # digest format. The mixed loader already verifies this on every load.
        if writing:
            from ramo._mixed import _source
            stream.write(_source(args.model.resolve())[0])
            guard()
        from ramo._mlx import MLXBackend
        model = MLXBackend(args.model.resolve(), 2048, stream=True, expert_cache_mib=args.cache_mib,
                           async_experts=True, adaptive_cache=True)
        try:
            if not writing:
                model.mixed_decode(args.mixed.resolve())
                if stream.read(32) != model._mixed.source_digest:
                    raise ValueError("The original weights differ from the reference checkpoint.")
            rows = evaluate(model, stream, writing, args.held_out, args.tokens)
        finally:
            model.close()
        guard()
    if rows:
        meta = dict(sdk=sdk, suite="held_out" if args.held_out else "changes", cache_mib=args.cache_mib)
        out = csv.DictWriter(sys.stdout, [*meta, *rows[0]], lineterminator="\n")
        out.writeheader()
        out.writerows(meta | row for row in rows)


if __name__ == "__main__":
    main()
