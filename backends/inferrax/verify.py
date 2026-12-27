"""Check the first Qwen3 MoE layer on two public prompts, without writing vectors."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess

PROMPTS = ("The capital of Italy is", "The largest planet in the Solar System is")
MIB = 1 << 20
PLANE = 884_736  # One Q4 G64 projection, including its BF16 scales and biases.
PERMISSIONS = ("--immutable", "--allow-model", "--allow-cpu", "--allow-gpu")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def examples(directory, depth=1):
    """Yield per-layer reference rows with upstream activations from MLX only."""
    from collections import deque
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.utils import load_model
    from tokenizers import Tokenizer

    mx.set_cache_limit(96 * MIB)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    require(config.get("model_type") == "qwen3_moe" and config.get("num_hidden_layers") == 48
            and config.get("hidden_size") == 2048 and config.get("moe_intermediate_size") == 768
            and config.get("num_experts") == 128 and config.get("num_experts_per_tok") == 8
            and config.get("norm_topk_prob") is True and config.get("hidden_act") == "silu"
            and config.get("quantization") in ({"bits": 4, "group_size": 64},
                                               {"bits": 4, "group_size": 64, "mode": "affine"}),
            "Use the specified MLX checkpoint.")
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    model, _ = load_model(directory, lazy=True, trust_remote_code=False)
    require(1 <= depth <= 4, "Limit the local check to the first four layers.")
    layers = deque(model.model.layers[:depth])
    states = [model.model.embed_tokens(mx.array([tokenizer.encode(prompt).ids])) for prompt in PROMPTS]
    del model
    mx.eval(*states)
    batches = []
    while layers:
        layer = layers.popleft()
        requests = []
        for i, state in enumerate(states):
            mask = create_attention_mask(state, None)
            residual = state + layer.self_attn(layer.input_layernorm(state), mask, None)
            normalized = layer.post_attention_layernorm(residual)
            x = normalized[:, -1:, :]
            y = layer.mlp(x)
            probabilities = mx.softmax(layer.mlp.gate(x), axis=-1, precise=True)
            picked = mx.argpartition(probabilities, kth=-8, axis=-1)[..., -8:]
            scores = mx.take_along_axis(probabilities, picked, axis=-1)
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)
            if layers:
                # The next layer needs the whole causal sequence. Its input
                # is never influenced by the experimental Rust implementation.
                states[i] = residual + layer.mlp(normalized)
            mx.eval(x, y, picked, scores, states[i])
            ids = picked.tolist()[0][0]
            require(x.dtype == y.dtype == mx.bfloat16 and len(set(ids)) == 8, "Unexpected MLX layout.")

            def floats(array):
                return array.astype(mx.float32).tolist()[0][0]

            base = dict(hidden=floats(x), reference=dict(ids=ids, output=floats(y)))
            requests.extend([base, dict(base, route=dict(ids=ids, weights=floats(scores)))])
        batches.append(requests)
        del layer
        mx.clear_cache()
    return batches


def check(args):
    import numpy as np

    requests, = examples(args.model)
    data = "".join(json.dumps(item, allow_nan=False) + "\n" for item in requests)
    command = [args.binary.resolve(), "--model", args.model.resolve(), *PERMISSIONS,
               "--layer", "0", "--cache-mib", str(args.cache_mib), "--repeat", "2", "--emit-output"]
    proc = subprocess.run(command, input=data, text=True, stdout=subprocess.PIPE,
                          timeout=120, check=True)
    records = [json.loads(s) for s in proc.stdout.splitlines()]
    require(len(records) == 2 * len(requests), "Unexpected result count.")
    seen = set()
    rows = []
    for i, record in enumerate(records):
        row, run = divmod(i, 2)
        req = requests[row]
        ref = req["reference"]
        mode = "fixed" if "route" in req else "routed"
        require((record["row"], record["pass"], record["mode"], record["layer"]) == (row, run, mode, 0),
                "Unexpected result identity.")
        require(record["metal_waits"] > 0, "Missing Metal waits.")
        require(set(record["router"]["ids"]) == set(ref["ids"]), "MLX and Rust top-eight sets differ.")
        selected = req.get("route", record["router"])
        require(record["used"]["ids"] == selected["ids"]
                and np.allclose(record["used"]["weights"], selected["weights"], atol=1e-7, rtol=0),
                "The requested routing was not used.")
        actual = np.asarray(record["output"], dtype=np.float64)
        expected = np.asarray(ref["output"], dtype=np.float64)
        require(actual.shape == expected.shape == (2048,) and np.all(np.isfinite(actual)),
                "Invalid output tensor.")
        rel = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
        cosine = np.dot(actual, expected) / (np.linalg.norm(actual) * np.linalg.norm(expected))
        cmp = record["comparison"]
        require(cmp["top8_agree"] == 8 and abs(cmp["relative_l2"] - rel) < 1e-6
                and abs(cmp["cosine"] - cosine) < 1e-6, "Invalid numerical report.")
        require(rel <= 0.01 and cosine >= 0.9999, "Output exceeds first-layer smoke-test limits.")

        stats = record["cache"]
        require(stats["budget_mib"] == args.cache_mib and 0 < stats["resident_bytes"] <= args.cache_mib*MIB
                and stats["hits"] + stats["misses"] == 24 and stats["bytes_read"] == stats["misses"]*PLANE,
                "Invalid projection cache accounting.")
        if args.cache_mib == 64:
            new = set(selected["ids"]) - seen
            seen.update(new)
            require(stats["misses"] == 3*len(new) and stats["resident_bytes"] == 3*PLANE*len(seen)
                    and stats["evictions"] == 0, "Unexpected cache miss or eviction.")
        else:
            require(stats["evictions"] > 0, "Expected evictions under the 8 MiB limit.")
        if run:
            require(record["output"] == records[i-1]["output"], "Repeated output changed.")
        rows.append(dict(prompt=row//2, mode=mode, repeat=run, comparison=cmp,
                         cache=stats, metal_waits=record["metal_waits"]))
    return dict(layer=0, layout="Qwen3-30B-A3B-4bit-G64",
                dependencies={p: version(p) for p in ("mlx", "mlx-lm", "tokenizers", "numpy")},
                passed=True, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cache-mib", type=int, choices=(8, 64), default=64)
    for flag in PERMISSIONS:
        parser.add_argument(flag, action="store_true", required=True)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    print(json.dumps(check(args), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
