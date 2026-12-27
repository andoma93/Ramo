"""Rotate three local streaming policies on the same Qwen3 checkpoint."""

import argparse
import json
from pathlib import Path
from statistics import median

from ramo import LocalModel


PROMPTS = ("The capital of Italy is", "The largest planet in the Solar System is",
           "Water freezes at zero degrees Celsius and boils at")
MODES = {"fixed": dict(resident_layers=10), "sync": dict(expert_cache_mib=3240),
         "async": dict(expert_cache_mib=3240, async_experts=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local MLX Qwen3-30B-A3B 4-bit folder")
    parser.add_argument("--cpu", action="store_true", required=True)
    parser.add_argument("--gpu", action="store_true", required=True)
    parser.add_argument("--reverse", action="store_true", help="Reverse the initial order before rotation")
    args = parser.parse_args()
    config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    expected = dict(model_type="qwen3_moe", num_hidden_layers=48, num_experts=128, num_experts_per_tok=8,
                    hidden_size=2048, moe_intermediate_size=768)
    if any(config.get(k) != v for k, v in expected.items()):
        parser.error("Use Qwen3-30B-A3B with 48 expert banks.")
    reference, results = {}, {mode: [] for mode in MODES}
    order = list(MODES)
    if args.reverse:
        order.reverse()
    for trial in range(3):
        for mode in order:
            with LocalModel("mlx", args.model, cpu=args.cpu, gpu=args.gpu, stream=True,
                            timeout=360, **MODES[mode]) as model:
                # First generation in each fresh worker is excluded from medians.
                for step, index in enumerate((0, 1, 2, 0, 1)):
                    result = model.generate(PROMPTS[index], max_tokens=8)
                    if len(result.token_ids) != 8 or result.decode_tps is None:
                        raise SystemExit("Expected eight tokens. Discard these timings.")
                    if result.token_ids != reference.setdefault(index, result.token_ids):
                        raise SystemExit("Token mismatch. Discard these timings.")
                    if step:
                        results[mode].append(result)
                    stats = model.expert_cache_stats()
                    if stats and (stats["peak_bytes"] != 3240 * 1024**2 or stats["bypassed"]
                                  or (mode == "async" and not stats["overlap_batches"])):
                        raise SystemExit("Unexpected cache behavior. Check the checkpoint and runtime.")
                    print(json.dumps(dict(trial=trial, mode=mode, step=step, prompt=index,
                                          decode_tps=result.decode_tps, elapsed_ms=result.elapsed_ms,
                                          ttft_ms=result.ttft_ms, peak_bytes=result.peak_bytes,
                                          cache=stats)), flush=True)
        order = order[1:] + order[:1]
    for mode, rows in results.items():
        metrics = {k: median(getattr(r, k) for r in rows)
                   for k in ("decode_tps", "elapsed_ms", "ttft_ms", "peak_bytes")}
        print(json.dumps(dict(mode=mode, samples=len(rows), medians=metrics)))


if __name__ == "__main__":
    main()
