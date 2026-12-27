# Adaptive Metal decode

This local experiment targets the interval between output tokens on the full [4-bit Qwen3-30B-A3B checkpoint](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit/tree/d388dead1515f5e085ef7a0431dd8fadf0886c57). Reaching **35 tokens/s on each response** requires an average gap of at most 28.57 ms per request. A fast repeat cannot compensate for a slow topic change.

## Try it

1. Install the [MLX backend and matching SDK](MODELS.md#set-up-one-backend). Sparkle updates the app separately.
2. Select MLX, the local checkpoint, streamed experts and a global expert cache. Approve local CPU and GPU use. Choose a memory ceiling that leaves room for the rest of the model, temporary allocations and other apps.
3. Choose **Adaptive Metal decode**. For the setup below also enable **Keep model loaded between prompts**, **Adaptive cache** and **Load experts asynchronously**. Unload to change modes.

The CLI accepts `--adaptive-metal` on local cached `generate` and `serve` jobs. The [SDK](sdk/README.md) accepts `adaptive_metal=True`. Standard MLX is the default. The older [Experimental Metal decode](METAL.md) runs its three features together. No peer can activate or modify the new mode, and no model download occurs.

## How it works

### Speculative decoding

The [proposal index](sdk/ramo/_decode_policy.py) searches for a repeated suffix of four to six token IDs. It uses only the current request, including tokens already emitted. It starts with at most 2,048 prompt tokens and rebuilds from the latest 2,048 when the history exceeds 4,096. A four-token match proposes one position. Longer matches allow up to three. A completely rejected proposal pauses lookup for six opportunities. The first token is always evaluated alone.

The [target verifier](sdk/ramo/_mlx.py) processes the last confirmed token and the proposals together, layer by layer. It keeps attention in causal order and shares a single expert lookup and read across the positions at each layer. It preserves the single-position projection shapes, routing, BF16 rounding and greedy log probability calculation. Each position needs room for up to eight expert slots. Small pools reduce the width or use ordinary decoding.

Only the matching prefix and the target's next prediction can be emitted. Every layer trims the unverified suffix from its KV cache before any output from that pass. EOS ends generation and is never returned. Failed rollback aborts the request. Expert rows loaded during verification can stay in the weight cache, including on a rejection. A rejected proposal therefore costs time and may cause extra evictions. Inter-token gaps include the wait for verification and the rapid delivery of already checked tokens.

### Retention across topics

The [cache](sdk/ramo/_resident.py) uses the experts selected during prompt processing as evidence of which weights the request needs. It keeps no topic label, prompt text or earlier conversation in the policy. A first-pass row reloaded after eviction can earn direct protection once. The request's first-pass sets are cleared on exit.

At the next request, rows loaded within one pool turnover may still be cheap to recover from file-backed memory. Older rows receive a second chance. This estimate uses admission order and cannot observe actual file residency. With room for at least four complete passes, up to three quarters of the pool are protected. New hits in the remaining segment refresh recency and normally wait for a quarter turnover before promotion. No expert is permanently pinned. The separate adaptive memory budget retains its host reserve and can resize only between requests.

### Automatic selection

Each request starts with the fused Metal kernel. The [controller](sdk/ramo/_decode_policy.py) times six completed single-position passes at a time, excluding prompt processing, speculative batches and time spent waiting for the caller. Each pass has 384 expert selections across 48 layers. With at most 3.5% missing it enables GPU routing and grouping of hot layers. A higher exit threshold of 6% limits frequent switching.

At 12% misses or more and above 28.57 ms per position, the controller can try predictive reads with GPU routing on supported hosts with at least 1,536 slots. It drops the trial when the next window fails to beat the measured time, the miss rate drops below 10% or read advice becomes unavailable. These short windows are a heuristic. Different positions can have very different costs. Fusion remains enabled in all three paths. Predictions and attention state are local to the request.

## Reproduce the comparison

Run from the repository root with `MODEL_DIR` set to the trusted checkpoint. Each command starts a new worker. Use the same order within each run. Lower the 6,000 MiB ceiling on a smaller host.

```sh
set -e
measure_decode() {
  ramo-mlx/bin/python -I -B examples/expert_stability.py \
    --cpu --gpu --model "$MODEL_DIR" --policy adaptive_async-6000 \
    --decode-counters --changes --tokens 32 "$@"
}
measure_decode --adaptive-metal > a_adaptive.csv
measure_decode > a_base.csv
measure_decode > b_base.csv
measure_decode --adaptive-metal > b_adaptive.csv
python3 examples/compare_stability.py a_base.csv a_adaptive.csv b_base.csv b_adaptive.csv > comparison.csv
```

For the second set of 12 inputs replace `--changes` with `--held-out`. For longer responses keep `--changes` and change the limit to 128. Compare each schedule separately. The merger rejects differences in output length or token ID digest by default.

Use `--fused-experts` for the kernel alone, or `--experimental-metal` for the earlier combined setting. The benchmark also takes `--topic-cache`, `--speculative` and `--automatic` independently. Each of these three includes the fused kernel. Combine them to reproduce `--adaptive-metal`. The fixed and adaptive option families are mutually exclusive.

| Counter | Meaning per request |
| --- | --- |
| `spec_attempts` | Target passes verifying at least one proposal |
| `spec_proposed`, `spec_accepted`, `spec_rejected` | Draft token counts. A rejected suffix includes all positions after the first mismatch. |
| `auto_fused`, `auto_routed`, `auto_prefetched` | Single-position passes with fusion, GPU routing or predictive reads enabled under automatic selection. Counts overlap. Actual hint counts are separate. |
| `auto_switches` | Mode transitions at measurement boundaries |
| `topic_requests` | Request boundaries using topic retention |
| `topic_demotions` | Recently loaded protected rows returned to the ordinary queue |
| `topic_promotions` | Reloaded first-pass rows promoted directly |

Use [the earlier counter definitions](METAL.md#compare-the-paths) for routing and predictive reads. A pool lookup covers unique rows per layer call, so verification can change the number of lookups. Disk reads are process counters. An OS page-cache hit can still require copying a row into an expert slot.
