# Adaptive Metal decode

This local experiment targets the interval between output tokens on the full [4-bit Qwen3-30B-A3B checkpoint](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit/tree/d388dead1515f5e085ef7a0431dd8fadf0886c57). Reaching **35 tokens/s on each response** requires an average gap of at most 28.57 ms per request. A fast repeat cannot compensate for a slow topic change.

## M5 measurements

The full adaptive mode **did not sustain 35 decode tokens/s**. None of its 48 responses reached that rate. The slowest responses improved on the two short sets, but inter-token gaps were sometimes longer. Leave Standard MLX selected if consistent delivery matters. The new mode remains optional.

One 24 GiB Apple M5 ran macOS 27.0, MLX 0.33.0 and MLX-LM 0.32.2. Each process answered 12 different public prompts in the same order. First use counts. The worker retained the expert pool and reset attention for each request. Every run used adaptive sizing, asynchronous demand reads and an active 6,000 MiB cache. No peer was used. Pressure was normal at each request boundary. The macOS file cache was not reset.

| Output tokens and mode | Replies | Decode tokens/s | Range | Median p95 gap (ms) | Median first token (ms) | Tokens/s including prompt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original 32, standard | 24 | 24.80 | 17.51–31.28 | 58.57 | 644 | 16.80 |
| Original 32, adaptive | 24 | 24.26 | 18.69–29.85 | 71.73 | 587 | 16.60 |
| Held-out 32, standard | 12 | 22.91 | 15.34–33.73 | 54.24 | 743 | 15.06 |
| Held-out 32, adaptive | 12 | 23.71 | 17.12–33.71 | 54.18 | 737 | 15.00 |
| Original 128, standard | 12 | 27.34 | 22.27–33.22 | 53.95 | 722 | 23.72 |
| Original 128, adaptive | 12 | 27.59 | 22.71–34.24 | 73.08 | 738 | 24.10 |
| Original 32, fusion only | 12 | 24.41 | 17.54–31.37 | 61.60 | 694 | 16.28 |
| Original 32, fusion and retention | 12 | 25.18 | 19.40–31.68 | 59.59 | 650 | 16.84 |
| Original 32, fusion and proposals | 12 | 24.39 | 16.53–30.08 | 66.96 | 636 | 16.66 |
| Original 32, automatic selection | 12 | 23.64 | 15.70–30.91 | 62.35 | 660 | 16.08 |
| Original 32, experimental | 12 | 25.37 | 17.73–32.11 | 57.11 | 635 | 17.15 |
| Held-out 32, fusion only | 12 | 23.76 | 16.90–33.76 | 57.97 | 764 | 15.32 |

Decode rates divide all inter-token intervals by the sum of their durations. The last column includes prompt evaluation and final cleanup. Both exclude tokenization and initial model load. Median p95 gap is the median of each reply's 95th percentile interval. The marker of success is 35 per response. Short pauses within a response still matter.

The [first comparison](examples/results/adaptive-changes-m5.csv) ran adaptive, standard, standard, adaptive. We then ran the [second set](examples/results/adaptive-held-m5.csv) in standard and adaptive order, followed by [128-token outputs](examples/results/adaptive-long-m5.csv) in adaptive and standard order. Each additional control ran in a separate worker afterwards. These small sequential samples cannot establish a general speed advantage. Token counts and SHA-256 digests of the generated IDs matched per prompt and length across all 168 replies and the earlier reference runs. The benchmark includes 7,680 generated tokens.

### Results by intervention

- **Retention.** Across both short runs on the first set, the combined setting reduced recorded pool misses from 59,396 to 52,610. Median process reads during decode fell from 1,168 to 1,064 MiB. On the SQL completion alone the two runs improved from 17.51 and 18.49 tokens/s to 21.38 and 21.90, with process reads falling from about 2,783 MiB to 1,940 and 1,897 MiB. No proposal fired on that input. Pool counters include prefill, and a verified batch shares lookups.
- **Proposals.** The target accepted 6 of 26 proposed tokens on the first short set, 2 of 4 on the second and 159 of 226 on longer replies. The longer replies amortize more verification work but still have visible pauses. On the first set, the median p95 gap among the 12 adaptive replies with proposals was 77.74 ms, compared with 58.59 ms on the 12 without. The prompts also differ between those groups.
- **Automatic selection.** On the first short set the controller switched modes 38 times. It enabled predictive reads on 236 single-position passes. 324 of 352 hints matched a later missing row. No layer group qualified on those short runs. On longer replies 693 provisional layer results were accepted and 285 discarded. Median process CPU time per short reply on the first set fell from 792 to 726 ms while aggregate decode speed fell by 2.2%.

The original unmodified batched verification prototype changed the greedy output on four of the first twelve 32-token prompts. A second prototype with sequential attention and batched expert math still changed one. Both were discarded. The shipped verifier keeps the individual numerical paths and only shares row loading. A separate, more aggressive two-token suffix pilot preserved outputs but accepted only 14 of 44 proposals on the short set. All pilots are excluded from the table.

### Separate 4B draft pilot

We also tested a local MLX Qwen3-4B-4bit draft with the same tokenizer and the full Qwen3-30B-A3B target. Both models shared one M5. This temporary experiment replaced suffix proposals with up to two serial greedy draft tokens at each opportunity. Both models started with fresh attention state on each input. The draft's KV cache was trimmed after rejected proposals. The verifier, topic policy and automatic routing used the same target settings as above. The target pool remained at 6,000 MiB.

On the [first 12 topics with 32 output tokens](examples/results/draft-4b-m5.csv), all output digests matched Standard MLX. The target accepted 203 of 321 proposed tokens (63.2%). Proposal generation itself took 7.11 seconds, about 22.1 ms per proposed token, excluding draft prompt processing. End-to-end generation took 33.60 seconds for 384 output tokens, excluding model load. Decode reached **15.29 tokens/s** in aggregate (11.86–21.44), with a median p95 gap of 167.21 ms. This was one unpaired run during release transfer. Its 12 responses are separate from the 168 above. Ramo ships without a 4B dependency.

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
