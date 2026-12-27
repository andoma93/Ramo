# Experimental Metal decode

This option is for the local 4-bit [Qwen3-30B-A3B checkpoint](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit/tree/d388dead1515f5e085ef7a0431dd8fadf0886c57) on Apple silicon. It starts off. It targets the time between generated tokens with a limited expert cache. The performance goal is 35 decode tokens/s on **each** response when the subject changes. The [earlier measurements](SWITCHING.md) show how much easier immediate repeats can be.

## M5 results

The three options together reached **24.98 decode tokens/s** on the first prompt set, **23.90** on new topics and **27.57** on the longer outputs. No individual response with all three options reached 35. Leave the option off for predictable compatibility. Try it on your own workload if reducing CPU time matters.

One 24 GiB M5 ran macOS 27.0, MLX 0.33.0 and MLX-LM 0.32.2 with the full checkpoint linked above. Every timed generation used an adaptive 6,000 MiB pool with asynchronous demand reads. Each run opened a new worker, retained weights for 12 distinct prompts in fixed order and started each prompt with fresh attention state. First use counts. The OS file cache was not reset. No remote resource was used.

| Inputs and length | SDK and options | Replies | Aggregate decode | Min–max | Median p95 gap | Including prompt |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original, 32 | 0.16.0 | 12 | 24.04 | 17.99–31.36 | 63.89 ms | 16.57 |
| Original, 32 | 0.17.0 off | 24 | 24.43 | 17.49–31.27 | 60.70 ms | 16.74 |
| Original, 32 | 0.17.0 on | 24 | **24.98** | 17.38–32.22 | 60.78 ms | 16.93 |
| Original, 32 | 0.17.0 fusion only | 24 | **25.89** | 17.45–32.62 | 54.61 ms | 17.56 |
| Held-out, 32 | 0.16.0 | 12 | 23.78 | 17.13–34.43 | 57.55 ms | 15.52 |
| Held-out, 32 | 0.17.0 off | 12 | 23.64 | 15.39–32.55 | 56.13 ms | 15.54 |
| Held-out, 32 | 0.17.0 on | 12 | **23.90** | 16.99–33.85 | 53.08 ms | 15.49 |
| Held-out, 32 | 0.17.0 fusion only | 12 | **25.07** | 17.83–35.26 | 54.38 ms | 16.16 |
| Original, 128 | 0.16.0 | 12 | 27.31 | 21.91–32.71 | 54.28 ms | 23.80 |
| Original, 128 | 0.17.0 off | 12 | 27.34 | 23.00–32.90 | 55.71 ms | 23.67 |
| Original, 128 | 0.17.0 on | 12 | **27.57** | 22.58–32.34 | 53.88 ms | 24.03 |
| Original, 128 | 0.17.0 fusion only | 12 | 27.46 | 22.90–32.56 | 52.49 ms | 24.01 |

Rates are tokens/s. Within each schedule, token counts and SHA-256 digests of the generated IDs matched across the published runs. The [original inputs](examples/results/metal-changes-m5.csv), [held-out inputs](examples/results/metal-held-m5.csv) and [128-token outputs](examples/results/metal-long-m5.csv) are separate comparisons. The older SDK controls ran first. For the original 32-token workload, 0.17.0 ran on, off, off, on. The held-out and longer runs with all options followed. The isolated options and the remaining 0.17.0 controls ran later, including a long control during release upload and verification.

### What changed

On the original 32-token workload, the combined setting improved 17 of 24 paired responses and gained **2.2%** in aggregate over the same SDK with the setting off. Median process CPU time per decode fell from 812 to 719 ms. The median of each response's p95 token gap stayed close to 61 ms. The slowest response did not improve. Two runs per setting and one run on the other schedules are insufficient to establish a reliable speedup.

- **Routing** confirmed 102 provisional layer visits and discarded 62 in 66 groups on the original short runs. Only a small fraction of the 36,864 actual single-token layer visits qualified. On longer outputs 3,713 visits were accepted and 1,292 discarded.
- **Prefetch** matched 1,178 of 1,272 hinted rows on the short runs. That is 92.6% precision, yet it accounts for just 2.0% of the 59,396 cache misses including prefill. The cache admitted exactly the same rows on demand. The deliberate traffic limit leaves most misses uncovered.
- **Individual trials** on the original set measured 24.97 tokens/s for device routing alone, 24.53 with routing and fusion, 25.44 with routing and prefetch, and 25.89 with just fusion (25.81 and 25.97 separately). Run each by replacing `--experimental-metal` below with the relevant flags. These limited controls cannot separate small effects from run order and system activity.

**Fusion alone** was about 6% faster in aggregate than the same SDK with all three changes off on both 32-token sets. The best single result was a Spanish translation at 35.26 tokens/s. The first request in that run reached 17.83. The Mac app switch enables all three features together. Use the benchmark flag `--fused-experts` to isolate the kernel.

The SQL prompt produced 4,069 misses per short run, including prefill. Gathering its missing rows took 30.5–32.7 ms per decode interval and the process recorded 2,660–2,768 MiB of decode reads. The translation prompt in the first run used 451 MiB and 7.6 ms per interval. For these two 12-prompt runs, the Pearson correlations between bytes read during decode and mean interval length were 0.97 and 0.99. Gathering can overlap GPU execution, so its time cannot be subtracted directly from wall time. Predicting a few rows more accurately cannot close the entire gap from 40.04 ms per interval to the 28.57 ms target.

An earlier prototype tried the next gate on every layer and allowed up to two speculative rows. It matched 11,264 of 15,219 hints and reached only 21.17 tokens/s. A separate packed attention projection changed the generated token sequence on the fiction prompt. Neither prototype ships.

### Warm repeats

In a separate CLI check, each new worker answered `The capital of Italy is` five times with 32 output tokens and the same cache and read settings as above. The first request reached 21.56 tokens/s with the setting off and 27.05 with it on. The four immediate repeats reached 37.72 in aggregate with the setting off and **48.74** with it on (47.31–49.77). All ten returned the same text. This was a single pair, off first. Reusing the same experts is a different workload from changing prompts. These results are excluded from the three CSV files above.

## Try it

1. Follow the [local MLX setup](MODELS.md#set-up-one-backend). The Mac sheet and the selected Python environment need matching versions. Updating the app through Sparkle leaves Python environments alone.
2. Select the local model, MLX, expert streaming and a global expert cache. Choose a ceiling that fits the Mac. Other weights, file-backed pages, attention state and temporary buffers also consume memory.
3. Choose **Experimental Metal decode**. For the changing-prompt setup, also select **Adaptive cache**, **Load experts asynchronously** and **Keep model loaded between prompts**. Approve local CPU and GPU use. Choose **Unload** to end the session.

The same operator setting is available as `experimental_metal=True` in `LocalModel` and as `--experimental-metal` for [generate](MODELS.md#try-experimental-metal-decode) and [serve](sdk/API.md). It is fixed when the worker starts. It requires the local MLX pool and excludes delegation. No peer, model conversion, internet service or stored route profile is needed. The first request may include Metal compilation.

## How one token runs

**Routing.** The [Metal selector](sdk/ramo/_gpu_route.py) ranks the 128 probabilities after the original precise softmax and BF16 rounding. It preserves expert-ID order for ties and selects eight weights. The original MLX normalization is applied to those weights. Ordinary layers still report selected IDs to the CPU for admission and eviction.

After seven consecutive all-hit visits, adjacent eligible layers can run in groups of two to six. Each uses an immutable snapshot of the slot index. The owner checks the routes together before changing any slot. A missing expert may use slot zero only for provisional computation. The host checks membership independently, since zero is also a valid occupied slot.

At the first miss the worker discards the provisional suffix. It retains the exact input, attention result and route at the first missed layer, restores subsequent KV positions and evaluates the missing experts normally. The remaining layers see the corrected state. Only verified hits and actual loads update the cache. A new prompt clears eligibility and KV state. The multi-token prefill path stays on MLX.

**Predictive reads.** With at least four complete passes of slot capacity, the device router occasionally applies the next layer's gate to the current normalized hidden state. It rotates through one in six layer positions, skips targets with recent all-hit visits and considers the five highest estimated scores. Smaller pools track repeated selections for four consecutive visits. Both paths can hint one absent expert for the next layer.

The [predictor](sdk/ramo/_predict.py) starts with a quota of four rows per token. After eight observations, it allows one, four or eight hints based on recent matches. Logical bytes are capped at 24 MiB per pass. The operating system decides whether to perform the reads. Predictions never admit or evict weights, choose the actual route or survive a request. Demand reads remain authoritative. Predictive hints require the same supported Darwin read advice as [batched reads](MODELS.md#measure-decode-stability).

**Expert math.** The [fused Metal kernel](sdk/ramo/_metal_moe.py) reads the original affine 4-bit tables with group size 64. One kernel computes the gate, up projection and SwiGLU activation for one to eight selected rows. It retains the intermediate BF16 rounding points. MLX computes the down projection. The experiment leaves the quantization, tokenizer, greedy sampling and expert count unchanged.

## Compare the paths

Run from the repository root with `MODEL_DIR` set to the trusted checkpoint. On the 24 GiB test Mac the ceiling was 6,000 MiB. Lower it when necessary. Use the same ceiling and prompt order on both sides. Check `active_mib` to see whether the worker actually used the requested size.

```sh
set -e
measure_decode() {
  ramo-mlx/bin/python -I -B examples/expert_stability.py \
    --cpu --gpu --model "$MODEL_DIR" --policy adaptive_async-6000 \
    --decode-counters --changes --tokens 32 "$@"
}
measure_decode --experimental-metal > a_all.csv
measure_decode > a_base.csv
measure_decode > b_base.csv
measure_decode --experimental-metal > b_all.csv
python3 examples/compare_stability.py a_base.csv a_all.csv b_base.csv b_all.csv > comparison.csv
```

Run separate comparisons replacing `--changes` with `--held-out` for the second set of 12 inputs, or `--tokens 32` with `--tokens 128` for longer responses. The [benchmark](examples/expert_stability.py) also accepts `--device-routing`, `--predictive-prefetch` and `--fused-experts` separately. Large-pool forecasts need both routing and prefetch. Use `--decode-counters` with controls too. The merger checks token counts and digests against the first run and rejects mismatches by default.

| Counter | Unit |
| --- | --- |
| `route_groups` | Groups submitted for joint verification |
| `route_hits` | Individual group layers whose results were accepted |
| `route_retries` | Individual provisional layers discarded, including the first miss |
| `prefetch_hints` | Predicted rows submitted to the OS |
| `prefetch_matches` | Hinted rows actually requested and absent at the next layer |
| `hints` | Advisory system calls for ordinary demand reads |

Counts are per reply. A matching hint does not prove that a page arrived in time or that latency improved. Compare process reads, generation time and gaps alongside throughput. Aggregate decode divides all inter-token intervals by their combined duration. Including prompt processing divides all output tokens by total generation time. Both exclude model load and tokenization. A uniform 35 tokens/s requires 28.57 ms per interval. `late_gaps` retains the older threshold of 35.71 ms.
