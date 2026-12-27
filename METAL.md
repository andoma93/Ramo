# Experimental Metal decode

This option is for the local 4-bit [Qwen3-30B-A3B checkpoint](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit/tree/d388dead1515f5e085ef7a0431dd8fadf0886c57) on Apple silicon. It starts off. It targets the time between generated tokens with a limited expert cache. The performance goal is 35 decode tokens/s on **each** response when the subject changes. The [earlier measurements](SWITCHING.md) show how much easier immediate repeats can be.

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
