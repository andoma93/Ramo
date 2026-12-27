# Streaming policy and contiguous experts

This page records version 0.20.0. See the [0.21.0 decode experiments](DECODE.md) for dynamic reservation, packed groups and per-token measurements. In the current app choose **Fixed** under **Decode reserve** to reproduce the original reservation.

These local options target stalls when a new prompt selects different experts. They preserve the original [Qwen3-30B-A3B 4-bit weights](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit/tree/d388dead1515f5e085ef7a0431dd8fadf0886c57). The target is **at least 35 decode tokens/s on every changed prompt** with the same greedy tokens as Standard MLX. At that rate the average time between two consecutive output tokens must stay within 28.57 ms for each reply.

## M5 measurements

**The 35 tokens/s target remains open.** All 336 replies matched the reference across 14,208 generated tokens. Just one reply reached the threshold, at 35.56 tokens/s with both cache controls enabled. The fastest choice depended on the available cache.

- At **5,120 MiB**, try the reserve alone with three mapped layers and Native Metal. It improved decode by 5.5% across the 24 short replies.
- At **6,000 MiB**, keep the earlier hybrid settings. With 32-token replies on the same 24 prompts, hybrid reached **25.64 tokens/s** and all three interventions together reached **23.81** (−7.1%). The two cache controls without the pack reached **24.90**. Standard MLX reached **24.91**.
- With **128-token replies** on the first 12 prompts at 6,000 MiB, hybrid reached **29.16 tokens/s**, both cache controls reached **28.39** and all three interventions reached **27.65**. Even the fastest hybrid reply fell just short at 34.98.

### Test conditions

One Apple M5 with 24 GiB running macOS 27.0 used the full 4-bit checkpoint and the matched software versions below. No peer was used. We compared the 12 original prompts and 12 held-out prompts, all different within a run. One process per run kept the weights and cache between requests and reset attention for each input. The first request counts. The OS file cache was left alone. All measurements used asynchronous reads and adaptive sizing under the indicated ceiling.

- **Standard** uses the unmodified cache policy. **Hybrid** adds three mapped layers and native execution as in [step 35.4](STORAGE.md). The reference uses the current SDK. Matching means the output length and SHA-256 digest of greedy token IDs agree with the 0.19.0 reference for that input and length.
- **Reserve**, **guard** and **pack** each add just the named intervention to hybrid. **Both** adds the two cache switches. **All** adds both switches and the packed file. **All without mapping** keeps native execution on every layer. **Both on standard** corresponds to the initial Streamlined Metal selections without the extension, mapped layers or extra file.
- The [original set](examples/results/streaming-changes-m5.csv) ran in standard, hybrid, reserve, all, pack, both and guard order, then repeated reserve and tried all without mapping. A Swift test build overlapped part of the first reserve run. The repeat ran without that build. Both runs are in the table. The first reached 23.58 and the repeat 26.04 tokens/s with identical cache miss counts. The [held-out set](examples/results/streaming-held-m5.csv) began with hybrid, all and both, followed later by standard, reserve, guard, pack and all without mapping. The initial Streamlined Metal selections ran separately on both sets.
- The [5,120 MiB original set](examples/results/streaming-small-changes-m5.csv) ran hybrid, reserve, both. The [5,120 MiB held-out set](examples/results/streaming-small-held-m5.csv) reversed that order. The [128-token runs](examples/results/streaming-long-m5.csv) used the original set. These are small, sequential measurements with background applications present. Cache sizes and OS activity can change between runs.

### Speed and latency

Decode rate divides all inter-token intervals by the sum of their durations. P95 gap is the median of the individual replies' 95th percentiles. First-token latency and model load are medians. The prompt-inclusive rate includes final cleanup. Both throughput measures exclude tokenization and startup. The target column counts individual replies at or above 35. The smaller budget rows use 5,120 MiB. Other runs requested up to 6,000 MiB. The active column reports actual sizes.

| Inputs and mode | Replies | Decode tokens/s | Range | ≥35 | P95 gap (ms) | First token (ms) | With prompt (tokens/s) | Load (s) | Active MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original 32, standard | 12 | 24.93 | 17.90–31.63 | 0 | 60.35 | 585 | 17.25 | 0.26 | 6000 |
| Original 32, hybrid | 12 | 26.12 | 19.04–31.98 | 0 | 54.21 | 586 | 18.02 | 0.63 | 6000 |
| Original 32, reserve | 24 | 24.75 | 14.97–32.81 | 0 | 58.89 | 630 | 17.03 | 0.64 | 6000 |
| Original 32, guard | 12 | 25.28 | 18.27–32.31 | 0 | 63.12 | 663 | 17.19 | 0.64 | 6000 |
| Original 32, both | 12 | 25.57 | 18.18–33.15 | 0 | 56.55 | 638 | 17.42 | 0.62 | 6000 |
| Original 32, pack | 12 | 25.32 | 17.43–32.07 | 0 | 55.62 | 530 | 17.81 | 13.58 | 6000 |
| Original 32, all | 12 | 24.27 | 16.53–32.19 | 0 | 61.84 | 520 | 17.22 | 14.33 | 6000 |
| Original 32, all without mapping | 12 | 23.46 | 16.70–30.79 | 0 | 65.80 | 620 | 16.13 | 14.19 | 5376 |
| Original 32, both on standard | 12 | 24.12 | 16.63–31.38 | 0 | 63.25 | 676 | 16.08 | 0.67 | 5632 |
| Held-out 32, standard | 12 | 24.89 | 17.92–34.84 | 0 | 53.13 | 664 | 16.13 | 0.27 | 6000 |
| Held-out 32, hybrid | 12 | 25.17 | 18.07–34.38 | 0 | 51.15 | 671 | 16.41 | 0.68 | 6000 |
| Held-out 32, reserve | 12 | 25.24 | 18.58–34.36 | 0 | 48.44 | 761 | 16.08 | 0.61 | 6000 |
| Held-out 32, guard | 12 | 24.56 | 18.12–31.92 | 0 | 50.32 | 694 | 15.94 | 0.67 | 6000 |
| Held-out 32, both | 12 | 24.26 | 17.91–35.56 | 1 | 53.50 | 686 | 15.75 | 0.64 | 6000 |
| Held-out 32, pack | 12 | 24.02 | 17.52–32.25 | 0 | 58.05 | 543 | 16.33 | 13.87 | 6000 |
| Held-out 32, all | 12 | 23.38 | 16.75–34.41 | 0 | 53.94 | 709 | 15.45 | 14.19 | 6000 |
| Held-out 32, all without mapping | 12 | 23.02 | 16.45–33.43 | 0 | 55.39 | 651 | 15.59 | 13.57 | 6000 |
| Held-out 32, both on standard | 12 | 23.18 | 15.93–33.69 | 0 | 53.37 | 747 | 14.98 | 0.60 | 5632 |
| Small original, hybrid | 12 | 25.25 | 17.29–31.57 | 0 | 56.56 | 589 | 17.77 | 0.59 | 5120 |
| Small original, reserve | 12 | 25.64 | 18.17–31.69 | 0 | 57.35 | 608 | 17.34 | 0.60 | 5120 |
| Small original, both | 12 | 25.22 | 18.38–30.49 | 0 | 56.01 | 620 | 17.51 | 0.60 | 5120 |
| Small held-out, hybrid | 12 | 23.00 | 14.81–31.83 | 0 | 56.66 | 630 | 15.34 | 0.60 | 5120 |
| Small held-out, reserve | 12 | 25.15 | 18.23–34.47 | 0 | 52.29 | 660 | 16.33 | 0.63 | 5120 |
| Small held-out, both | 12 | 24.69 | 18.44–34.11 | 0 | 53.60 | 723 | 16.32 | 0.60 | 5120 |
| Original 128, hybrid | 12 | 29.16 | 24.67–34.98 | 0 | 48.77 | 615 | 25.58 | 0.62 | 6000 |
| Original 128, both | 12 | 28.39 | 22.79–34.49 | 0 | 49.69 | 693 | 24.84 | 0.63 | 6000 |
| Original 128, all | 12 | 27.65 | 22.15–33.69 | 0 | 52.90 | 610 | 24.44 | 14.16 | 6000 |

### What changed

**Smaller cache.** At 5,120 MiB, reserve alone improved 17 of 24 replies, lifting aggregate throughput from 24.07 to 25.40 tokens/s (+5.5%). The slowest reply rose from 14.81 to 18.17. Adding prompt protection reached 24.95 with a minimum of 18.38. The two switches together reduced row copies from 250.41 to 185.38 GiB across all 24 replies.

The cycling prompt shows why the reserve can help. After mapping three layers, 1,638 streamed slots remain. The previous split allowed 1,392 protected rows and left 246 slots for newcomers. A complete round can select 360 rows. Leaving room for those 360 lowered single-position reloads from 9,991 to 1,982 and raised the cycling reply from 17.29 to 25.58 tokens/s. This only changes cache priority. It cannot guarantee that a given expert will still be present on the next step.

**Larger cache.** At 6,000 MiB the hybrid path with three mapped layers and native execution was faster than the same path with all three changes. Across the two short sets, the two cache switches improved prefill reuse from 37.6% to 48.8% and reduced copies from 169.13 to 147.14 GiB. Yet median disk reads during decode rose from 812 to 966 MiB. A hit in the OS file cache can still require a copy, and a different eviction order can turn some later loads into physical reads. Counting fewer copies alone was a poor predictor of speed.

**Contiguous layout.** Conversion on this M5 took **44.81 seconds** and wrote **16,307,470,368 bytes**. The all-options path had a median startup of 14.26 seconds compared with 0.65 seconds for hybrid. The file format preserved every tested output and produced the same row counts as its unpacked control at the same cache size. Across the 24 short prompts the pack alone brought median first-token latency after loading down to 543 ms from 622 ms. Decode fell to 24.65 tokens/s. Without the mapped prefix the all-options variant also failed to improve speed. Its first run used a smaller active budget, which complicates attribution.

### Reuse and copies

Prompt reuse is the fraction of multi-position prefill rows reused in place on a later single-position pass. Row counts and GiB copied are per-reply means. Disk reads and gather time are medians during decode after the first token. The amount copied also includes prompt processing. Different mapped layer counts change the set of rows eligible for these counters.

| Inputs and mode | Prompt reuse | Prompt rows copied | Decode rows copied | GiB copied | MiB read | Gather (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original 32, hybrid | 38.5% | 976 | 1,628 | 6.44 | 975 | 400 |
| Original 32, reserve | 38.1% | 1,007 | 1,588 | 6.41 | 968 | 432 |
| Original 32, guard | 52.0% | 981 | 1,340 | 5.74 | 1,172 | 470 |
| Original 32, both | 51.3% | 982 | 1,306 | 5.66 | 1,069 | 436 |
| Original 32, pack | 38.5% | 976 | 1,628 | 6.44 | 1,016 | 440 |
| Original 32, all | 51.3% | 982 | 1,306 | 5.66 | 1,189 | 463 |
| Original 32, all without mapping | 51.0% | 1,062 | 1,498 | 6.33 | 1,245 | 501 |
| Held-out 32, hybrid | 36.8% | 1,174 | 1,923 | 7.66 | 749 | 374 |
| Held-out 32, reserve | 35.8% | 1,206 | 1,714 | 7.22 | 765 | 384 |
| Held-out 32, guard | 47.2% | 1,206 | 1,516 | 6.73 | 965 | 394 |
| Held-out 32, both | 46.6% | 1,209 | 1,463 | 6.61 | 966 | 425 |
| Held-out 32, pack | 36.8% | 1,174 | 1,923 | 7.66 | 781 | 425 |
| Held-out 32, all | 46.6% | 1,209 | 1,463 | 6.61 | 946 | 438 |
| Held-out 32, all without mapping | 51.1% | 1,171 | 1,405 | 6.37 | 1,038 | 477 |
| Small original, hybrid | 30.7% | 1,123 | 2,777 | 9.64 | 844 | 417 |
| Small original, reserve | 29.5% | 1,161 | 2,055 | 7.95 | 844 | 453 |
| Small original, both | 42.2% | 1,140 | 1,800 | 7.27 | 883 | 448 |
| Small held-out, hybrid | 30.1% | 1,320 | 3,222 | 11.23 | 701 | 423 |
| Small held-out, reserve | 26.9% | 1,384 | 2,212 | 8.89 | 710 | 400 |
| Small held-out, both | 36.9% | 1,373 | 1,936 | 8.18 | 803 | 416 |

### Separate parallel copy pilot

An [isolated C++ build](examples/results/streaming-pilot-m5.csv) tried synchronous Grand Central Dispatch parallelism across disjoint destination slots in the native reader. A batch of one still used a direct copy. The reader joined all work before releasing the batch. The first 12 inputs ran with the pack and then without it, both with three mapped layers and both cache switches. The two serial controls in that CSV are the same rows as in the main table. All token IDs matched.

Parallel copies with the pack reached 25.34 tokens/s against 24.27 in the earlier serial run. Without the pack the rates were 25.77 and 25.57. The median process CPU time per reply during decode rose from 721 to 756 ms with the pack and from 759 to 798 ms without. There was one run per setting, and they were separated in time. Neither beat the unmodified hybrid result of 26.12 on this set. This prototype is outside the release.

## Use on one Mac

Install the [matching SDK with MLX](MODELS.md#set-up-one-backend) and select the trusted model and environment in the Mac app. Sparkle updates the app separately. Enable expert streaming and the global cache, set a budget and approve CPU and GPU use. Choose **Streamlined Metal**. Standard MLX remains the initial mode when opening the model window. Start a new worker to change settings.

| Mac control | CLI for generate or serve | Python LocalModel |
| --- | --- | --- |
| Reserve one decode step | `--reserve-round` | `reserve_round=True` |
| Protect cache during prefill | `--prefill-guard` | `prefill_guard=True` |
| Choose .ramopack | `--packed-experts experts.ramopack` | `packed_experts="experts.ramopack"` |
| Mapped layers | `--mapped-layers 3` | `mapped_layers=3` |
| Use Native Metal | `--native-metal` | `native_metal=True` |

The first two controls can run independently. The last three are optional. [Native Metal](STORAGE.md#build-native-metal) requires a separate build in the chosen virtual environment. Rebuild the extension after installing this SDK even if you previously built it for 0.19.0. No compiler is run by the app. No file is sent to another computer. Mixed precision, adaptive decoding and experimental decoding are separate modes. Adaptive **cache sizing** and asynchronous reads remain available.

### Make room for one decode step

The shared cache tracks protected rows and rows awaiting reuse. Each streamed layer selects eight experts per position. When one round fits, the reserve caps the protected segment at the number of slots left after subtracting eight per streamed layer. This limits how many older rows can displace newer ones. It does not allocate another pool or pin any GPU memory.

Each expert takes 2,654,208 bytes. With no mapped layers, a complete round needs 972 MiB. With three mapped layers, the first 972 MiB covers those layers and at least 912 MiB more is needed for 360 streamed rows. A smaller pool still operates without this extra reservation. Adaptive sizing reevaluates the split on every pool rebuild. A selected mapped prefix always needs 324 MiB per layer plus at least 32 MiB for the pool. Leave memory for the OS, model, attention, temporary results and mapped file pages.

### Keep a prompt from displacing the decode working set

During multi-position prompt processing, each streamed layer ranks its selected expert IDs by frequency, breaking ties by most recent use. At most `max(1, slots // (2 * streamed_layers))` IDs per layer can gain protection during that pass. Previously protected hits outside that set keep their existing priority. New rows outside the set are loaded for the current computation and become the first eviction candidates after the result is evaluated. All selected experts run, in their original routing order. Single-position decoding uses the usual hit policy.

The limit was chosen after replaying actual router selections from the first 12 public prompts. The second set was kept separate from that decision. The replay measures slot counts only. Wall-clock times come from full model runs.

### Pack the original rows

From the repository root, set `MODEL_DIR` to the original trusted MLX checkpoint. Choose a new output file. Allow about **15.19 GiB** of additional disk space.

```sh
ramo-mlx/bin/python -I -B examples/prepare_packed.py --cpu \
  --model "$MODEL_DIR" --output experts.ramopack
```

The CPU conversion stores 48 × 128 expert rows in layer and expert order. A row contains gate, up and down projections, each with packed 4-bit weights, scales and biases. It copies the validated bytes exactly. The script publishes only a completed private file and never replaces an existing output. Keep the original checkpoint. It supplies the rest of the model, any directly mapped prefix and the fallback for a prompt larger than the pool.

The loader checks the fixed header, geometry, file length, original checkpoint digest and full payload checksum before using the file. The checks read the checkpoint and the new file at startup. Use trusted local files and leave them unchanged while loaded. A checksum cannot identify the publisher. Both Python and optional C++ readers can use one contiguous source range per missing expert. Both still copy into nine destination arrays shared with Metal.

## Reproduce the comparison

Use the [same MLX and MLX Metal wheel builds](MODELS.md#move-consecutive-layers-together) throughout. The macOS 15 arm64 builds of MLX 0.33.0 and MLX Metal 0.33.0, MLX-LM 0.32.2 and CPython 3.13 match the 0.19.0 reference. Build Native Metal after choosing the wheels. Use a smaller budget if the machine lacks headroom.

```sh
measure_streaming() {
  ramo-mlx/bin/python -I -B examples/expert_stability.py \
    --cpu --gpu --model "$MODEL_DIR" --policy adaptive_async-6000 \
    --stream-counters --changes --tokens 32 "$@"
}
measure_hybrid() {
  measure_streaming --native-metal --mapped-layers 3 "$@"
}
measure_streaming > standard.csv
measure_hybrid > hybrid.csv
measure_hybrid --reserve-round > reserve.csv
measure_hybrid --prefill-guard > guard.csv
measure_hybrid --reserve-round --prefill-guard > both.csv
measure_hybrid --packed-experts experts.ramopack > packed.csv
measure_hybrid --reserve-round --prefill-guard --packed-experts experts.ramopack > all.csv
python3 examples/compare_stability.py standard.csv hybrid.csv reserve.csv guard.csv \
  both.csv packed.csv all.csv > verified.csv
```

Use `--held-out` instead of `--changes` for the second 12 prompts. Use `adaptive_async-5120` for the smaller ceiling. For long replies keep `--changes` and set `--tokens 128`. Run each configuration in a separate process and compare identical schedules. The merger checks token counts, token ID digests and pressure at the request boundaries. Stop if pressure rises.

### What the counters mean

The benchmark counts unique IDs per streamed layer call. Directly mapped layers contribute no copied rows. `prefill_rows` counts rows used in multi-position prefill. `prefill_preferred` counts those selected for priority by the guard. `prefill_reused` counts each prefill row at most once if it is hit again on a single-position pass before a reload. `prefill_loads` and `decode_loads` count rows copied during those two phases. The final prompt token is a single-position input. `copied_bytes` is the sum of those counts times the row size. The benchmark rejects oversized bypasses when stream counters are active. Copy traffic includes file-cache hits. Process disk reads, time spent in the row loader and elapsed decode time are different measurements. Reads and GPU execution can overlap.
