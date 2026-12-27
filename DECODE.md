# Expert cache experiments on Apple M5

Use the full local Qwen3-30B-A3B 4-bit checkpoint and the [matching MLX build](STREAMING.md#reproduce-the-comparison). Keep **Standard MLX** for the original path. These options require the version 0.21.0 SDK in the selected Python environment. The Mac app updates separately. No new peer permissions are required for local inference.

## M5 measurements

**The target remains open.** None of the 216 main replies or 12 additional pack replies reached 35 decode tokens/s. All 9,600 tokens matched the reference by length and digest. At 6,000 MiB the dynamic reserve gave no clear advantage over Hybrid on short prompts (23.45 versus 23.40 tokens/s) or longer replies (27.71 versus 27.68). Combining it with direct groups lowered short-prompt decode to 21.96. Keep these new options off unless a measurement on your own workload favors them.

This experiment asks whether every changed prompt reaches 35 decode tokens/s at the original 4-bit precision. Each process loaded Qwen3-30B-A3B once, reused expert storage between 12 distinct public prompts and reset attention for every input. The first request counts. The host was an Apple M5 with 24 GiB on macOS 27.0, using Python 3.13, the macOS 15 arm64 MLX and MLX Metal 0.33.0 wheels and MLX-LM 0.32.2. No peer took part. All runs used asynchronous reads and adaptive sizing. The OS file cache was left alone.

**Hybrid** is the existing three mapped layers and Native Metal configuration. **Dynamic** and **Fixed** each change its reserve policy. **Pack** uses the contiguous 4-bit file with ordinary copies. **Group** maps the first eight experts from that file per streamed layer. **Combined** adds the dynamic reserve to Group. Prefill protection was off. We tested the first aligned group to avoid selecting rows from the evaluation prompts.

- At 6,000 MiB the [initial set](examples/results/decode-changes-m5.csv) ran Hybrid, Dynamic and Group. The [held-out set](examples/results/decode-held-m5.csv) reversed that order. Pack and Combined ran later on the first set and in reverse order on the second. The first held-out Pack process used 5,632 MiB. A separate repeat after the long runs is shown without replacing the original reading.
- At 5,120 MiB the [initial set](examples/results/decode-small-changes-m5.csv) ran Hybrid, Dynamic and Fixed. The [held-out set](examples/results/decode-small-held-m5.csv) reversed that order. The [longer replies](examples/results/decode-long-m5.csv) use the first set with a 6,000 MiB ceiling.
- Rates divide all inter-token intervals by the sum of their durations. The range and threshold count use individual reply rates. First-token latency, per-reply p95 gap and startup time are medians. Worst time includes the prompt and final cleanup but excludes model loading and tokenization. These small sequential trials share background activity. Differences of less than one percent should be treated as inconclusive.

| Mode | Replies | Tokens each | Active MiB | Decode tokens/s | Range | ≥35 | First token ms | Worst time ms | P95 gap ms | Load s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid | 24 | 32 | 6000 | 23.40 | 15.54–34.34 | 0 | 764 | 3473 | 63.3 | 0.67 |
| Dynamic | 24 | 32 | 6000 | 23.45 | 16.17–34.31 | 0 | 825 | 3543 | 62.7 | 0.70 |
| Pack | 24 | 32 | 5632 / 6000 | 23.57 | 14.77–33.07 | 0 | 635 | 3475 | 62.6 | 13.76 |
| Group | 24 | 32 | 6000 | 19.96 | 11.57–28.24 | 0 | 749 | 3686 | 68.0 | 13.74 |
| Combined | 24 | 32 | 6000 | 21.96 | 15.54–29.80 | 0 | 631 | 3212 | 62.4 | 13.62 |
| Hybrid | 24 | 32 | 5120 | 23.15 | 14.33–33.91 | 0 | 660 | 3170 | 58.7 | 0.62 |
| Fixed | 24 | 32 | 5120 | 23.11 | 15.28–33.15 | 0 | 741 | 3099 | 65.1 | 0.63 |
| Dynamic | 24 | 32 | 5120 | 23.26 | 14.88–34.13 | 0 | 746 | 3597 | 57.9 | 0.61 |
| Hybrid | 12 | 128 | 6000 | 27.68 | 22.96–33.60 | 0 | 701 | 6445 | 54.8 | 0.67 |
| Dynamic | 12 | 128 | 6000 | 27.71 | 21.70–34.18 | 0 | 733 | 6575 | 56.2 | 0.66 |
| Pack repeat | 12 | 32 | 6000 | 18.34 | 12.69–26.02 | 0 | 915 | 3862 | 98.0 | 14.26 |

### What the reserve changed

At 6,000 MiB, Dynamic activated twice and remained active for 30 of 768 single-position passes. It beat Hybrid on 12 of 24 prompts. Across those 24 replies the decode rate rose 0.23%, but median latency to the first token increased by 61 ms. The two prompts that triggered a reservation went from 16.82 to 16.17 and from 15.54 to 18.26 tokens/s.

At 5,120 MiB, Dynamic activated eight times, with 100 active passes out of 768. It reduced single-position loads from 71,988 to 54,533 and total row copies including prefill from 250.41 to 207.36 GiB. Median disk reads during decode increased from 930 to 1,014 MiB. The cycling prompt improved from 15.24 to 21.54 tokens/s. Across all prompts, only 11 of 24 replies were faster. The slowest decode rate increased, but the longest overall reply took 427 ms more. Each activation had a matching release. The cache's contents can still influence the next topic.

The earlier [5.5% gain with a fixed reserve](STREAMING.md#m5-measurements) did not repeat. Fixed produced the same total copy volume of 202.07 GiB as before. The earlier hybrid run had 762 MiB median process disk reads during decode at this budget, compared with 930 MiB here. This points to an important source of variability. It does not isolate a single cause.

### Cost of the mapped groups

The fixed group served 23,850 additional routes directly over 24 short answers including prompt processing. It also took 911.25 MiB away from the pool. The streamed side needed 58,004 single-position loads against 42,612 in Hybrid. Adding Dynamic brought this down to 47,449. The first eight experts were fixed across topics, and split selections can add dispatches. Fewer copies for the mapped rows did not translate into a faster decoder.

At a matched 6,000 MiB the first set reached 24.35 tokens/s with Pack and 20.83 with Group. On the second set Group reached 19.16 and Pack reached 22.84 at 5,632 MiB. The Pack repeat at 6,000 MiB reached 18.34. Median disk reads in the two Pack runs on the same inputs were 932 and 1,115 MiB during decode. There is no consistent direct-view advantage. Both paths spend about 14 seconds validating and loading at startup, compared with about 0.7 seconds without a pack.

### Where the time went

The [ordinary reader](examples/results/profile-native-m5.csv), [page and copy probe](examples/results/profile-probe-m5.csv) and [Metal timestamps](examples/results/profile-metal-m5.csv) ran in separate processes. Each ran the first set of 12 prompts with a 32-token answer, followed immediately by the same input again with fresh attention state. Each adds 24 verified replies outside the main benchmark. All three kept an active 6,000 MiB budget with the hybrid configuration. The ordinary and page probes used SDK 0.20.0. The optional Metal profiler used SDK 0.21.0. The original weights, MLX builds, token digests and total bytes copied by the ordinary, page and Metal probes agreed per schedule.

The following means cover 372 inter-token intervals per case. Startup, prompt handling and the first token are excluded. Timers overlap. Compare within each pair of rows.

| Measurement | Changed input | Immediate repeat |
| --- | ---: | ---: |
| Ordinary decode, tokens/s | 24.29 | 34.04 |
| Ordinary wall time per token, ms | 41.16 | 29.37 |
| Ordinary reader per token, ms | 15.18 | 2.58 |
| Process disk reads per token, MiB | 35.25 | 1.57 |
| Slot copies per token, MiB | 121.23 | 46.11 |
| Probe, advisory calls per token, ms | 3.28 | 0.64 |
| Probe, source page access per token, ms | 8.98 | 0.85 |
| Probe, subsequent copy per token, ms | 3.12 | 1.20 |
| Metal, sampled GPU intervals per token, ms | 7.72 | 7.27 |

Six of the twelve immediate repeats reached 35 tokens/s. None of their first attempts did. The **11.79 ms** reduction in average wall time is a measure of warm reuse under these conditions. It includes a smaller set of loaded rows, warmer file pages, different GPU submissions and other changes. Removing it in full would still leave 29.37 ms per token against a target of 28.57 ms. The page probe touched every selected source page before copying. Its 8.98 ms includes 4.15 ms of reader-thread CPU time. The difference includes scheduling and waiting and cannot be assigned entirely to disk.

The Metal probe measured the union of **31,993** valid command-buffer intervals on changes and **30,080** on repeats, from 35,712 markers in each case. Respectively 3,719 and 5,632 markers had no timestamp. No duplicate pairs were reported. GPU time outside the sampled buffers is unknown. Explicit synchronization inflated mean wall time to 52.07 and 39.84 ms in these runs. The sampled durations cannot establish aggregate GPU utilization or an upper bound on achievable throughput.

## Dynamic reserve

In **Streamlined Metal** set **Decode reserve** to **Dynamic**. Alternatively use `--dynamic-reserve` or `dynamic_reserve=True`. A fixed reservation remains available as **Fixed** or `--reserve-round`. Choose one policy. Prefill protection is independent.

A full round needs up to eight slots for each streamed layer. If the pool cannot fit a round or the ordinary eviction split already leaves enough room, the dynamic policy does nothing. Otherwise the worker remembers only the last single-position selection per layer. When a complete sweep reloads at least one immediately reselected row per streamed layer on average, older protected rows lose priority. The cache keeps room for a new round without allocating extra slots.

The ordinary split returns after three consecutive rounds averaging at most two misses per streamed layer, on a new prefill, at the end of a request or when the pool is rebuilt. Rows keep their current order. Restoring priority does not undo earlier evictions. The benchmark reports activations, releases, observed rounds, active rounds and immediately repeated loads per reply. The last prompt token counts as a single-position pass.

## Direct views of packed groups

Prepare a trusted [packed file](STREAMING.md#pack-the-original-rows) for this checkpoint. Select it in **Streamlined Metal** and set **Direct groups** to one. The CLI uses `--packed-experts experts.ramopack --direct-groups 1`. The Python options are `packed_experts` and `direct_groups`. Zero retains the copy path. Values from one to eight select that many eight-expert groups starting at expert zero of **each** streamed layer. Selection is fixed across all prompts.

Each group uses 20.25 MiB per streamed layer. Each expert spans 162 pages of 16 KiB, starting after the page-aligned pack header. The worker imports only the selected prefix of each streamed layer as a shared read-only buffer. Nine strided views address the fields of each row. MLX can still create internal temporaries and the OS can fault in file pages. Selected rows do not pass through the Ramo slot loader. Routes that cross the boundary run both parts, then return to the original order before weighting.

Three complete mapped layers plus one group in each of 45 streamed layers consume 972 + 911.25 MiB of the active cache. That leaves 4,116.75 MiB for ordinary slots under a 6,000 MiB ceiling. The minimum budget is 1,916 MiB including 32 MiB for streaming. A full decode reservation requires 2,795 MiB. On a smaller machine choose fewer groups or layers. The bounded views count against the budget even if the OS has reclaimed their pages. The original model and pack remain mapped for ordinary reads.

## Reproduce the comparison

Use one worker at a time. Set `MODEL_DIR` to the trusted checkpoint, [build Native Metal](STORAGE.md#build-native-metal) in the selected environment and follow the [profiling guide](examples/STREAM_PROFILE.md) for per-token measurements.

```sh
measure_policy() {
  ramo-mlx/bin/python -I -B examples/expert_stability.py \
    --cpu --gpu --model "$MODEL_DIR" --policy adaptive_async-6000 \
    --stream-counters --changes --tokens 32 --native-metal --mapped-layers 3 "$@"
}
measure_policy > hybrid.csv
measure_policy --dynamic-reserve > dynamic.csv
measure_policy --packed-experts experts.ramopack > pack.csv
measure_policy --packed-experts experts.ramopack --direct-groups 1 > group.csv
measure_policy --packed-experts experts.ramopack --direct-groups 1 --dynamic-reserve > combined.csv
python3 examples/compare_stability.py hybrid.csv dynamic.csv pack.csv group.csv combined.csv > checked.csv
```

Replace `--changes` with `--held-out` for the other 12 prompts. At `adaptive_async-5120` compare hybrid, dynamic and `--reserve-round` with the original checkpoint. The two sets have distinct inputs. Keep the 128-token runs separate. Stop on memory pressure, mismatched lengths or different token ID digests. The profiler measures immediate replays separately. A warm replay has different file and slot reuse from a change of topic.
