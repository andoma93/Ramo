# Reading missing Qwen3 experts on Apple M5

Four parallel readers reduced the time to finish 24 short answers from **47.60 to 43.50 seconds**. Most of the saving came before the first output token. Total decoding time fell by 1.01 seconds. The 35 tokens/s target on every changed prompt remains open.

## Try the measured settings

Use Ramo 0.24.0 and the matching SDK. Follow the [local setup](MODELS.md) and [build Native Metal](STORAGE.md#build-native-metal) inside your trusted Python environment. Rebuild the extension when updating the SDK. No model conversion or peer access is needed.

1. In **Local model** choose **MLX · Metal**, your environment and a Qwen3-30B-A3B 4-bit checkpoint.
2. Enable **Stream Qwen3 MoE experts from disk** and **Use a global expert cache**. In **Streamlined Metal**, click **Use M5 test settings**. This changes the cache ceiling to 6,000 MiB and enables adaptive sizing and asynchronous loading. It selects three mapped layers, Native Metal, four parallel reads and a split at one miss. It clears the optional packed file selection, extra reserve, prefill guard and cost preference.
3. For successive prompts enable **Keep model loaded between prompts**. Review the budget and allow local CPU and Metal execution. Check the active cache size in the result. A smaller cache changes the experiment. Unload the session to change settings.

Standard MLX remains the default. The profile is optional. On other hardware, keep a smaller budget if necessary. The three mapped layers alone count for 972 MiB. At 6,000 MiB the remaining 5,028 MiB buy 1,986 whole expert slots, shared by 45 layers. Attention, other model weights, temporary allocations and OS file caching use additional memory.

## What changes in the worker

The Python [model options](sdk/README.md#generate-locally) and local `generate` and `serve` commands accept the same settings. The three controls require cached, streamed MLX with Native Metal and asynchronous loading. Choose them before the worker starts.

- **Parallel reads** (`--readers 1|2|4`) caps simultaneous expert copies within one layer. Each missing expert owns one destination slot. After the usual read advice, native readers copy its nine fields directly from validated mappings. The owner waits for all readers before making the slots visible. A single missing row runs inline on the reader. Actual parallelism depends on the number of misses and the OS. One untimed reader keeps the previous field-major order. Parallel or timed reads traverse one expert at a time.
- **Split at** (`--split-min 1` through `8`) applies to a single position with both hits and misses. At or above the threshold, the GPU can compute hits during the read. The worker runs misses separately and restores the original expert order before weighting. Below it, one expert batch runs after loading. With eight selected experts, 8 means **Never**. All-hit and all-miss selections always run together. Prefill has its own single batch.
- **Favor experts that take longer to load** (`--cost-aware`) times the nine copies of each expert. The timer includes page faults, contention and scheduling delays. When the protected queue overflows, the older of its two oldest entries gets one more turn if its measured load took longer. Its credit resets on a new load. The cold queue and slot limits stay unchanged. Timing data is per slot and disappears on a resize or unload. The four-reader comparison keeps traversal order consistent between the two retention policies.

## M5 measurements

One Apple M5 with 24 GiB, macOS 27.0, CPython 3.13, MLX and MLX Metal 0.33.0 (macOS 15 arm64 wheels), MLX-LM 0.32.2, Qwen3-30B-A3B with its original affine 4-bit group-64 weights. Each process loaded once and kept the same 6,000 MiB active cache, three mapped layers and native execution. Every prompt had a fresh attention cache. No pack, direct group, additional reserve, prefill protection or peer was used. The OS file cache was left alone. All measured requests started and ended at normal memory pressure.

A preliminary environment check with the macOS 27 wheels changed nine of the first twelve reply digests and initially used a smaller active budget. We discarded it and matched the [reference wheels](MODELS.md#move-consecutive-layers-together) before collecting any comparisons. Earlier [wheel comparisons](STORAGE.md#reproduce-the-measurements) also found output differences. Timing comparisons below use a fresh one-reader control from the same build.

The [first schedule](examples/results/reads-changes-m5.csv) selected **four readers, split at one miss, ordinary retention**. It had the highest aggregate decode and whole-response rate in that schedule. We fixed those settings before the [second schedule](examples/results/reads-held-m5.csv), reversed the order of the eight configurations and kept prompt order fixed. The second set was held out from this selection. Both public sets were used in earlier steps. We preserved all 192 main replies of 32 tokens, including the first reply in each process.

| Readers | Split at | Cost preference | First set, tokens/s | Second set, tokens/s | Combined decode | Min–max | ≥35 | Including prompt | First token ms | P95 gap ms | Worst reply ms |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | Off | 25.15 | 23.52 | 24.31 | 16.55–35.83 | 1 | 16.13 | 678 | 58.1 | 3,268 |
| 1 | Never | Off | 23.37 | 22.39 | 22.87 | 16.23–30.62 | 0 | 15.47 | 736 | 61.3 | 3,393 |
| 2 | 1 | Off | 24.97 | 23.70 | 24.32 | 16.01–34.82 | 0 | 16.77 | 602 | 55.0 | 3,040 |
| **4** | **1** | **Off** | **25.82** | **24.49** | **25.14** | **17.40–32.24** | **0** | **17.65** | **544** | **59.8** | **2,895** |
| 1 | 1 | On | 24.31 | 22.62 | 23.43 | 14.17–35.34 | 1 | 15.63 | 719 | 59.5 | 3,537 |
| 4 | 1 | On | 25.42 | 24.09 | 24.74 | 17.35–33.44 | 0 | 17.35 | 568 | 56.2 | 2,911 |
| 4 | Never | Off | 23.71 | 22.07 | 22.86 | 14.98–33.48 | 0 | 16.59 | 549 | 62.9 | 3,346 |
| 4 | 2 | Off | 24.65 | 23.07 | 23.83 | 16.45–34.25 | 0 | 17.19 | 537 | 56.6 | 2,995 |

Decode divides all inter-token intervals by their combined time. The rate including prompt processing divides output tokens by total generation time, including final cleanup and excluding load and tokenization. First-token latency and the per-reply 95th percentile of gaps are medians. The fastest aggregate setting had a slightly worse median p95 gap than one reader. Two readers had the lowest median p95 gap.

Across the 24 prompts, four readers beat one on 23 first-token times, 18 decode times and 22 full replies. The aggregate gains were **3.40% in decode and 9.42% including prompt processing**. The median of the individual decode rates actually fell from 26.5 to 25.9 tokens/s. Slow replies contribute more wall time to the aggregate. Avoid treating this as a uniform speedup.

### Work per decoded token

Each line covers 744 intervals. CPU time sums process CPU across threads. Reads are the disk bytes macOS attributes to this process during decode, including incidental reads and read-ahead. Copies count the logical bytes placed in streamed slots after the first token. The ratio is a process-level proxy for read amplification. It can be below one because file-backed pages may already be resident. It cannot establish physical SSD amplification. Reader wall time can overlap Metal execution.

| Readers | Split at | Cost preference | CPU ms | Reader ms | Read MiB | Copied MiB | Read / copied |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | Off | 26.7 | 16.3 | 32.2 | 131.5 | 0.245 |
| 1 | Never | Off | 21.9 | 15.8 | 32.2 | 131.5 | 0.245 |
| 2 | 1 | Off | 29.1 | 15.5 | 32.6 | 131.5 | 0.248 |
| 4 | 1 | Off | 30.0 | 14.9 | 32.3 | 131.5 | 0.245 |
| 1 | 1 | On | 27.4 | 17.5 | 33.2 | 134.6 | 0.247 |
| 4 | 1 | On | 30.7 | 15.6 | 33.4 | 134.3 | 0.249 |
| 4 | Never | Off | 24.9 | 15.4 | 32.8 | 131.5 | 0.250 |
| 4 | 2 | Off | 28.1 | 15.0 | 31.7 | 131.5 | 0.241 |

Four readers used 12.26% more process CPU time than one during decode. Process disk reads changed by just 0.12% and the worker copied exactly the same bytes. Giving expensive rows a second chance increased both reads and copies and lowered aggregate throughput on both schedules. Keep this option off for this workload.

### When to split a layer

These means run from the cache decision in one layer to the same point in the next layer. They include loading, expert execution, the next attention and routing decision and host overhead. No additional GPU fence was inserted. The first output token, last streamed layer, fully cached layers and full misses are excluded as starting samples. The four configurations below used the same selections and counts.

| Missing experts | Samples per mode | 1 reader, split µs | 1 reader, together µs | 4 readers, split µs | 4 readers, together µs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9,861 | 791 | 886 | 783 | 934 |
| 2 | 5,263 | 1,123 | 1,213 | 1,053 | 1,189 |
| 3 | 2,448 | 1,412 | 1,509 | 1,310 | 1,386 |
| 4 | 1,092 | 1,673 | 1,722 | 1,465 | 1,625 |
| 5 | 462 | 1,958 | 1,984 | 1,810 | 1,822 |
| 6 | 239 | 2,147 | 2,205 | 1,890 | 1,901 |
| 7 | 143 | 1,968 | 2,018 | 2,005 | 1,882 |

Splitting was most useful at one or two misses. With four readers and seven misses, processing the layer together was faster in this small sample. That bucket is under 1% of mixed observations. Waiting for two misses before splitting sacrificed the largest bucket. The selected minimum remains one.

## Repeatability

Two [additional pairs](examples/results/reads-repeat-m5.csv) on the second set alternated one then four readers, followed by four then one. Each run used a fresh process. Four readers won 19 of 24 decode comparisons and 23 of 24 full replies. These are repeated schedules with shared OS cache history. The 24 inputs in the main comparison remain the only distinct inputs.

| Second set | Decode, 1 reader | Decode, 4 readers | Including prompt, 1 reader | Including prompt, 4 readers |
| --- | ---: | ---: | ---: | ---: |
| Main comparison | 23.52 | 24.49 | 15.41 | 16.70 |
| Repeat, one first | 23.06 | 24.52 | 15.04 | 17.09 |
| Repeat, four first | 22.87 | 24.62 | 14.64 | 17.04 |

## Longer replies

The [128-token check](examples/results/reads-long-m5.csv) used the first 12 inputs and a fresh worker for each mode, four readers first. The gain shrank to **1.71% during decode and 3.50% overall**. Four readers won 8 of 12 decode comparisons and finished 10 full replies sooner. Their lowest rate was slightly worse. This single pair of schedules gives limited evidence about sustained generation.

| Readers | Decode tokens/s | Min–max | Including prompt | First token ms | P95 gap ms | CPU ms per interval | Read MiB per interval |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 27.58 | 22.93–33.82 | 24.25 | 609 | 54.2 | 22.5 | 20.8 |
| 4 | 28.05 | 22.57–33.03 | 25.10 | 525 | 51.5 | 24.2 | 21.3 |

Across all 264 measured replies, the lengths and digests of all 10,752 generated token IDs matched the step 35.6 references. Two individual short replies reached 35 tokens/s, both using one reader. None of the four-reader replies reached it.

## Reproduce the measurements

Use the [same MLX wheel builds](MODELS.md#move-consecutive-layers-together) and set `MODEL_DIR` to the trusted checkpoint folder. Run from the repository root with only one model worker at a time. Each label below encodes the reader limit, split threshold and cost flag in that order. The first set uses the table order above. Confirm the settings before running the second set in reverse order.

```sh
measure_reads() {
  local prefix="$1" schedule="$2" length="$3" settings="$4"
  local readers=${settings%??} tail=${settings#?}
  local split=${tail%?} cost=${tail#?}
  set --
  if [ "$cost" = 1 ]; then set -- --cost-aware; fi
  ramo-mlx/bin/python -I -B examples/expert_stability.py \
    --model "$MODEL_DIR" --cpu --gpu --policy adaptive_async-6000 \
    --read-counters --native-metal --mapped-layers 3 "$schedule" --tokens "$length" \
    --readers "$readers" --split-min "$split" "$@" > "${prefix}_${settings}.csv"
}

for mode in 110 180 210 410 111 411 480 420; do
  measure_reads a --changes 32 "$mode" || break
done
python3 examples/compare_stability.py a_*.csv > first.csv
python3 examples/summarize_reads.py first.csv examples/results/decode-changes-m5.csv

for mode in 420 480 411 111 410 210 180 110; do
  measure_reads h --held-out 32 "$mode" || break
done
python3 examples/compare_stability.py h_*.csv > second.csv
python3 examples/summarize_reads.py second.csv examples/results/decode-held-m5.csv
```

Use a clean output directory for each experiment or move old CSV files out of the way. Check that eight configurations completed in each main schedule. Repeat with the two settings 110 and 410 in alternating order. For the long check, run 410 then 110 with `--changes`, 128 tokens and the [long reference](examples/results/decode-long-m5.csv). Stop if pressure rises, the active size changes or any output differs.

The [summary tool](examples/summarize_reads.py) verifies the merged records against the first 12 rows of the supplied reference, including lengths and SHA-256 digests of the token IDs. It reports per-run totals and mixed-layer means. Use the same input order, checkpoint and builds throughout. Different cache states and background activity can change the ranking.
