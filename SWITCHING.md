# Changing the prompt on every request

On one 24 GiB Apple M5, the fastest tested configuration delivered **24.69 decode tokens/s** across 24 short generations. The two runs reached 24.71 and 24.67. Individual prompts ranged from **17.93 to 31.04**. None reached 35. A repeatable average still leaves a wide range of response times.

To try it on a Mac with enough free memory, [install the matching SDK](MODELS.md#set-up-one-backend), enable MLX expert streaming, choose **Use a global expert cache** and set a ceiling of 6,000 MiB. Enable **Keep model loaded between prompts**, **Adaptive cache** and **Load experts asynchronously**. Lower the ceiling if needed. Other weights, temporary buffers and the rest of the system need memory too. Use **Unload** when finished. All three options are local and start off.

## What we measured

We ran the full [Qwen3-30B-A3B 4-bit checkpoint](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit/tree/d388dead1515f5e085ef7a0431dd8fadf0886c57) on macOS 27.0 with MLX 0.33.0 and MLX-LM 0.32.2. No peers participated. Each worker saw the same [12 public prompts](examples/expert_stability.py) once, from general knowledge through programming, narrative, translation and SQL. The worker retained the expert pool and reset the attention cache each time. The first request counts. All 120 generations produced 32 tokens and matched the reference token digest for that input. See the [request data](examples/results/changed-prompts-m5.csv).

| SDK | Cache and reads | Replies | Aggregate decode | Median | Slowest–fastest | Median first token | Median p95 gap | Including prompt |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.15.0 | Fixed 5,184 MiB, synchronous | 12 | 22.04 | 22.30 | 15.64–29.01 | 802 ms | 71.34 ms | 14.74 |
| 0.15.0 | Fixed 6,000 MiB, synchronous | 12 | 22.59 | 22.64 | 16.01–29.86 | 746 ms | 66.78 ms | 14.64 |
| 0.16.0 | Fixed 6,000 MiB, synchronous | 24 | 23.15 | 23.87 | 16.21–30.35 | 728 ms | 64.09 ms | 15.43 |
| 0.16.0 | Adaptive, synchronous | 24 | 23.58 | 23.97 | 17.31–30.00 | 691 ms | 63.46 ms | 16.10 |
| 0.16.0 | Fixed 6,000 MiB, asynchronous | 24 | 23.76 | 23.61 | 16.78–30.76 | 756 ms | 62.77 ms | 15.61 |
| 0.16.0 | Adaptive, asynchronous | 24 | **24.69** | **24.79** | **17.93–31.04** | 712 ms | 60.32 ms | **16.59** |

Rates are tokens/s. Aggregate decode divides the total number of intervals by the total time from first to last token. The last column divides all output tokens by generation time, including prompt processing and final cleanup. Both exclude model load and tokenization. The gap column takes the median of each reply's 95th percentile across its 31 intervals. A uniform 35 tokens/s requires 28.57 ms per interval. The legacy `late_gaps` CSV field uses the earlier 28 tokens/s threshold.

In 0.16.0 we ran adaptive synchronous, adaptive asynchronous and fixed synchronous, then reversed that order. Two separate fixed asynchronous controls followed. The adaptive pool stayed at 6,000 MiB in every timed request. At this size adaptive mode protects up to 85% of slots for reused experts, compared with 75% in fixed mode. The results include that policy difference and the memory checks. They do not measure a speed gain from resizing. The best setting gained about 6.7% against the same SDK's fixed synchronous control. The older SDK and the asynchronous controls ran separately. File residency, scheduling and background load may shift the comparison. More runs and new prompt orders are needed to generalize.

### Longer responses

We followed up with [128 output tokens per prompt](examples/results/changed-prompts-long-m5.csv), changing only `--tokens` and running one fresh worker per configuration. Adaptive asynchronous reads reached **25.88 tokens/s** (18.61–32.10), followed by 25.16 (18.95–31.30) for fixed synchronous reads. The same 12 prompts produced identical token sequences across the two runs. Neither configuration reached 35 on any of them. The small difference in aggregate rates needs replication.

## Where the time goes

In the two adaptive asynchronous runs, SQL selected enough different rows to cause 4,069 cache misses per request, including prompt processing. Its decode phase alone recorded 2,931–2,964 MiB of process reads. Translation had 1,890 misses and 533–543 MiB of decode reads. The same worker delivered about 18 tokens/s on SQL and 31 on translation. The operating system can serve parts of the checkpoint from memory. Counting missing rows alone cannot predict read time.

We also [profiled the fixed 6,000 MiB path](examples/PROFILING.md) before the changes. The [per-generation measurements](examples/results/dispatch-m5.csv) report milliseconds per decode interval, with read bytes for the whole decode phase. Prompt 0 had one warm-up and two repetitions per mode. Prompt 3 started in a fresh worker with no warm-up and ran once per mode. These two examples differ in both prompt and cache history.

| Example | Natural wall | Calling thread CPU | All process CPU | Traced wall | Route and prior work | Gather | Forced synchronization wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Warm geography | 27.13 | 5.89 | 11.17 | 26.76 | 23.05 | 0.00 | 36.21 |
| First Python request | 62.84 | 28.05 | 33.33 | 63.87 | 26.27 | 33.28 | 71.05 |

CPU columns come from natural runs. The route and gather windows come from traced runs. Route time includes earlier deferred operations, waiting for indices and host work. In the first Python request, gathering used 22.13 ms of reader CPU time per interval. Extra Metal barriers slowed both examples. These host timings cannot isolate kernel duration. A separate small Metal capture verified the capture path and stayed private.

The fastest changing-prompt setting averages 40.50 ms per interval. Reaching 35 requires saving about 11.93 ms on that average and even more on slower prompts. The next experiment should measure a smaller number of CPU round trips on cache hits and the cost of copying missing rows into the shared tables. Keep token IDs, memory limits and the cold first request in the comparison.

## Reproduce the short runs

From the repository root, set `MODEL_DIR` to the local checkpoint and use the [MLX environment](MODELS.md#set-up-one-backend). Start each run as a separate process. Keep the system under normal memory pressure and choose a lower limit on smaller machines.

```sh
set -e
for run in a_adaptive-6000 a_adaptive_async-6000 a_sync-6000 \
           b_sync-6000 b_adaptive_async-6000 b_adaptive-6000 \
           c_async-6000 d_async-6000
do
  ramo-mlx/bin/python -I -B examples/expert_stability.py \
    --model "$MODEL_DIR" --cpu --gpu --changes --tokens 32 \
    --policy "${run#*_}" > "$run.csv"
done
python3 examples/compare_stability.py a_sync-6000.csv a_adaptive-6000.csv \
  a_adaptive_async-6000.csv b_sync-6000.csv b_adaptive_async-6000.csv \
  b_adaptive-6000.csv c_async-6000.csv d_async-6000.csv > comparison.csv
```

Use the same script with the 0.15.0 wheel and `sync-6000` or `sync-5184` for the older controls. Pass those CSVs first to check the token digests across versions. The [earlier schedule](STABILITY.md) includes immediate repeats, which can be much faster.
