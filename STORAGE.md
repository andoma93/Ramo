# Local expert storage and execution

This page records the 0.19.0 experiments. For 0.20.0, see [streaming policy and contiguous experts](STREAMING.md).

These experiments use the full [4-bit Qwen3-30B-A3B checkpoint](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit/tree/d388dead1515f5e085ef7a0431dd8fadf0886c57) on one Apple silicon Mac. The target is **at least 35 decode tokens/s for every new prompt** with the same greedy tokens as Standard MLX. That gives each response a mean inter-token budget of 28.57 ms. A warm repeat or an aggregate above 35 would be insufficient.

## M5 measurements

One Apple M5 with 24 GiB running macOS 27.0 used the macOS 15 arm64 MLX builds described below. Each worker used asynchronous reads and adaptive sizing under a 6,000 MiB ceiling. The active allocation is shown separately. No peer was used. Pressure was normal at the logged request boundaries. These sequential runs share the system file cache. They are small samples from one computer.

### Matching 4-bit outputs

**The combined mode reached 35 tokens/s on one of 48 replies.** All 168 original 4-bit benchmark replies preserved the 4-bit reference token counts and SHA-256 digests per input and output length. The 48 lower-precision replies are separate.

The [first 12 topics](examples/results/storage-changes-m5.csv) used the standard, native, mapped 3, combined and mapped 8 modes in that order. After the mixed runs and quality checks we repeated combined, native and standard in reverse order. The [second 12 topics](examples/results/storage-held-m5.csv) used standard, combined, native and mapped 3. The [longer replies](examples/results/storage-long-m5.csv) used combined and then standard on the first set. Combined means three mapped layers and native execution for the other 45. All intervals within a run count, including stalls.

| Inputs and mode | Replies | Decode tokens/s | Range | ≥35 | P95 gap (ms) | First token (ms) | With prompt (tokens/s) | Active MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original 32, standard | 24 | 24.03 | 16.98–32.30 | 0 | 62.44 | 612 | 16.69 | 6000 |
| Original 32, native | 24 | 24.32 | 16.88–32.10 | 0 | 63.17 | 603 | 16.68 | 5632 / 6000 |
| Original 32, mapped 3 | 12 | 25.49 | 19.04–32.47 | 0 | 57.50 | 632 | 17.26 | 6000 |
| Original 32, combined | 24 | 25.75 | 18.91–33.44 | 0 | 56.44 | 618 | 17.42 | 6000 |
| Original 32, mapped 8 | 12 | 23.78 | 15.92–30.02 | 0 | 62.99 | 528 | 16.96 | 6000 |
| Held-out 32, standard | 12 | 24.55 | 17.00–35.40 | 1 | 55.16 | 663 | 16.21 | 6000 |
| Held-out 32, native | 12 | 24.52 | 17.36–33.66 | 0 | 52.48 | 671 | 15.79 | 5632 |
| Held-out 32, mapped 3 | 12 | 25.12 | 17.96–32.64 | 0 | 52.22 | 658 | 16.32 | 6000 |
| Held-out 32, combined | 12 | 25.35 | 17.20–35.58 | 1 | 47.81 | 665 | 16.45 | 6000 |
| Original 128, standard | 12 | 28.42 | 23.97–33.48 | 0 | 51.29 | 729 | 24.80 | 6000 |
| Original 128, combined | 12 | 28.70 | 24.41–34.32 | 0 | 52.56 | 687 | 24.95 | 6000 |

Decode throughput divides the total number of inter-token intervals by the sum of their durations. P95 gap is the median of the per-reply 95th percentiles. First-token latency is also a median. The prompt-inclusive rate includes final cleanup. Both rates exclude tokenization and model loading. Measurements retain every completed run in this comparison. The first 12 topics were run twice for standard, native and combined, so they have more weight in the pooled short results.

Across the **36 matched short replies**, combined beat standard on 27. Aggregate decode rose from **24.20 to 25.62 tokens/s** (+5.8%). Including prompt processing, throughput rose from 16.53 to 17.08 tokens/s. Median p95 gap fell from 59.55 to 54.79 ms. The two standard runs on the first topics reached 25.21 and 22.96. Combined reached 26.02 and 25.49. The variation between runs cautions against treating the measured gain as a constant.

- **Mapped layers.** Mapping three layers reserves 972 MiB and leaves 5,028 MiB in a 6,000 MiB cache. Mapping eight leaves 3,408 MiB. On the cycling question the latter recorded 10,367 cache misses including prefill and fell to 15.92 tokens/s. Fewer copies on the first layers can cost more evictions elsewhere.
- **Native execution.** Native alone was close to standard. The first native run and the held-out native run had a smaller active cache. Combining native execution with three mapped layers gave the highest aggregate 4-bit result on each short set. Keep the environment loaded to amortize startup. The median of the three combined load times was 643 ms, against 261 ms for standard.
- **Why speed changes.** In the second topic set the combined worker read 198 MiB during the translation and 2,246 MiB during the sales query. They reached 35.58 and 17.20 tokens/s respectively. Across the 36 combined short responses, mean token gap correlated with process read bytes (Pearson r = 0.94) and time in row-loading calls (r = 0.98). Reads include OS effects and the loader can overlap GPU work. Correlation cannot assign all the delay to storage. The sales query alone would need to save about 917 ms across its 31 intervals to meet the goal.

On the longer replies throughput rose only 1.0%. The median p95 gap was slightly longer with the combined mode. Standard MLX remains the default. Anyone trying the combined path should measure both the prompt and decode phases.

### Immediate repeats

The [paired cache diagnostic](examples/results/storage-warm-m5.csv) uses the combined path and a separate worker for each set of 12 inputs. Each input occurs twice in succession with fresh attention state. The original set used 5,120 MiB and the second set used 6,000 MiB under the same adaptive ceiling. The 48 token sequences matched their original reference. An upload and verification of release files overlapped part of this diagnostic.

| Request | Count | Decode tokens/s | Range | ≥35 | Median process reads during decode | Median gather time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Changed or first | 24 | 25.00 | 16.68–33.15 | 0 | 746 MiB | 381 ms |
| Immediate repeat | 24 | 33.66 | 19.83–39.89 | 13 | 23 MiB | 100 ms |

The same prompt can still miss the expert cache even when macOS has most of the source data in memory. On the cycling question the repeat read about 5 MiB from storage, yet recorded 11,281 pool misses including prefill. The row loader took 732 ms during decode. OS file reuse helps, but copying and scheduling still cost time. These repeats are excluded from the changing-prompt tables.

### Follow-up cache experiment

The [separate pilot](examples/results/storage-floor-m5.csv) tested why the cycling question kept reloading rows. The 5,120 MiB budget left 1,638 streamed slots after mapping three layers. The standard policy could protect 1,392 of those slots. The remaining 246 slots are fewer than the 360 selections made by 45 streamed layers per token. A sequence of misses can therefore evict recently loaded rows before the next token gets a chance to reuse them.

The pilot capped the protected segment at `min(previous_limit, slots - round_size)` when `slots > round_size` at pool creation. This left at least 360 slots for new entries. The pilot ran first, followed by the unmodified combined path. Both runs used the original 12 inputs in order, repeated each one immediately, and kept the same 5,120 MiB ceiling and active size. All 48 digests matched their references.

| First or changed inputs | Pool misses | Aggregate tokens/s | Slowest reply | Cycling question | Cycling misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard split | 47,143 | 25.27 | 16.67 | 16.67 | 11,281 |
| Reserve one round | 38,679 | 25.27 | 19.53 | 26.14 | 3,322 |

On the immediate repeat of the cycling question, speed rose from 19.80 to 36.92 tokens/s. Across all repeated prompts the rates were 33.23 and 34.53. The policy helped this specific pattern, but did not improve aggregate throughput on changing topics. This experiment is outside the 0.19.0 runtime.

### Different outputs at lower precision

[Free generation](examples/results/storage-mixed-m5.csv) used the same prompts, 32-token limits, [calibration counts](examples/results/storage-calibration-m5.json) and memory ceiling. A 3-bit run preceded the 2-bit run in each set. These measurements describe the cost of generating **different answers**. The mixed files are additional storage. Each load rereads the source and converted data for validation.

| Inputs and mode | Replies | Decode tokens/s | Range | ≥35 | P95 gap (ms) | First token (ms) | With prompt (tokens/s) | Active MiB | Low-bit routes | Exact replies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original 32, 3-bit cold | 12 | 23.92 | 17.54–28.13 | 0 | 54.18 | 541 | 17.21 | 5120 | 51.0% | 0 |
| Original 32, 2-bit cold | 12 | 27.48 | 21.33–31.79 | 0 | 43.77 | 262 | 21.64 | 5632 | 50.3% | 0 |
| Held-out 32, 3-bit cold | 12 | 23.69 | 18.57–29.98 | 0 | 53.67 | 517 | 16.33 | 5120 | 51.0% | 1 |
| Held-out 32, 2-bit cold | 12 | 27.79 | 20.06–31.72 | 0 | 42.96 | 287 | 21.24 | 5632 | 50.7% | 1 |

Each mixed variant matched just one of 24 complete 4-bit outputs. The less frequent 96 experts per layer still handled about half the routed positions. Median process reads during decode were 647 MiB at 3 bits and 209 MiB at 2 bits. Median model load took 11.35 and 9.92 seconds respectively. The two variants had different active budgets and traversed different token sequences.

[Teacher-forced predictions](examples/results/storage-quality-m5.csv) separate next-token changes from the effects of earlier choices. The first 16 predictions on each of 24 continuations give 384 observations. A separate set of six short English texts contributes 96 target positions. NLL and KL are in nats per token. The KL direction is original to candidate.

| Cold precision | Same greedy token | Original token in top 5 | Continuation KL | Corpus top-1 correct | Corpus NLL change | Corpus KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4-bit reference | 384/384 | 384/384 | 0 | 38/96 | 0 | 0 |
| 3-bit | 342/384 (89.1%) | 381/384 | 0.111 | 36/96 | +0.022 | 0.064 |
| 2-bit | 318/384 (82.8%) | 376/384 | 0.200 | 41/96 | −0.050 | 0.170 |

The 2-bit variant scored three more correct tokens on this tiny corpus while diverging more from the original distribution. This sample offers no reliable ranking of general quality. A first quality run used a separate macOS 27 MLX build and is excluded here. The reported checks were regenerated using the same wheels as the performance tests.

## Try a mode

Install the [matching Ramo SDK with MLX](MODELS.md#set-up-one-backend). Sparkle updates the app only. In the Mac model window select a trusted local MLX environment and checkpoint. Enable expert streaming and the global cache, set a budget and approve CPU and GPU use. Choose a decoding mode before loading. Unload the worker to change modes.

| Mac control | CLI flag for generate or serve | LocalModel option | Requirements |
| --- | --- | --- | --- |
| Standard MLX | Omit the mode flag | Omit the mode argument | Default |
| Mapped Metal | `--mapped-layers 3` | `mapped_layers=3` | 1–47 layers, 324 MiB each plus at least 32 MiB for the other layers |
| Native Metal | `--native-metal` | `native_metal=True` | Build the extension once in the chosen environment |
| Mixed precision | `--mixed-experts cold.ramo` | `mixed_experts="cold.ramo"` | Matching local file and at least 324 MiB. Answers can change |

The CLI and SDK allow mapped layers and native execution together. Use a single choice in the Mac menu. These modes are separate from adaptive decoding and the earlier experimental kernels. Adaptive **cache sizing** and asynchronous reads remain available. A cache budget covers expert data only. Leave memory for macOS, other applications, attention, temporary results and file pages. If the active budget drops below a mode's minimum, the operation stops. No peer receives weights, prompts or executable code.

### Read-only mapped layers

Ramo gives MLX a view of each of the first N layers' nine original expert arrays. It requires a read-only source, a DLPack import with copying disabled and a shared address range. There is no host-side gather into a new table for those layers. The check covers the import into MLX. The GPU driver and macOS can still move or fault pages. Mapping more layers also leaves fewer slots for the rest of the model.

The cache charges the full mapped size regardless of physical residency. Each mapped selection counts as a logical hit, including repeat IDs in the prompt. A streamed layer counts unique expert IDs per pass. Compare `mapped_routes` and actual process reads alongside the hit count.

### Build Native Metal

Use Apple Command Line Tools and a standard arm64 CPython 3.13 environment with the installed wheel and MLX 0.33.0. The optional module is built from the C++ source in the wheel. The compiler runs only on explicit request. Repeat the build after changing the SDK or MLX.

```sh
ramo-mlx/bin/python -m pip install nanobind==3.1.0
ramo-mlx/bin/python -I -B -m ramo._native build
ramo-mlx/bin/python -I -B sdk/tests/test_native_mlx.py
```

The extension validates and borrows file and table buffers. It copies missing rows while the Python interpreter lock is released. For one BF16 position it dispatches the gate, up, SwiGLU and down operations through MLX on Metal, with one to eight selected slots. Python retains routing, eviction, request scheduling and prefill. The app does not download or compile code. An absent or incompatible extension stops the native run.

### Prepare mixed weights

From the repository root set `MODEL_DIR` to the trusted checkpoint. Use new file names. Allow about 8.86 GiB for the 3-bit file or 6.33 GiB for the 2-bit file at this setting, in addition to the original model. The conversion reads all original shards and does not modify them.

```sh
ramo-mlx/bin/python examples/calibrate_experts.py --cpu --gpu --model "$MODEL_DIR" \
  --cache-mib 6000 --output counts.json
ramo-mlx/bin/python examples/prepare_mixed.py --cpu --gpu --model "$MODEL_DIR" \
  --calibration counts.json --hot 32 --bits 3 --output cold.ramo
```

Calibration counts single-position expert selections on 12 separate public prompts with a 32-token limit. Each of the 48 layers retains its 32 most frequent experts at the original 4 bits. The other 96 experts per layer are dequantized and requantized in groups of 64. Use `--bits 2` with a different output file for the second variant. No expert is removed. Frequency is a proxy for reuse, with no guarantee that a rare expert is unimportant.

The loader checks the source fingerprint, geometry, expert IDs, payload length and checksum. Use only locally prepared, trusted files. Keep originals and sidecars unchanged while loaded. Validation reads the files on startup. A checksum cannot establish who supplied them.

Each precision has its own eviction queue within one budget. Ramo aims to give the frequent group 55% of the pool, limits it to its working set and reserves room for a full layer of each group. It restores the original routing order before combining expert outputs. `low_routes / mixed_routes` is the fraction of all routed positions evaluated below 4 bits, including prefill.

## Reproduce the measurements

Match both wheel builds as well as library versions. On this M5, macOS 15 and macOS 27 arm64 wheels with identical MLX version numbers gave different greedy output hashes for 9 of the first 12 prompts. The comparison uses the [macOS 15 wheels](MODELS.md#move-consecutive-layers-together) of MLX and MLX Metal 0.33.0, MLX-LM 0.32.2 and Python 3.13. Install them before building the extension. The initial calibration was separate and used the macOS 27 wheels. Retain the same calibration counts when comparing variants.

Use a budget appropriate for the host. The following commands use a 6,000 MiB ceiling on a 24 GiB machine. Each command starts a new worker. The worker resets attention while retaining expert storage between prompts. The schedule includes the first request. The system file cache is left alone.

```sh
measure_experts() {
  ramo-mlx/bin/python -I -B examples/expert_stability.py --cpu --gpu \
    --model "$MODEL_DIR" --policy adaptive_async-6000 --decode-counters \
    --changes --tokens 32 "$@"
}
measure_experts > standard.csv
measure_experts --mapped-layers 3 > mapped.csv
measure_experts --native-metal > native.csv
measure_experts --mapped-layers 3 --native-metal > combined.csv
measure_experts --mixed-experts cold.ramo > mixed.csv
python3 examples/compare_stability.py standard.csv mapped.csv native.csv combined.csv > exact.csv
python3 examples/compare_stability.py --mark-mismatches standard.csv mixed.csv > fidelity.csv
```

Change `--changes` to `--held-out` for the second set of 12 inputs. Keep `--changes` and set `--tokens 128` for longer responses. Compare one schedule at a time. The merger checks token counts, ID digests and pressure at the request boundaries. Rows with `comparable=0` have different outputs. Exclude these from equivalent-output comparisons.

### Check prediction quality

Use the same environment for both commands. The private reference contains model logits. Keep it local, use a new file for each suite and delete it after comparisons. Repeat both commands with `--held-out` for the second set.

```sh
ramo-mlx/bin/python examples/precision_quality.py --cpu --gpu --model "$MODEL_DIR" \
  --tokens 16 --reference original.ref
ramo-mlx/bin/python examples/precision_quality.py --cpu --gpu --model "$MODEL_DIR" \
  --tokens 16 --compare original.ref --mixed cold.ramo > quality.csv
```

The reference checks the SDK, MLX and Metal wheel tags, MLX-LM version, model shards, configuration, tokenizer, prompts, token limit and cache ceiling. For each prompt both models see the original model's preceding tokens. Agreement measures next-token fidelity under identical context. Separately, six short English passages supply held-back target tokens independent of both models. Each row gives counts and per-token means. Weight means by the number of predictions. Positive NLL deltas indicate less probability on the target. KL measures the change in the full next-token distribution. These small samples cannot establish general task accuracy.
