# Streaming policy and contiguous experts

These local options target stalls when a new prompt selects different experts. They preserve the original [Qwen3-30B-A3B 4-bit weights](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit/tree/d388dead1515f5e085ef7a0431dd8fadf0886c57). The target is **at least 35 decode tokens/s on every changed prompt** with the same greedy tokens as Standard MLX. At that rate the average time between two consecutive output tokens must stay within 28.57 ms for each reply.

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
