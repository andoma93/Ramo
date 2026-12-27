# Local expert storage and execution

These experiments use the full [4-bit Qwen3-30B-A3B checkpoint](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit/tree/d388dead1515f5e085ef7a0431dd8fadf0886c57) on one Apple silicon Mac. The target is **at least 35 decode tokens/s for every new prompt** with the same greedy tokens as Standard MLX. That gives each response a mean inter-token budget of 28.57 ms. A warm repeat or an aggregate above 35 would be insufficient.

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
