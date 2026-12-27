# Optional Inferrax Qwen3 MoE layer experiment

Run one Qwen3-30B-A3B MoE block on an Apple silicon Mac. The executable accepts a normalized hidden vector for a selected layer and returns routing information, cache counters and optionally the weighted output. It has no network interface, peer permissions or integration with Ramo's desktop workers. The root Cargo project remains independent.

This experiment uses the public `Checkpoint::linear` and `Checkpoint::expert` APIs from [Inferrax v0.1.1](https://github.com/erfanzar/inferrax/tree/122c14fdf2414d1f97b5277ca21e477320c1ff1d). Metal computes the router logits and the gate, up and down projections for eight selected experts. Rust ranks logits on the CPU, breaks ties by ascending ID, applies a stable softmax over the top eight and performs SiLU, multiplication and ordered reduction in FP32. An optional fixed route replaces the chosen IDs and scores while preserving the independent router check.

The upstream decoder at this revision does not support the classic `qwen3_moe` model type. The standalone layer excludes attention, residual addition, KV state and generation. It makes 25 separate projection calls per input. The public projection interface synchronizes repeatedly with the CPU. No fused-kernel performance, decoder parity or multi-machine speedup follows from these checks.

## Build and unit tests

Start in this folder with the Xcode tools, Git, Python 3 and a Rust toolchain supporting edition 2024. The tested toolchain was Rust 1.101.0. Use a dedicated checkout and build directory outside the Ramo repository. The following preparation downloads only the pinned project and its locked Cargo dependencies. Skip it if those are already local.

```bash
export BUILD_DIR="$(mktemp -d)"
export INFERRAX_SOURCE="$BUILD_DIR/inferrax"
git clone --no-checkout https://github.com/erfanzar/inferrax.git "$INFERRAX_SOURCE"
git -C "$INFERRAX_SOURCE" checkout --detach 122c14fdf2414d1f97b5277ca21e477320c1ff1d
cargo fetch --manifest-path "$INFERRAX_SOURCE/Cargo.toml" --locked
```

Set `BUILD_DIR` and `INFERRAX_SOURCE` to absolute paths if using an existing checkout. Build offline and run five tests for permissions, bounds, framing, routing and numeric checks.

```bash
export CARGO_TARGET_DIR="$BUILD_DIR/target"
bash build.sh "$INFERRAX_SOURCE" "$BUILD_DIR"
```

The script verifies the Git revision and a clean source tree, builds the upstream library using its own lockfile and links the prototype and its tests against those exact artifacts. Use a trusted build directory. Keep generated binaries and Cargo diagnostics outside the repository. No model is needed for these unit tests.

## Permissions and input

Use a trusted, complete, immutable local [MLX Qwen3-30B-A3B 4-bit checkpoint](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit/tree/d388dead1515f5e085ef7a0431dd8fadf0886c57). Set `MODEL_DIR` to its directory. The prototype checks the MLX affine group size of 64, model dimensions and selected layer's packed U32 weights and BF16 scales and biases. It does not authenticate the provenance of the checkpoint.

Every invocation needs explicit model, CPU and GPU consent. **Only pass `--immutable` if no process can modify, replace or truncate the mapped shards while the program runs.** This is the caller's safety guarantee for the upstream memory-mapping API. Read-only mapping does not freeze files. The process maps all shards but reads the router and requested expert projections on demand. The cache budget covers retained expert projection payloads only. Mapped pages, Metal allocations, model metadata, OS cache and process overhead can consume additional memory.

The following minimal example supplies a zero vector to check the interface. Use real post-attention normalized activations for meaningful results.

```bash
python3 -c 'import json; print(json.dumps({"hidden": [0.0] * 2048}))' |
  "$BUILD_DIR/ramo-inferrax" --model "$MODEL_DIR" --immutable \
    --allow-model --allow-cpu --allow-gpu --layer 0 --cache-mib 64 --repeat 2
```

Each input line is a JSON object of at most 128 KiB including its newline. The model path, permissions, cache budget and selected layer are fixed at process startup. Keep inputs and results private. Hidden states, expert choices, weights and outputs can reveal information about a prompt.

| Input | Meaning |
| --- | --- |
| `hidden` | Required array of 2,048 finite numbers, one normalized hidden state |
| `route` | Optional object containing `ids` and `weights`. Use eight distinct IDs from 0 to 127 and eight scores in [0, 1] with sum within 0.01 of 1 for BF16 rounding. Scores and slot order are used as supplied. |
| `reference` | Optional object containing eight distinct `ids` and a finite, nonzero 2,048-element `output` vector. Used only for diagnostics. |

`--layer` selects 0–47, default 0. `--cache-mib` selects 1–256 MiB, default 64. `--repeat` selects 1–16 passes per input, default 1. The process reuses its cache across rows. Every successful pass emits one JSON line with zero-based row and pass numbers, the independent `router`, the `used` route, per-pass cache and Metal wait counters, and `elapsed_ms` measured around the layer evaluation. This excludes input parsing, checkpoint opening, reference comparison and serialization. Initial evaluation may include Metal setup. Only `--emit-output` adds the full `output` vector.

A supplied reference adds top-eight set overlap, cosine similarity, relative L2 error, maximum absolute error and the number of exactly equal elements. Cosine is null for a zero result. The executable reports discrepancies and exits on changed repeat results or invalid data. The separate verification script enforces the numerical tolerances below.

## Verify against MLX

Use a Python 3.13 environment with MLX 0.33.0, MLX-LM 0.32.2, tokenizers 0.23.3 and NumPy 2.5.5. Set `MLX_PYTHON` to that interpreter. The tested MLX Metal package targeted macOS 15. With the local environment and checkpoint ready, these checks require no network access.

```bash
for mib in 64 8; do
  EMLX_METAL_VERSION=4.1 "$MLX_PYTHON" -B -I verify.py \
    --binary "$BUILD_DIR/ramo-inferrax" --model "$MODEL_DIR" \
    --immutable --allow-model --allow-cpu --allow-gpu --cache-mib "$mib" \
    > "$BUILD_DIR/result-$mib.json" || exit 1
done
```

The script loads MLX weights lazily, retains embeddings and the first layer, and evaluates the last prompt position after attention and normalization. It sends two local prompt fixtures through a private pipe, each with independent routing and then fixed MLX routing. It repeats each evaluation once and checks the returned vectors, routing sets and cache counters. Reports omit hidden states, output vectors and routes. The smoke-test limits require all eight IDs to match, cosine similarity at least 0.9999 and relative L2 error at most 0.01. These limits apply only to these examples.

### Observed on an Apple M5

Both cache budgets passed with identical numerical metrics on the tested first layer. All eight IDs matched for both prompts. The repeated Rust evaluations matched exactly. No output element equaled the corresponding MLX reference exactly in these four comparisons.

| Prompt | Routing | Cosine | Relative L2 | Maximum absolute error |
| --- | --- | ---: | ---: | ---: |
| The capital of Italy is | Rust | 0.99999520 | 0.003477 | 0.001984 |
| The capital of Italy is | Fixed MLX | 0.99999570 | 0.003495 | 0.002333 |
| The largest planet in the Solar System is | Rust | 0.99999461 | 0.003857 | 0.001441 |
| The largest planet in the Solar System is | Fixed MLX | 0.99999505 | 0.003219 | 0.001742 |

Each budget started with an empty expert cache. Across eight evaluations, each used 25 Metal waits per evaluation and 24 expert projection accesses per evaluation. Each projection record occupies 884,736 bytes. With 64 MiB all immediate repeats hit 24 times and read zero additional expert bytes. With 8 MiB only nine records fit. The following counters describe the upstream cache and logical file reads. They cannot establish physical SSD traffic or peak process memory.

| Cache MiB | Hits | Misses | Evictions | Bytes read | Final resident bytes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 162 | 30 | 0 | 26,542,080 | 26,542,080 |
| 8 | 28 | 164 | 155 | 145,096,704 | 7,962,624 |

## Source and licenses

The new adapter is covered by the [Ramo MIT license](../../LICENSE). This directory includes no third-party source, binaries, model files or captured activations. Inferrax is built separately and linked into the local executable. Its [MIT notice](https://github.com/erfanzar/inferrax/blob/122c14fdf2414d1f97b5277ca21e477320c1ff1d/LICENSE) and those of linked dependencies apply to any redistribution of the resulting binary. Review the upstream lockfile and dependency licenses before distributing it. The optional MLX reference environment and local checkpoint remain subject to their own licenses.
