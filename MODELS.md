# Local models and peer expert storage

Use **Settings → Advanced → Local model…** to run a trusted checkpoint on one Mac. The setup below applies to this window and to Python SDK experiments. For built-in generation on a Mac or with a second computer, start in [Cluster models](CLUSTER_MODELS.md).

The Python client can delegate storage, one expert bank or up to four complete Qwen3 decoder layers. The provider only needs the Ramo app. Peer computation uses the bundled MLX runtime on Apple silicon with macOS 15 or later. For these SDK experiments the requester runs sampling. The connection is direct, with no central scheduler or relay.

## Set up one backend

Use Python 3.13 and a trusted local checkpoint. From the repository root, build the matching SDK wheel. The first install needs internet access for Python packages. Generation uses the files you select and works offline.

```sh
python3.13 -m pip wheel --no-deps --wheel-dir dist ./sdk
```

Copy the resulting `ramo_sdk-0.39.0-py3-none-any.whl` from `dist` into a working directory outside the repository. Open a terminal there and choose one backend.

**Apple silicon with Metal** supports local MLX Qwen3, Qwen3 MoE and Llama folders with `config.json`, `tokenizer.json` and `model*.safetensors`. Use an existing checkpoint with a built-in architecture. Custom Python model files are disabled.

```sh
python3.13 -m venv ramo-mlx
ramo-mlx/bin/python -m pip install './ramo_sdk-0.39.0-py3-none-any.whl[mlx]'
```

**llama.cpp** accepts a single GGUF v2 or v3 file. CPU execution is the default. [Optional GPU offload](RESOURCES.md#use-a-compatible-gpu) needs a compatible runtime. A source build needs a C++ compiler and CMake. The following example is for macOS.

```sh
python3.13 -m venv ramo-llama
export CMAKE_ARGS="-DGGML_METAL=OFF -DGGML_ACCELERATE=ON -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF"
ramo-llama/bin/python -m pip install './ramo_sdk-0.39.0-py3-none-any.whl[llama]'
```

A virtual environment runs code with your account's privileges. Use only a trusted environment and trusted checkpoints on a local disk. The local generation worker runs with the same OS privileges. These setup instructions apply only to the Mac running the model. Choose a model that leaves room for macOS, the KV cache and working buffers. Keep weights and environments outside the repository. Close the model before removing its environment.

## Use the Mac window

1. Install the [Mac app](README.md#mac-app) and finish any active sessions. Select **Settings → Advanced → Local model…**. You can run this offline with all networks deselected.
2. Choose your local MLX folder or GGUF file under **Model**. Choose the environment folder created above under **Python**.
3. Enter a completion prompt such as `The capital of Italy is`. Approve the displayed resources and choose **Generate**. The output limit is adjustable from 1 to 128 tokens.
4. Open **Performance** to inspect timings and memory use. Choose **Stop** to interrupt a run. Each generation has a three-minute timeout.

### What Automatic chooses

| Selected model | Execution | Between prompts |
| --- | --- | --- |
| Qwen3 30B A3B 4-bit MLX | CPU and Metal with streamed experts, asynchronous reads and an adaptive cache | Reuse weights for up to two idle minutes with a fresh context each time |
| Dense Qwen3 or Llama MLX | CPU and Metal | Unload after each prompt |
| Single GGUF file | CPU | Unload after each prompt |

Ramo checks local metadata before approval. The worker verifies the actual model layout at load time. Qwen3 streaming requires affine 4-bit expert tensors with group size 64 and BF16 scales and biases. For an unfamiliar MoE layout the app asks you to review the settings before loading anything.

The automatic expert cache ceiling accounts for available memory and is capped at 6,000 MiB. With at least 5,120 MiB of cache capacity and the optional [Native Metal extension](STORAGE.md#build-native-metal) installed, Ramo requests three mapped layers and four parallel readers. It enables the fixed decode reserve below 6,000 MiB for this configuration. The SDK checks extension compatibility before use. Without that build or with less room, Ramo uses standard MLX with adaptive streaming. The app never builds the extension or selects mixed precision or an extra expert file automatically.

To adjust the settings yourself, open **Advanced** and turn off **Choose performance settings automatically**. This reveals manual MLX streaming and cache controls or the optional GGUF Metal switch. GGUF GPU offload requires a compatible build. Changing performance settings requires fresh approval. Python and CLI defaults are unchanged.

The window sends bounded requests to the selected Python environment through private pipes. Only the SDK can request storage for experts. A separate approved Qwen3 grant can invoke the fixed MLX expert worker on the provider. The existing remote CPU benchmark still uses its own synthetic Mini MoE model.

### Keep the model loaded

Automatic enables this for the supported 4-bit Qwen3 MoE profile. In manual mode, enable **Stream Qwen3 MoE experts from disk**, **Use a global expert cache** and **Keep model loaded between prompts** before approving CPU and Metal access. Consent lasts for this local session. Change the prompt and token limit between requests. The environment, model, backend, resource selection and cache options stay fixed. Only the weights and cache bookkeeping are reused. The next request begins with an empty attention cache.

Choose **Unload** to release the worker. Leaving the sheet, stopping generation, losing the worker, a safety reset, memory pressure or two idle minutes also ends the session. A new session requires a fresh approval. The Python side has an independent 150-second idle cutoff. A session adds no network listener, peer grant or saved trust. Hits, misses and overlaps describe the current request. The peak covers the whole session.

### Adapt the cache to available memory

In manual mode enable **Adaptive cache** to use the MiB entry as a ceiling. Updating Ramo leaves your selected Python installation untouched. Install the matching SDK wheel for these controls.

Ramo estimates available memory as free pages plus the smaller of inactive and file-backed pages. The pool is limited to the lower of the selected ceiling and one quarter of physical RAM. The estimate leaves at least 2 GiB or one eighth of RAM for the host, whichever is larger, and another 1 GiB at startup. Other weights, file mappings, KV and temporary buffers can exceed these allowances. macOS does not reserve this memory for Ramo.

Between requests, the worker credits the existing cache payload, reduces its budget if headroom has fallen and requires two consecutive readings with room for growth and actual capacity evictions before increasing it. Growth needs at least 512 MiB or 20% of the current budget, whichever is larger. Resizing releases the previous tables first and starts a cold pool. Lifetime counters survive. The worker rejects unknown or high memory pressure and stops if even 32 MiB cannot be admitted.

## Share a local expert cache across layers

Use the Mac controls above or the following command with the SDK installed. Keep the checkpoint on a trusted local volume and leave its files unchanged for the entire session. The pool is private to one worker. Multiple generations in a retained session, on an open SDK model, CLI repetitions and requests to one local API server reuse expert weights. Each generation starts with its own attention cache.

```sh
ramo-mlx/bin/python -m ramo generate --backend mlx --model "$MODEL_DIR" \
  --cpu --gpu --stream-experts --expert-cache-mib 1024 --max-tokens 8 --repetitions 2
```

An integer budget of 32–65536 MiB replaces the fixed resident bank count. Zero or omission uses ordinary streaming. Leave room for non-expert weights, mapped pages, attention and temporary GPU buffers. A budget limits expert payloads only. Start small and watch memory pressure. Avoid combining this option with `--resident-layers`, peer storage, remote execution or automatic stage placement. These combinations are rejected before sharing.

Ramo assigns slots by layer and expert ID. All layers share nine quantized tables through DLPack in Apple unified memory. Metal indexes the tables directly. A second use promotes an entry into a protected queue occupying at most three quarters of the slots. An adaptive pool that fits at least four complete single-token passes can protect up to 85% of slots to retain reused rows across a change of topic. Least recently used unprotected entries leave first. A selection larger than the pool takes the existing mapped path without evicting cached rows. A prior Metal result must finish before the next selection can overwrite its slots.

To try asynchronous reads, add `--async-experts` or select **Load experts asynchronously** on the Mac. For a single token with a mix of hits and misses, one background reader loads missing weights into different slots while the model thread submits hits to Metal. The model restores the original routing order before reduction. All-hit, all-miss and multi-token batches run together. The `overlap_batches` count measures mixed submissions. Hardware overlap and physical SSD reads require separate profiling. The `hits` and `misses` counters count unique expert IDs per layer invocation, including prefill and any lookahead. `peak_bytes` in the cache report measures the highest occupied or reserved payload. The pool can allocate its full capacity at startup.

If one token needs more experts than the pool can hold, Ramo remembers the last selection of IDs per layer. When an evicted ID recurs immediately on the next cached visit, the reader still reloads it and records a miss, then promotes it. This avoids cycling every slot before reuse in some small pools. With Qwen3-30B-A3B the 512 MiB Mac starting value fits 202 experts and a single token touches 384. A local eight-token check recorded 644 hits after this change and zero before. At 32 MiB there were still zero hits on this prompt. Increase the budget only if the Mac has room.

### Try experimental Metal decode

With the global cache enabled, choose **Experimental Metal decode** before starting a local session. Use the matching SDK and a 4-bit Qwen3-30B-A3B checkpoint. Keep the model loaded to reuse its expert pool across prompts. Only the weights and cache bookkeeping persist. A new request clears predictions, routing streaks and attention history.

```sh
ramo-mlx/bin/python -m ramo generate --backend mlx --model "$MODEL_DIR" \
  --cpu --gpu --stream-experts --expert-cache-mib 6000 \
  --adaptive-cache --async-experts --experimental-metal --max-tokens 32
```

Choose a lower ceiling if needed. This mode is local only. It can be slower on some inputs. Repeat the command without `--experimental-metal` to compare. See the [experiment and reproduction steps](METAL.md).

### Try adaptive Metal decode

In the Mac global expert cache controls, choose **Adaptive Metal decode**. For Python, pass `adaptive_metal=True` when creating `LocalModel`. On the command line, replace `--experimental-metal` above with `--adaptive-metal` in `generate` or `serve`. Both modes are local only and require the matching SDK. Choose one at startup. Unload the worker to change it.

Adaptive Metal uses the same checkpoint to verify short proposals, adjusts expert retention at prompt boundaries and measures recent decoding cost when choosing a path. No second model is required. The separate **Adaptive cache** option manages the memory budget. See the [verification and measurement guide](ADAPTIVE.md).

### Try mapped, native or mixed experts

The local expert cache menu also offers **Mapped Metal**, **Native Metal** and **Mixed precision** for streamed 4-bit Qwen3-30B-A3B. Start with **Standard MLX**. Mapped layers use the same weights. Native Metal needs a separate build in your Python environment. Mixed precision requires a trusted local file created for that exact checkpoint and can change the answer. Follow the [setup, memory limits and quality checks](STORAGE.md).

### Protect the cache and try packed expert rows

See the [dynamic reserve and direct group measurements](DECODE.md) before choosing a configuration. These options are experimental and only available in manual mode.

Select **Streamlined Metal** in the Mac global expert cache controls. **Decode reserve** starts at **Fixed** and **Protect cache during prefill** starts enabled. The equivalent CLI flags are `--reserve-round` and `--prefill-guard`. Choose **Dynamic** to reserve space only after repeated misses. Use `--dynamic-reserve` in place of `--reserve-round`, or pass `dynamic_reserve=True` to `LocalModel`. The two reserve modes are mutually exclusive.

To map the first eight experts per streamed layer, select a trusted [packed file](STREAMING.md#pack-the-original-rows) and set **Direct groups** to **1**. For `generate` or `serve`, use `--packed-experts experts.ramopack --direct-groups 1`. In Python pass `packed_experts="experts.ramopack", direct_groups=1`. You can map up to eight consecutive groups starting at the first expert. Each group costs 20.25 MiB per streamed layer. With no fully mapped layers, one group uses 972 MiB across 48 layers. Leave at least 32 MiB for the cache pool. Native Metal is optional. See the [streaming guide](STREAMING.md) for requirements, controls and benchmarks.

### Load several missing experts together

The [M5 read comparison](READS.md) uses the original 4-bit checkpoint and three mapped layers. In **Streamlined Metal**, click **Use M5 test settings** to select four readers, a 6,000 MiB adaptive cache and immediate overlap. Build the matching Native Metal extension first. The preset resets other streaming options and leaves the CPU and GPU approval to you.

Both CLI commands accept `--async-experts --native-metal --readers 4 --split-min 1` with local streamed caching. To submit one expert batch after all missing rows are ready, choose `--split-min 8`. Add `--cost-aware` to test retention by measured load cost. The Python names are `readers`, `split_min` and `cost_aware`.

With two or four readers, choose **Read policy** in the Mac app or pass `--read-policy rows`, `--read-policy projections` or `--read-policy adaptive`. In Python use `read_policy`. **Rows** is the default. **Projections** splits a single missing expert across readers. **Adaptive** reduces parallelism for small batches. Cache sizing is independent of this choice. The [latency and placement guide](LATENCY.md) covers profiling and the separate, opt-in two-Mac experiment.

With asynchronous Native Metal reads, **Skip repeat hints** filters advice to the file system for recently loaded experts. Its default is **Off**. Try `--hint-window 4096` or `hint_window=4096`. The available windows count loaded rows across layers. The worker always copies the original weights. See the [measurements and independent request pipeline](PARALLEL.md) before changing this setting.

### Measure decode stability

See the [M5 measurements](STABILITY.md) for the effect of prompt changes, cache capacity and disk reads on the time between tokens.

The global pool is opt-in for the SDK and CLI. Since 0.15.0 a cached request performs one single-token forward pass per requested output, stopping on EOS. The pinned MLX-LM generator can run an extra pass before returning a token. The cached path preserves its prefill chunking, final single-token input, log-probability normalization and greedy selection. The fixed-bank and peer paths still use the stock generator.

On Apple silicon with Darwin 27 or later, the cache requests the exact selected expert rows in groups of up to 64 ranges per file through `F_RDADVISEV`. The kernel can start multiple reads before the first copy blocks. The reader always copies the original mapped bytes. If file hints are unavailable or fail, regular paging continues. The **Load experts asynchronously** checkbox controls a different choice, splitting the mixed GPU batch between hits and misses. These hints work with either checkbox setting.

For several requests, [keep the model loaded](#keep-the-model-loaded), keep a single `LocalModel` open or [serve one model on loopback](sdk/API.md). Larger pools leave less space for file-backed pages. If the Mac reports memory pressure, stop and choose a smaller budget. For timing by layer, see the [CPU and Metal profiling guide](examples/PROFILING.md).

Run the [stability benchmark](examples/expert_stability.py) from a trusted source checkout on an Apple silicon Mac with the matching wheel installed. Set `MODEL_DIR` to the local Qwen3-30B-A3B 4-bit checkpoint. Choose a policy that fits. This example starts a separate worker for each policy.

```sh
for policy in fixed-10 sync-3240 async-3240; do
  ramo-mlx/bin/python -I -B examples/expert_stability.py \
    --model "$MODEL_DIR" --cpu --gpu --policy "$policy" \
    --tokens 32 --repeats 4 --long-tokens 512 > "$policy.csv" || break
done
```

For a control without read hints use `plain-3240` on 0.26.0. Other choices include `sync-2048` or `sync-5184` to vary capacity, and `resident` only if all weights fit with room for macOS, attention and scratch. Choose the budget explicitly. This benchmark uses internal MLX APIs to measure the worker itself. It checks memory pressure before each request. Monitor the Mac during loading and generation.

The schedule includes first use in a fresh worker, immediate repeats, changes of subject, returns after intervening prompts, code, narrative and a final longer prompt. It does not flush the OS file cache. Compare `token_sha256` at each prompt and output length across runs. A mismatch invalidates a timing comparison. The script stops if a repeated input changes its generated IDs within a worker.

Use the first CSV as a reference. Run this from the same directory as the benchmark command. The comparison rejects inconsistent schedules, pressure warnings at sample boundaries and different generated IDs. To inspect divergent outputs, add `--mark-mismatches` and omit rows with `comparable=0` from comparisons. When comparing two policies, keep the same matched steps on both sides. Use public file names as their stems become labels in the output.

```sh
python3 examples/compare_stability.py sync-3240.csv async-3240.csv fixed-10.csv > comparison.csv
```

Decode excludes time to first token. The 95th percentile uses nearest rank over consecutive token gaps. `late_gaps` counts gaps above 35.71 ms, the interval corresponding to 28 tokens/s. Generation time includes final synchronization. File reads are process counters reported by macOS, including read-ahead. They cannot identify physical NAND traffic. Gather time includes waiting for mapped data and copying it, and can overlap GPU work. The file-backed memory gauge covers the entire Mac. Missing values are left blank.

### Repeat the local comparison

Use a checkout of Ramo and the [MLX Qwen3-30B-A3B 4-bit checkpoint](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit/tree/d388dead1515f5e085ef7a0431dd8fadf0886c57). In this layout an expert occupies 2,654,208 bytes. Ten fixed banks of 128 experts use exactly 3,240 MiB. The dynamic policies use the same 1,280 slots across 48 layers. Run one command at a time from the repository root.

```sh
ramo-mlx/bin/python -I -B examples/expert_cache.py --model "$MODEL_DIR" --cpu --gpu
ramo-mlx/bin/python -I -B examples/expert_cache.py --model "$MODEL_DIR" --cpu --gpu --reverse
```

Each command rotates three execution orders. Each policy starts a fresh worker per rotation, warms it once and measures four eight-token completions. Three short public prompts cover new and repeated requests. The script compares every token ID against the first result for its prompt and stops on a mismatch. Results include prompt processing and final synchronization in elapsed time. Decode rate excludes the first token. The OS file cache remains active.

The [optional Rust and Metal prototype](backends/inferrax/README.md) separately evaluates a single feed-forward block with Inferrax primitives. It runs from source and cannot serve a model or a peer request.

### Results on one 24 GiB M5

The following measurements used 0.14.0. See the [stability trial](#measure-decode-stability) for the updated worker and the longer workload.

**A second series changed the conclusion.** On the [release wheel](VALIDATION.md#repeating-the-expert-cache-trial) asynchronous loading reached 12.33 tokens/s versus 12.27 with fixed banks. Synchronous loading reached 9.49. Median generation took longer in both pool modes. The following initial series shows how much the result varied.

The two rotations above used the full 48-layer model on one Mac with MLX 0.33.0 and MLX-LM 0.32.2. Each run checked 45 completions, including nine warm-ups. All eight token IDs matched for each prompt within each run. These are medians over the combined 24 measured requests per policy. The 3,240 MiB expert budget was identical for every row.

| Policy | Decode tokens/s | First token ms | Generation ms | MLX peak MiB |
| --- | ---: | ---: | ---: | ---: |
| Ten fixed banks | 16.17 | 533.5 | 972.7 | 4,183.1 |
| Shared pool | 27.23 | 226.9 | 511.0 | 4,092.3 |
| Shared pool with asynchronous reads | 28.13 | 245.9 | 498.4 | 4,092.4 |

The shared pool reduced median generation time by 47% with synchronous reads and 49% with asynchronous reads. Comparing the same prompt and position within each rotation, the respective policies finished sooner than fixed banks in 21 and 23 of 24 comparisons. All three measured new prompts and repeats with macOS file caching active. MLX peak excludes file mappings and other process memory. Load time is separate.

The order mattered. Median decode for fixed, synchronous and asynchronous modes was 15.36, 24.82 and 29.39 tokens/s in the first run and 16.86, 29.12 and 25.01 in the reverse run. The two pool modes traded places. Try synchronous loading first and measure both on the target workload. Each fresh pool recorded 13,863 hits, 10,159 misses, 8,879 evictions and zero bypasses across its five requests. Asynchronous mode submitted 1,985 mixed batches per worker.

This short test compares two alternatives to a ten-bank streaming baseline. Fully resident inference, long conversations, Infer Ring and multi-computer performance need their own measurements.

## Compare one layer with and without a peer

Use a trusted network and a model you have permission to share. A provider can inspect its stored weights and infer expert selection from the byte ranges and timing. Never send private weights to a device you do not trust. Ramo sends no prompt, generated text, tokenizer, path or executable to the provider. The operating system may swap pages.

1. On the lender, select a trusted network and check that at least 384 MiB is [available to share](RESOURCES.md#choose-a-limit). Keep the computer awake and unlocked. No Python installation is needed there.
2. On the requesting Mac, install the matching Ramo app under Applications. [Pair the provider and enable SDK & benchmarks](sdk/README.md#use-one-computer-identity). Keep Ramo open with that network selected. Set `MODEL_DIR` to the local Qwen3 MoE folder. Run the command below. For local generation only, omit `--expert-layer 0 --share-weights`.
3. Enter a prompt. After the local result, review the disclosure. Choose one trusted interface and provider. If prompted, compare the full fingerprints on both screens before confirming the request. The provider can choose **Allow once** for **SDK application data**. To use a one-time caller instead of the computer identity, put `--temporary` before `generate`.
4. The SDK repeats the same generation, compares every output ID and checks that used storage returns to zero. A mismatch fails the comparison. A disconnect, timeout, invalid record or revocation terminates the operation. No automatic retry sends data to another provider.

```sh
ramo-mlx/bin/python -m ramo generate --backend mlx --model "$MODEL_DIR" \
  --cpu --gpu --stream-experts --max-tokens 8 --expert-layer 0 --share-weights
```

The layer number is zero-based. Choose a resident expert layer. A single bank must fit in one grant. Each of up to 256 experts may occupy up to 16 MiB. The client packs the three projections and their quantization parameters without changing precision. It stores one SHA-256 digest per expert locally. Before using any returned record it checks the exact length and digest. During a forward pass the client reads each distinct routed expert once, preserving the original router slot order. By default the requester reads these records again on each pass.

The bank starts on the requester. The experiment measures steady-state placement after uploading it. It cannot yet admit a model solely because another computer has more free memory. MLX-LM may evaluate one extra token ahead, so traffic includes that work. See the [API](sdk/README.md#generate-locally) for token-ID inputs and direct lease control.

### Cache and predictive reads

To try the same generation several times on one storage grant, add `--cache-mib 192 --repetitions 6`. The first run populates the cache. Use `--resident-layers 10` together with `--stream-experts` to keep the first 10 banks resident before moving layer zero. This option leaves the other 38 layers in a 48-layer model backed by local files. All layers still participate.

The 0–512 MiB cache budget covers retained expert bytes. Staging, Python objects, the predictor table and MLX buffers use additional memory. The cache ages demand counts and uses least recent demand to break ties. It checks the grant even for hits. Calling `storage.configure(cache_mib=64, prefetch=2)` inside a storage context drops the old cache and history without uploading the bank again. Cache counters restart while transfer counters remain cumulative.

Add `--prefetch 2` to try up to two speculative reads per step. The SDK learns from previous active sets, never changing which experts the model selects. It requires three observations per contributing source and at least 75% pooled support. It avoids evicting reused or currently active records and pauses for eight steps after a wrong prediction. Outstanding or wasted speculative reads cannot exceed one per eight demand misses. They can still increase wait time. Inspect `prefetched` and `useful` together with total transfer time. Both cache and prediction default to off.

### Compute one bank on a peer

1. Install matching Ramo 0.39.0 builds on both Apple silicon Macs. Only the requester needs the MLX environment above and a checkpoint. On the provider running macOS 15 or later, choose the trusted network and check for at least 384 MiB of sharing capacity. No setup outside Ramo is needed.
2. On the requester, [enable integrated SDK access](sdk/README.md#use-one-computer-identity) for the paired provider. Keep Ramo open and browsing the chosen network. Run the command below and enter a public test prompt. Review the local result and disclosures for weights, activations and computation. Choose the provider and compare the full fingerprints if prompted.
3. The provider can automatically approve requests from a trusted computer. If prompted, check the identity and limits, allow the model, CPU and Metal, and choose **Allow once** for a single session. Use **Revoke** to end the grant early.

```sh
ramo-mlx/bin/python -m ramo generate --backend mlx --model "$MODEL_DIR" \
  --cpu --gpu --stream-experts --resident-layers 10 --max-tokens 8 \
  --expert-layer 0 --share-weights --remote-compute --share-activations --repetitions 3
```

The requester sends a bank of affine 4-bit MLX projections once, then BF16 activations, selected expert IDs and normalized routing weights for up to 32 rows per call. The provider returns a weighted BF16 result. For Qwen3-30B-A3B this means 324 MiB once, then 4,120 bytes out and 4,096 bytes back per row, excluding framing and TLS. The only other supported layout is the tiny test fixture. Cache options apply to storage only.

**Trust both computers.** Activations can expose prompt details. A provider can inspect weights and inputs and could return plausible but incorrect answers. The client checks dimensions and finite values and compares greedy IDs in the CLI experiment. Such checks cannot certify arbitrary computations. The grant counts the logical bank size. Keep extra memory free for Metal and temporary buffers. Ramo launches a fixed [native helper](macOS/ExpertWorker/main.cpp) in the macOS App Sandbox with no network or user-file access entitlements. Only the agent communicates with the peer. The helper accepts fixed binary operations on private pipes and keeps tensors in process memory. Ending the session stops the helper. The OS may swap pages or cache shaders. Ramo never accepts executable code from peers. Old Qwen permissions for the Python worker require new approval.

### Alternate local and delegated runs

Use the same provider setup and permissions as above. Set `RAMO_AGENT` to the matching local agent executable and `LINK_ID` to a selected interface ID from `ramo --persistent info`. The provider needs at least 384 MiB of headroom plus space for MLX. Only the requester needs a local MLX environment. This example runs eight tokens on both a repeated and a held-out public input.

```sh
ramo-mlx/bin/python -m ramo.expert_trial --agent "$RAMO_AGENT" --link "$LINK_ID" \
  --model "$MODEL_DIR" --resident-layers 10 --layer 0 --max-tokens 8 \
  --cpu --gpu --share-weights --share-activations --repetitions 10
```

The trial requests no time limit by default. It reuses the requester's desktop identity. If the provider already trusts that computer and keeps the network selected, the next request can proceed without another approval. Choose `--temporary` for a one-time identity or `--timed` to limit the session to 600 seconds. Allow this request only on a trusted network. Optionally add `--report trial.json` to create a new local file without prompts, identities or network addresses. Use a fresh file for each interface. The report includes both per-run and median values. Keep trial files outside the source tree.

A paired trial temporarily holds the same bank on both sides. The requester needs enough memory for the local configuration throughout the comparison. The app alternates which worker goes first across an even number of pairs. Any output mismatch, missing peer execution, peer work during a local control, or failed release invalidates the run. At the end it discards the original bank and repeats the delegated generation to measure requester memory. Normal `remote_experts` calls drop the local bank immediately after upload.

### Move consecutive layers together

Use the paired trial above with `--stage-layers 2` to delegate layers 0 and 1 of `mlx-community/Qwen3-30B-A3B-4bit`. Check for at least 768 MiB of sharing capacity on the lender. If prompted, verify both fingerprints and select **Run complete Qwen3 layers**, **Allow CPU**, **Allow Metal GPU** and **Allow once**. A limited permission for one bank does not cover complete layers. Existing computer trust covers both workloads.

```sh
ramo-mlx/bin/python -m ramo.expert_trial --agent "$RAMO_AGENT" --link "$LINK_ID" \
  --model "$MODEL_DIR" --resident-layers 10 --layer 0 --stage-layers 2 \
  --max-tokens 8 --cpu --gpu --share-weights --share-activations \
  --repetitions 10 --report stage-wifi.json
```

All selected layers must be resident before upload. For one, two, three or four layers the trial requests 448, 768, 1120 or 1440 MiB for 600 seconds. Two layers transfer 701,023,232 bytes once. Keep extra memory free on both Macs. During comparison the requester retains local copies until the final delegated run. A normal [SDK call](sdk/README.md#run-complete-decoder-layers-on-a-peer) drops those copies after upload.

The provider runs attention, routing, experts and residual connections for the entire range. Each batch needs one round trip, the same count as the single-bank experiment. Each row sends and receives 4,096 bytes of hidden states, excluding headers. The [stage protocol](agent/README.md#qwen3-decoder-stage-frames) supports up to 32 rows per call and 4,096 positions per sequence. Each generation resets the provider's attention history.

**Use only public prompts.** Hidden states can reveal tokens, especially at the first layer. The provider holds the key and value cache during generation. The trial rejects any token mismatch. Different MLX builds can produce slightly different intermediate values even when the final tokens match.

If a placement fails the token check, discard its timing. In a [four-layer trial](VALIDATION.md#complete-layers-on-one-mac), matching the provider's MLX build resolved a mismatch. In a fresh requester environment set up above, use an empty download folder to select the macOS 15 arm64 builds. No changes are needed on the lending Mac.

```sh
mkdir ramo-mlx-wheels
ramo-mlx/bin/python -m pip download --only-binary=:all: --platform macosx_15_0_arm64 \
  --no-deps mlx==0.33.0 mlx-metal==0.33.0 --dest ramo-mlx-wheels
ramo-mlx/bin/python -m pip install --no-deps --force-reinstall ramo-mlx-wheels/*.whl
```

To compare links, run the trial again with the Thunderbolt Bridge selected on both Macs and a new report filename. Verify that the bridge is active first. Keep the checkpoint, prompts, placement and number of pairs unchanged. Compare each delegated median with the local median from its own session. Report startup cost separately from steady-state decode speed.

### Choose a stage automatically

Use the [same two-Mac setup](#move-consecutive-layers-together) with a 768 MiB grant. The requester needs enough RAM to open the model locally before it can move weights. Use a fresh grant for each run. Try the paired comparison first so you can check token IDs before using the [local API](sdk/API.md).

```sh
ramo-mlx/bin/python -m ramo.expert_trial --agent "$RAMO_AGENT" --link "$LINK_ID" \
  --model "$MODEL_DIR" --resident-layers 10 --layer 0 --auto-stage 2 \
  --target-mib 600 --max-rtt-ms 15 --cpu --gpu --share-weights --share-activations \
  --repetitions 10 --report auto-stage.json
```

1. `--auto-stage` caps the count from one to four. Ramo requests the corresponding maximum grant. You can review a smaller offer. A single stage covers consecutive resident layers on one approved provider.
2. `--target-mib 600` asks to move at least 600 MiB of weights when possible. Omit it to aim for 1 GiB of safe local headroom above the reserve. If there is enough headroom Ramo can keep the model local. With no safe budget, pause and free memory first.
3. Before uploading, Ramo checks the approved connection with 21 latency samples and a throughput test. It rejects a p95 above the chosen threshold, estimates upload cost including acknowledgements and reserves time to run. The defaults allow up to 180 seconds for upload and require 30 seconds for execution plus one second for rounding. See the [estimator](sdk/ramo/placement.py).
4. The smallest eligible stage covering the target wins. A partial fit uses the largest feasible range and reports the constraint. If none fits, the trial reports zero pairs and sends no weights. A plan estimates memory placement. It does not predict a speedup.

The [SDK](sdk/README.md#plan-a-decoder-stage) can select a provider from up to eight approved grants. The CLI uses the provider you select. Placement stays fixed for that session. There is no live KV migration or automatic replay after a failure.

## Measurements

### One to four complete layers on one M5

Both workers ran on **one 24 GB M5** using the 0.11.0 SDK and native helper. The test used the macOS 15 arm64 builds of MLX and MLX Metal 0.33.0 with MLX-LM 0.32.2. No traffic crossed a physical network. The full 48-layer Qwen3-30B-A3B 4-bit checkpoint started with 10 resident expert banks. Each stage began at layer zero. The [test](#reproduce-the-storage-test) ran the layer counts in the order 2, 4, 1, 3.

Each row compares ten alternating pairs of eight-token completions within one model session. Decode rates are medians in tokens/s. Wall time includes the first token and excludes upload. Wins count pairs in which the helper completed sooner. The last column compares the requester's median local MLX peak with **one** run after dropping its copies of the delegated weights.

| Layers | Grant MiB | Upload MiB | Local | With helper | Wall ms, local / helper | Helper wins | Lower requester peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 448 | 334.27 | 14.13 | 13.63 | 940 / 963 | 2/10 | 334.77 |
| 2 | 768 | 668.55 | 13.67 | 13.35 | 966 / 981 | 4/10 | 669.55 |
| 3 | 1,120 | 1,002.82 | 14.14 | 13.71 | 928 / 960 | 3/10 | 1,004.32 |
| 4 | 1,440 | 1,337.10 | 13.68 | 13.50 | 969 / 977 | 4/10 | 1,339.10 |

All 40 pairs and the separate held-out checks matched token IDs. Each timed helper generation made ten calls with 52 KiB sent and 52 KiB returned, independent of the number of layers. Each provider session ended with zero payload bytes. Sampled host memory pressure stayed normal.

More layers moved more memory out of the requester with the same per-generation traffic. This does not measure a reduction in total physical RAM. Both processes used the same GPU. Compare each row with its own local control because cache, load and clock speed can vary between sessions. A two-Mac trial is needed to measure physical link costs and independent GPUs.

### Qwen3 computation over USB networking

Two physical Macs established a link-local IP network through a USB cable. The M5 reported the Mac USB device on the active network interface. The Thunderbolt bridge was inactive and none of the Thunderbolt ports reported an attached device. Ramo discovered a single provider, checked the previously confirmed fingerprint and used only the USB network interface. The [paired trial](#alternate-local-and-delegated-runs) checked the route again after generation. No Thunderbolt throughput can be inferred from this run.

The requester used the 0.20.0 SDK and agent on a 24 GiB Apple M5, with MLX and MLX Metal 0.33.0 (macOS 15 builds) and MLX-LM 0.32.2. The 16 GiB M2 Pro granted a temporary 384 MiB session. Its app version was not independently verified. We used the same two public prompts, 10 resident banks, layer-zero expert delegation and ten alternating eight-token pairs as the [earlier Wi-Fi run](#qwen3-computation-over-wi-fi). Both sides retained the bank during the paired trial. The local control used no peer calls. The held-out prompt was a separate correctness check.

| Placement | First token | Decode tokens/s | Wall time | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| M5 alone | 377 ms | 17.81 | 772 ms | 10/10 |
| M5 with one bank on M2 Pro | 412 ms | 15.89 | 850 ms | 0/10 |

The [USB measurements](examples/results/usb-bank-m5-m2pro.json) show a **10.7% drop** in median decode speed and a 10.1% increase in median wall time versus this session's local control. The one-time upload is excluded. It took **14.18 s** for 324 MiB (22.85 MiB/s). Median cumulative wait for the ten peer calls in a repeated answer was 41.34 ms. Each answer transferred 106,808 bytes of tensor data after startup. All token IDs matched, including the other prompt and the final reply after dropping the M5 copy. This last run reduced the requester's peak MLX allocation by 324 MiB. The provider reported zero payload bytes after release.

| Measurement | Historical Wi-Fi | USB IP |
| --- | ---: | ---: |
| Median round trip, 21 samples | 9.83 ms | 0.41 ms |
| P95 round trip | 34.75 ms | 0.55 ms |
| Upload of 324 MiB | 68.61 s | 14.18 s |
| Delegated decode | 12.34 tokens/s | 15.89 tokens/s |
| Paired local decode | 17.14 tokens/s | 17.81 tokens/s |

The upload was 4.84 times as fast and the measured delegated decode rate was 28.8% higher than in the earlier session. Software versions, OS file caches, system activity and trial times differed. These ratios describe two observations. They cannot isolate the effect of replacing Wi-Fi with the cable. This trial also uses a different generation and caching path from the [local M5 streaming experiments](DECODE.md).

#### Checking complete layers

A separate 768 MiB grant uploaded two complete layers. The first remote reply failed the token comparison. We discarded those timings. After two expired requests, the provider approved one complete layer in a new 448 MiB grant. Both eight-token public prompts failed the comparison in that test. The first reply matched for two tokens. Its third, fourth, fifth, sixth and eighth tokens differed. A diagnostic using the native helper on the **M5 alone** matched the local token IDs on both inputs for one and two complete layers.

For the approved single-layer diagnostic the requester used SDK 0.21.0 with the 0.20.0 agent. We mirrored the first prompt's framed layer requests and original weights to a second helper on the M5 while the M2 Pro served the real model. Both helpers received the same hidden states in the same order. Only the M2 output was returned to the model. The extra local work invalidates timings even independently of the token mismatch. No hidden states were saved.

| Starting position | BF16 elements compared | Unequal values | Maximum absolute difference |
| --- | ---: | ---: | ---: |
| 0, four prompt positions | 8,192 | 0 | 0 |
| 4, final prompt position | 2,048 | 130 | 0.000244140625 |
| 5 through 8 | 8,192 | 0 | 0 |
| 9 | 2,048 | 697 | 0.001953125 |
| 10 through 12 | 6,144 | 0 | 0 |

This identifies a difference in returned layer values before sampling. The comparison does not pinpoint the first divergent kernel, prove the cause or isolate attention from routing and reduction. The next diagnostic should compare those operations with the same input tensors on each chip. The updated trial distinguishes invalid generations from divergent sequences and reports the matching prefix length without logging tokens.

### Qwen3 computation over Wi-Fi

Ramo 0.10.0 ran all 48 layers of `mlx-community/Qwen3-30B-A3B-4bit`. A 24 GB M5 ran the SDK with MLX 0.33.0 and MLX-LM 0.32.2. It started with 10 resident expert banks and 38 backed by local files. A 16 GB M2 Pro ran the bundled Metal helper under a one-time 384 MiB grant. Only the experts in layer zero ran on the M2 Pro. The M5 kept attention, routing, sampling and the rest of the model.

The [paired trial](#alternate-local-and-delegated-runs) used the same loaded model and alternating order, five pairs in each order. Each generation started with fresh KV state. The table shows medians of ten eight-token completions per mode for `The capital of Italy is` after warm-up. Decode measures the seven intervals after the first token. Wall time includes the first token and excludes setup.

| Placement | First token | Decode tokens/s | Wall time | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| M5 alone | 374 ms | 17.14 | 785 ms | 10/10 |
| M5 with one bank on M2 Pro | 494 ms | 12.34 | 1,061 ms | 0/10 |

Delegating one bank reduced median decode speed by 28.0% and increased median wall time by 35.2%. The single 324 MiB upload took 68.61 seconds (4.72 MiB/s). Each repeated completion made ten calls with 106,808 bytes of total tensor payload, excluding framing and TLS. The median cumulative wait was 193 ms per completion, including local messaging, peer computation and transport. The link probe measured 9.83 ms median RTT and 34.75 ms p95 over 21 samples. These measurements do not isolate network time.

All compared output IDs matched. A single held-out prompt, `The largest planet in the Solar System is`, took 3.92 s locally and 1.19 s remotely. Local ran first and file caching was uncontrolled. This was a correctness check, outside the ten timed pairs. It cannot establish a speed advantage on new prompts.

Both Macs retained the bank during the paired comparison. In one final delegated generation after removing the M5 copy, requester peak MLX allocation fell by 324 MiB. This excludes the M2 Pro, mapped files and process overhead. The provider reported zero payload bytes after release. For this short workload on this link, prefer local execution when the model fits. The experiment did not compare Thunderbolt, other layer placements or Infer Ring.

### Paired placements on one Mac

A 24 GB Apple M5 ran both processes. The release candidate SDK used the same Qwen3-30B-A3B checkpoint, 48 layers and 10 resident expert banks as the earlier Wi-Fi test. A separate local MLX process held layer zero. This exercises peer execution with local sockets. No data crossed a physical network.

After one warm-up per mode, ten alternating pairs completed `The capital of Italy is` with eight greedy tokens and fresh KV state. The second input was `The largest planet in the Solar System is`. Every compared token ID matched, including after dropping the control bank. Medians for the repeated prompt follow.

| Placement | First token | Decode tokens/s | Requester wall time | Peer payload per completion |
| --- | ---: | ---: | ---: | ---: |
| Local | 360.4 ms | 17.55 | 762.1 ms | 0 |
| Peer on the same host | 367.1 ms | 17.03 | 780.5 ms | 106,808 bytes |

Delegation took 2.4% longer by median wall time and won one pair out of ten. The ten peer calls per completion included prefill and generator look-ahead. Bidirectional tensor payload averaged 13,351 bytes per generated token, excluding framing and TLS. The measured median time waiting for the peer was 9.4 ms per completion. After releasing the local copy, peak MLX memory on the requester fell by 324 MiB. This excludes the provider's memory, mapped files and runtime overhead.

Loading took 1.70 s. The single 324 MiB upload took 2.32 s. The first delegated completion took 0.89 s. The report's `remote_start_ms` sums those costs (4.91 s), excluding discovery, consent, control runs and provider startup. The initial local completion took 10.39 s after load. The local run was first and could warm the OS file cache for the peer. These startup observations do not constitute a paired cold-start comparison.

We repeated all ten pairs with the installed 0.9.0 wheel and the agent from the release ZIP. Median local decode reached 17.83 tokens/s and delegated decode reached 17.11. Median wall times were 760.4 ms and 774.1 ms respectively. The delegated mode won zero of ten pairs. The bank uploaded in 2.16 s. Dropping the control copy again saved 324 MiB on the requester. Across the two runs local execution finished first in 19 of 20 pairs.

### Two Macs over Wi-Fi

A 24 GB M5 ran all 48 layers of `mlx-community/Qwen3-30B-A3B-4bit` with MLX 0.33.0 and MLX-LM 0.32.2. The M2 Pro with 16 GB supplied a 384 MiB storage grant. The requester used the development SDK with the 0.6.0 storage agent. An earlier run with 24 resident expert layers stopped under memory pressure. All comparisons use the same initial 10-layer resident configuration and 38 locally mapped banks. The storage modes replace bank zero with peer storage. Its one-time 324 MiB upload took 62.52 s and is excluded from generation times.

The first input was `The capital of Italy is`. The second was `The largest ocean on Earth is`. Each completion used eight generated tokens and fresh KV state. Every compared token ID matched the corresponding local reference. Warm rows report medians of five repetitions. Other rows are individual observations. Decode excludes waiting for the first token. Total time includes that wait.

| Mode | Prompt | Read from peer | First token | Decode tokens/s | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| M5 local, warm | First | 0 | 388 ms | 15.60 | 845 ms |
| Storage, no cache | First | 253.13 MiB | 26.24 s | 0.21 | 59.22 s |
| 192 MiB cache, cold | First | 139.22 MiB | 20.69 s | 0.51 | 34.50 s |
| 192 MiB cache, warm | First | 0 | 407 ms | 15.23 | 869 ms |
| M5 local, single run | Second | 0 | 874 ms | 7.74 | 1.78 s |
| 192 MiB cache after first prompt | Second | 35.44 MiB | 3.99 s | 1.22 | 9.74 s |

A repeated prompt fit in 55 expert records. The next input missed on 14 more. This small, sequential experiment shows the cost of changing the working set. It gives no evidence of a speedup over the M5 alone. OS file caching, other activity and Wi-Fi conditions were uncontrolled. The local baseline used the same memory settings and may be slower than a machine with more resident layers.

With a fresh 64 MiB cache and up to two speculative reads per step, five runs of the first prompt reached a median 0.29 tokens/s. The predictor fetched eight records ahead of demand. All eight were used. This involved 348 demand misses and 331 evictions across five runs. We did not run a matched 64 MiB no-prediction control on this physical link. The session ended with zero bytes allocated and no outstanding grant. The 21 link probes measured 9.48 ms median RTT and 13.23 ms p95.

### Four plans on one Mac (0.7.0)

The installed release wheel and Mac update archive were tested with the same full checkpoint and 10 resident expert layers. Each plan ran in a fresh process, with local generation first and a separate temporary provider on the **same M5** second. The local and peer modes each used one warm-up and ten measured eight-token trials. The table shows medians. Payload is the mean per generation including warm-up, excluding the one-time upload, control messages, framing and TLS. The storage rows count weight reads. The compute row counts both directions.

| Plan | Matched local tokens/s | With provider tokens/s | First token with provider | Total with provider | Payload per generation | Upload |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Storage without a cache | 16.34 | 6.05 | 926 ms | 2,075 ms | 253.13 MiB | 2.40 s |
| Cache, 64 MiB | 16.25 | 7.44 | 800 ms | 1,740 ms | 178.57 MiB | 2.45 s |
| Same cache, up to two predictions | 16.33 | 7.75 | 800 ms | 1,714 ms | 178.57 MiB | 2.46 s |
| MLX expert computation | 16.36 | 16.00 | 385 ms | 829 ms | 104.30 KiB | 2.33 s |

The predictor moved 34 reads ahead of demand. All were used. Both 64 MiB plans transferred the same number of bytes. The measured 4.1% higher median decode and 1.5% lower median total latency in this single comparison do not establish a general benefit. Prediction stays off by default.

The compute plan made 110 calls for 143 rows, including prefill and look-ahead. It sent 589,160 bytes and received 585,728 bytes in the 11 generations. All four plans reproduced the local output IDs for both the repeated input and a separate prompt, `The largest planet in the Solar System is`. Each provider confirmed a 324 MiB bank and zero used bytes after release. Peak MLX allocation on the requester fell from 4.06 GiB to 3.74 GiB. This figure excludes the provider, Python cache, mapped files and filesystem cache.

These four plans measure serialization, local IPC and MLX on one machine. See [Qwen3 computation over Wi-Fi](#qwen3-computation-over-wi-fi) for the later two-computer trial. No matched Infer Ring or Thunderbolt benchmark was performed.

### Earlier storage baseline on one Mac (0.6.0)

The test uses one Apple M5 with 24 GB, MLX 0.33.0 and MLX-LM 0.32.2. The checkpoint is `mlx-community/Qwen3-30B-A3B-4bit`, revision `d388dead1515f5e085ef7a0431dd8fadf0886c57`. All 48 layers participate. In both modes the final 24 expert banks use local disk streaming. A fully resident load triggered memory pressure on this Mac and was stopped. The local baseline below measures this lower-memory configuration.

A test provider with a separate storage worker on the **same Mac** used the Wi-Fi interface and a real storage grant. Traffic stayed on the host. This measures SDK, process, serialization and storage costs. It cannot predict physical Wi-Fi or Thunderbolt performance.

The prompt was `The capital of Italy is`. Each mode ran one warm-up and ten fresh greedy completions of eight tokens. All local trials ran before moving layer zero to the provider. Each mode reports medians. Generation starts before tokenization and ends after decoding the final text. Decode speed measures seven token intervals after the first token. MLX peak covers allocations during generation. It excludes mapped files, other process memory and the provider.

| Mode | First token | Decode | Generation | MLX peak |
| --- | ---: | ---: | ---: | ---: |
| Local with disk streaming | 252.7 ms | 24.37 tokens/s | 543.1 ms | 8.49 GiB |
| Same settings, layer 0 experts in Ramo | 814.3 ms | 6.93 tokens/s | 1,825.1 ms | 8.17 GiB |

All 22 completions produced the same eight IDs. Model load took 2.25 s. Uploading the 128 experts took 2.32 s and occupied 324 MiB. The requester read 253.125 MiB per completion on average. Read calls and digest checks took 12.36 s in total across the eleven peer runs. Both endpoints reported zero bytes after release.

Moving the bank reduced measured MLX peak by 324 MiB and cut median decode speed by 72%. Total host memory also includes the provider's 324 MiB allocation. Shipping selected weights in the decode loop is expensive even on one host. This experiment provides no evidence of a speedup over resident inference or another distributed runtime.

### First generation and repeated use

A separate 32-token local check with the same prompt and streaming option gave 4.0 tokens/s in the Mac window, with 3.10 s to the first token. The app closes the worker after each run. Three requests in one fresh SDK session returned the same 32 IDs as one another. The first reached 5.64 tokens/s and the next two reached 21.19 and 22.36 tokens/s. First-token delays were 3.17 s, 447 ms and 276 ms. No KV state was reused. The OS file cache was uncontrolled. These observations illustrate startup variability and do not isolate its causes.

### Reproduce the storage test

The [opt-in integration test](agent/trained_test.go) checks the selected endpoints using temporary fingerprints, compares every output ID, and verifies allocation and release on both sides. To reproduce it, export `RAMO_SDK_PYTHON` for the installed MLX environment's interpreter, `RAMO_TEST_QWEN` for the checkpoint folder and `RAMO_SDK_AGENT` and `RAMO_WORKER` for the two executables in the installed app. Use absolute paths. Set `RAMO_TEST_LINK` to a trusted local interface ID from `ramo info`. This test advertises one temporary provider on that interface.

```sh
cd agent
RAMO_TEST_METAL=1 go test -count=1 -run '^TestTrainedExpertStorage$' -v -timeout 11m .
```

For `remote` and `paired`, set `RAMO_TEST_EXPERT` to the absolute path of `Contents/Helpers/RamoExpert.app/Contents/MacOS/ramo-expert` inside the installed app. Set `RAMO_TEST_PLAN` to `storage` (default), `cache` (64 MiB), `prefetch` (64 MiB, up to two predictions), `remote` (MLX computation), or `paired` (alternating local and peer computation). Use `RAMO_TEST_RESIDENT_LAYERS=10` to repeat the smaller memory configuration with the full checkpoint. Leave that variable unset for the tiny fixture. The test compares ten timed runs after a warm-up, checks a second prompt separately and verifies release on both ends.

For a two-layer check on a single Mac, use the same helper path, the full checkpoint, `RAMO_TEST_PLAN=stage` and `RAMO_TEST_RESIDENT_LAYERS=10`. This checks the client, agent and native provider together. It cannot measure a physical network link.

The test on `main` also accepts `RAMO_TEST_STAGE_START` (zero-based, default 0) and `RAMO_TEST_STAGE_LAYERS` (1–4, default 2). Start in the `agent` directory with the variables above exported. Run only one full checkpoint at a time. This loop alternates smaller and larger transfers and stops if a test fails.

```sh
export RAMO_TEST_METAL=1 RAMO_TEST_PLAN=stage RAMO_TEST_RESIDENT_LAYERS=10
export RAMO_TEST_STAGE_START=0
for layers in 2 4 1 3
do
  RAMO_TEST_STAGE_LAYERS="$layers" go test -count=1 \
    -run '^TestTrainedExpertStorage$' -v -timeout 11m . || break
done
```

Check for four passes. A skipped test provides no measurement. For each stage the `Paired report` line contains individual samples, medians and a final run after releasing the local copies. The word `remote` in this test's JSON refers to a helper on the same host.

For a separate trusted-session check, set `RAMO_TEST_TRUSTED=1`. The provider pairs with the test SDK through a private pipe, saves trust in a temporary directory, reloads the provider and accepts the matching request automatically. Both sides must report an open-ended grant with a two-second timed fallback. The test verifies release and revokes the temporary permission. This leaves real desktop pairings untouched.

For an offline functional check with small generated weights, create a new model with [fixture.py](backends/fixture.py) and select it instead. Its timing and output have no relevance to language model quality.
