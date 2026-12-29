# Ramo Python SDK

The SDK can [request a signed update and app relaunch](../macOS/REMOTE_UPDATES.md) on an opted-in trusted Mac running Ramo 0.31.0 or later. A successful request queues a check. Verify the version after relaunch.

The source SDK can [read an opted-in provider’s memory limits](../macOS/PAIRED_BENCHMARK.md#check-a-trusted-providers-memory) with Ramo 0.30.0 on both computers. This works without an active grant.

A Python program can borrow blocks of memory from up to eight directly connected providers. Each owner approves their own limit and can revoke it at any time. Choose a provider directly or let the agent place a whole block among explicitly selected grants. The SDK supports local text generation with MLX and llama.cpp. For a single Qwen3 MoE layer, try a bounded local cache backed by peer storage or delegate the expert computation to a separately approved Mac.

For peer operations, use Ramo 0.34.0 on both computers and the matching SDK on the **requester**. The desktop app and integrated benchmarks now use one computer fingerprint. The core client uses Python 3.10 or later and the standard library. The Python package contains no executables or model files. The **provider** runs the packaged desktop app. It needs no Python installation, SDK or local model.

## Use one computer identity

1. **On the provider**, select a trusted network, choose a sharing limit and turn on **Offer memory**. On the requester, open Ramo, select the network and turn on **Browse nearby**. On Linux and Windows click **Apply**.
2. **Pair once in the desktop apps.** Skip this step if the devices are already paired. Request a small memory test, compare both complete fingerprints and close the grant after approval. Choose **Allow once** for one request or **Trusted** for ongoing access. Trust is directional. The provider must trust the requester to approve its future requests automatically.
3. **On the requester**, open **Fingerprint & devices** on macOS or **Devices** on Linux and Windows. Enable **SDK & benchmarks** once. Leave the app open and browsing on the networks you intend to use. The requester can leave **Offer memory** off.
4. To check the identity, run `python -m ramo --persistent info` in the SDK environment or from the `sdk` directory. Its fingerprint should match the requester's desktop app. Then try `python -m ramo demo --mib 1 --unlimited`. A provider with an existing trust decision can grant this request without another approval.

**Local access is off by default.** Once enabled, programs under your OS account can request grants from paired, unblocked providers as this computer. Only enable it on an account you trust. The setting persists across launches. Turning it off, quitting the requester app, stopping browsing or changing the selected networks ends integrated sessions. Turning off SDK access leaves computer trust intact. The SDK cannot grant access, change pairings or attach to a desktop session.

**Upgrading from 0.22.0 or earlier?** The previous SDK used its own fingerprint. Revoke any unwanted grants for that old fingerprint on the provider. They do not transfer to the computer identity. Existing desktop trust still applies. Update the app, agent and Python package together. An unavailable or incompatible app stops integrated requests without switching identities. The peer protocol remains v3.

## Run a trial

For local Qwen3 streaming on Apple silicon, [measure decode stability](https://github.com/andoma93/Ramo/blob/main/MODELS.md#measure-decode-stability). The default cached path groups reads for selected experts on supported Macs and keeps CPU and Metal access local.

- [Local API](https://github.com/andoma93/Ramo/blob/main/sdk/API.md) serves a single checkpoint at `http://127.0.0.1:8080/v1` for OpenAI-compatible clients. Use `ramo serve --help`. It starts without peer access by default.
- [Automatic placement](https://github.com/andoma93/Ramo/blob/main/MODELS.md#choose-a-stage-automatically) checks available memory, measured latency and an approved grant before uploading any layers.
- [Memory and revocation](https://github.com/andoma93/Ramo/blob/main/sdk/PEER_TRIAL.md) uses two computers and a 4 MiB test block.
- [Paired MLX inference](https://github.com/andoma93/Ramo/blob/main/MODELS.md#alternate-local-and-delegated-runs) measures one delegated Qwen3 layer.
- [Local hardware comparison](https://github.com/andoma93/Ramo/blob/main/sdk/HARDWARE.md) compares one GGUF checkpoint on the CPU and GPU.

## Generate locally

Run these commands from the repository root on the Apple silicon Mac that loads the model. For a peer trial this is the **requester**. Use Python 3.13 and a trusted local folder with an MLX Qwen3 or Llama checkpoint and a tokenizer. The optional dependencies are installed in a new virtual environment. No weights are downloaded.

```sh
python3.13 -m venv ramo-mlx
ramo-mlx/bin/python -m pip install './sdk[mlx]'
ramo-mlx/bin/python -m ramo generate --backend mlx --model "$MODEL_DIR" --cpu --gpu
```

Set `MODEL_DIR` to the model folder before running the last command. For a single local GGUF, install `./sdk[llama]` instead and run `python -m ramo generate --backend llama --model "$GGUF_FILE" --cpu` in that environment. The default is CPU execution. A GPU-capable build also accepts `--gpu --gpu-layers -1`. Both backends take plain text without a chat template.

For an MLX Qwen3 MoE checkpoint, `--stream-experts` keeps the first half of the expert banks in memory, rounded up, and reads selected experts in later layers from local disk. To reduce memory use further, set `--resident-layers N` with streaming enabled. Choose 1–255, up to the number of layers. For example, `--resident-layers 1` keeps only layer 0's expert bank resident. Attention, routers and other shared weights still use memory. Disk access can slow generation. Streaming and both peer modes require affine 4-bit experts with group size 64 and BF16 scales and biases.

```python
from ramo import LocalModel

with LocalModel("mlx", model_dir, cpu=True, gpu=True, stream=True, resident_layers=1) as model:
    result = model.generate("The capital of Italy is", max_tokens=8)
    print(result.text, result.ttft_ms, result.decode_tps)
```

`LocalModel` runs in a private child. Keep each handle on its creating process and thread. Choose a context of 32–8192 tokens, default 2048, and a timeout of 1–600 seconds per load, attachment or generation. The Python default is 120 seconds and the CLI default is 180. An in-flight agent command may take additional time to unwind. Supply 1–32768 bytes of UTF-8 text or nonempty token IDs. Allow 1–1024 output tokens within context. Each run starts a fresh KV cache. The result excludes the end token. Decode speed is unavailable below two output tokens. MLX peak bytes include the shared MLX expert tables on the tested build and exclude checkpoint mappings and the SDK's peer storage cache. CPU peak bytes are unavailable.

To share one local budget across layers, omit `resident_layers` and use `expert_cache_mib`. Zero disables caching. Choose 32–65536 MiB within available headroom. The optional `async_experts=True` submits hits to Metal while a reader fills missing slots on mixed single-token steps. Measure both settings. A separate model session is required for peer operations.

For the full 4-bit Qwen3-30B-A3B checkpoint on Apple silicon, choose the local execution mode when opening the model. These options require MLX, explicit CPU and GPU approval, expert streaming and a positive cache budget. You can combine mapped layers, native Metal, a decode reserve, prefill protection and packed experts. Adaptive Metal, experimental Metal and mixed precision each run separately. Omit all the options below for standard cached MLX decoding.

| `LocalModel` option | `generate` or `serve` flag | Behavior |
| --- | --- | --- |
| `adaptive_metal=True` | `--adaptive-metal` | Selects Metal optimizations automatically and adjusts which experts the cache retains as the topic changes. The model can verify a bounded number of proposed tokens from repeated sequences in the current request. |
| `experimental_metal=True` | `--experimental-metal` | Enables the [device router, predictive reads and fused kernel](https://github.com/andoma93/Ramo/blob/main/METAL.md) together. |
| `mapped_layers=N` | `--mapped-layers N` | Maps 1–47 layers. Budget at least 324 MiB per mapped layer plus 32 MiB for the shared pool. Zero disables mapping. |
| `native_metal=True` | `--native-metal` | Selects the native Metal path. It can run with mapped layers. |
| `readers=4` | `--readers 4` | Loads up to 1, 2 or 4 missing expert rows concurrently. The default is 1. |
| `read_policy="projections"` | `--read-policy projections` | Splits one missing row across the gate, up and down projections. Requires 2 or 4 readers. |
| `read_policy="adaptive"` | `--read-policy adaptive` | Limits small batches to one or two readers. Requires 2 or 4 configured readers. |
| `hint_window=4096` | `--hint-window 4096` | Suppresses duplicate read advice over the last 2,048, 4,096 or 8,192 loaded rows. Zero keeps all hints. Always copies the requested data. |
| `split_min=2` | `--split-min 2` | Starts a separate Metal pass for hits when at least this many selected experts are missing. The default is 1. Use 8 to keep mixed batches together. |
| `cost_aware=True` | `--cost-aware` | Times each row and gives a slow, reused expert one extra chance to stay protected. Off by default. |
| `reserve_round=True` | `--reserve-round` | Limits the protected part of the cache so new experts have room for one decode pass when the budget allows. |
| `dynamic_reserve=True` | `--dynamic-reserve` | Enables the reserve after repeated cache misses. Choose either this option or `--reserve-round`. |
| `prefill_guard=True` | `--prefill-guard` | Limits promotion into the protected cache during prompt processing. Each streamed layer uses frequency and recency to select the rows to protect. |
| `packed_experts=path` | `--packed-experts PATH` | Reads streamed experts from a trusted local `.ramopack` file with the original 4-bit weights. |
| `direct_groups=1` | `--direct-groups 1` | Maps the first eight experts of each streamed layer directly from the packed file. Choose 1–8 groups of eight. Zero disables direct groups. |
| `mixed_experts=path` | `--mixed-experts PATH` | Uses a trusted local file of lower-precision cold experts. Allow at least 324 MiB of cache. Generated tokens can change. |

```sh
ramo-mlx/bin/python -m ramo generate --backend mlx --model "$MODEL_DIR" \
  --cpu --gpu --stream-experts --expert-cache-mib 1024 --adaptive-metal
```

Adaptive Metal uses the loaded checkpoint to verify proposed tokens before emitting them. It downloads no additional model. Each request starts with fresh token history. Measure first-token latency and decode speed on your own prompts, including topic changes.

Mapped Metal uses the first N layers. Native Metal needs Apple Command Line Tools, a regular arm64 CPython 3.13 virtual environment and the installed SDK wheel with the MLX extra. Build once inside that environment, and repeat after updating the SDK or MLX. The app never runs the compiler.

```sh
ramo-mlx/bin/python -m pip install nanobind==3.1.0
ramo-mlx/bin/python -I -B -m ramo._native build
```

Changing the reader count, read policy, split threshold or retention policy requires both `--native-metal` and `--async-experts`. All readers share the same slots. The default policy, `rows`, loads each expert on one reader. See the [latency and placement results](https://github.com/andoma93/Ramo/blob/main/LATENCY.md) before choosing a policy. To compare [expert read settings](https://github.com/andoma93/Ramo/blob/main/READS.md) on a Mac with enough free memory, run this once with one reader and again with four.

```sh
ramo-mlx/bin/python -I -B -m ramo generate --backend mlx --model "$MODEL_DIR" \
  --cpu --gpu --stream-experts --expert-cache-mib 6000 --adaptive-cache \
  --async-experts --mapped-layers 3 --native-metal --readers 1
```

To try packed experts, run the following commands at the repository root with `MODEL_DIR` set to the trusted local checkpoint. Choose a new output file and allow about 15.19 GiB of extra disk space. Keep the original checkpoint in place. Preparation requires the CPU. Generation requires both CPU and GPU approval.

```sh
ramo-mlx/bin/python examples/prepare_packed.py --cpu --model "$MODEL_DIR" --output experts.ramopack
ramo-mlx/bin/python -m ramo generate --backend mlx --model "$MODEL_DIR" \
  --cpu --gpu --stream-experts --expert-cache-mib 1024 \
  --packed-experts experts.ramopack --reserve-round --prefill-guard
```

To try dynamic reservation and direct groups together, use `--expert-cache-mib 2048` in the command above and replace `--reserve-round` with `--dynamic-reserve --direct-groups 1`. In the Mac app choose **Streamlined Metal → Decode reserve → Dynamic**, select the packed file and set **Direct groups** to **1**. Each group costs 20.25 MiB per streamed layer. Allow another 324 MiB for each fully mapped layer and at least 32 MiB for the shared pool.

Both reserve modes and prefill protection also work without a packed file. Compare them on the same sequence of prompts and the same cache budget. A change in cache hits alone does not establish a speedup.

To try mixed precision from the repository root, install the MLX SDK and set `MODEL_DIR` to the trusted local checkpoint. Choose new output files. The default 3-bit sidecar with 32 hot experts per layer needs about 8.86 GiB of extra disk space. Keep the original checkpoint in place.

```sh
ramo-mlx/bin/python examples/calibrate_experts.py --cpu --gpu --model "$MODEL_DIR" \
  --cache-mib 1024 --output counts.json
ramo-mlx/bin/python examples/prepare_mixed.py --cpu --gpu --model "$MODEL_DIR" \
  --calibration counts.json --output cold.ramo --bits 3 --hot 32
ramo-mlx/bin/python -m ramo generate --backend mlx --model "$MODEL_DIR" \
  --cpu --gpu --stream-experts --expert-cache-mib 1024 --mixed-experts cold.ramo
```

Calibration counts selected experts across a separate set of public inputs. In each layer the `--hot` most frequent experts (1–127) still use the original 4-bit weights. The remaining experts are requantized to 2 or 3 bits with groups of 64. Startup checks the source and sidecar digests, which can add load time. Treat the sidecar as model weights and use it only with its original checkpoint. Evaluate accuracy and speed against ordinary cached generation on different inputs.

To let the worker adjust the cache budget between prompts, use `adaptive_cache=True` or add `--adaptive-cache` to `generate` or `serve`. This setting is independent of the Metal mode. The configured ceiling remains `capacity_bytes`. Adaptive cache reports also include `active_bytes` and `resizes`. A smaller pool after a resize may have a lower capacity than the lifetime peak. See the [admission rules](https://github.com/andoma93/Ramo/blob/main/MODELS.md#adapt-the-cache-to-available-memory). Always check that your local workload fits.

```python
with LocalModel("mlx", model_dir, cpu=True, gpu=True, stream=True, expert_cache_mib=1024) as model:
    for prompt in ("The capital of Italy is", "The largest planet is"):
        print(model.generate(prompt, max_tokens=8).text)
        print(model.expert_cache_stats())
```

The counters cover the open model's lifetime. Cached layers count unique expert IDs per forward pass, including prefill. Directly mapped layers count every route as a hit and charge their entire size against the budget, even if macOS must fault pages in. Oversized selections use ordinary mapped reads and count as `bypassed`. `resident_bytes` includes occupied slots and `peak_bytes` includes reservations. The full pool can be allocated before all slots have been used. Allow additional RAM for attention, generation and mapped pages. See the [reproducible comparison](https://github.com/andoma93/Ramo/blob/main/MODELS.md#share-a-local-expert-cache-across-layers).

For incremental text, pass `on_text=callback` to `model.generate`. The callback receives decoded fragments on the owning thread. Let it return promptly and avoid reentering the model. A context overflow before prefill leaves the worker available for a shorter prompt.

## Plan a decoder stage

Use `plan_stage(lease, resident_layers=10, max_layers=2, target_mib=600)` with one approved `stage` lease. The SDK can also compare one to eight distinct grants from the same client. Supply only providers authorized to receive these weights and hidden states. Call the planner before attaching a stage to a freshly loaded model.

```python
from ramo import choose_stage

lease, plan = choose_stage(grants.leases, resident_layers=10, max_layers=2, target_mib=600)
print(plan.reason)
if lease is not None:
    with model.remote_stage(lease, layer=plan.layer, layers=plan.layers,
                            share_weights=True, share_activations=True):
        result = model.generate("The capital of Italy is", max_tokens=8)
```

`lease.probe()` establishes the approved data connection and returns the selected measurement without uploading a model. Ramo reuses that sample on this connection. The planner ranks eligible providers by the smallest gap to the target, lower p95 latency, shorter estimated upload and input order. It rechecks the winner before returning. It never requests, releases or transfers a grant. Close all leases yourself, including any you did not use. A local decision returns `(None, plan)`. Check the reason and available headroom before proceeding. Exiting `remote_stage` closes the model worker.

## Budget, access and hardware scheduling

`client.budget` reports `totalMiB`, `availableMiB`, `reserveMiB`, `lowMiB`, `recommendedMiB` and `maximumMiB`. Values describe local headroom. The provider checks its own budget separately. Choose a lower amount if other apps need space.

### Stay connected to a trusted provider

After [desktop pairing and local setup](#use-one-computer-identity), `demo`, peer-backed `generate` and `serve`, and `python -m ramo.expert_trial` use the computer identity by default. For a one-time caller use `python -m ramo --temporary demo` or `python -m ramo.expert_trial --temporary`. Temporary callers cannot reuse saved permissions.

The provider can choose **Once**, save a **Limited** permission for one scope, or select **Trusted** and confirm **Trust & allow**. Trust covers all supported Ramo workloads, including CPU and Metal work, within the provider's active networks, sharing limit and live memory budget. The provider can revoke trust in the device list or pause incoming access by switching off **Offer memory**. Requester-side confirmation for model data or compute remains separate.

| Python client | Identity | Verification |
| --- | --- | --- |
| `Client()` | Temporary | Compare fingerprints on each request. |
| `Client(persistent=True)` | Desktop | Always run the verification callback for an eligible paired peer. |
| `Client(persistent=True, reconnect=True)` | Desktop | Skip the callback only when the exact paired certificate matches and the provider confirms current trust. |

Keep a verification callback for requests without confirmed trust. A changed or unknown certificate cannot use the integrated connection. Pair the correct computer through the desktop apps first. Accept any reduced terms explicitly.

```sh
python -m ramo --persistent demo --unlimited --mib 64 --seconds 60 --hold
```

In Python, request `Terms(mib=64, seconds=60, unlimited=True)`. Check `lease.terms.unlimited` for the negotiated result. With trust and matching agents, the grant remains active until either side stops, access changes or the connection is lost. Otherwise the ordinary time limit applies. A caller that omits `unlimited=True` always gets a timed grant. The SDK still verifies the provider on each request.

Peer requests from `generate`, `serve` and `demo` accept `--unlimited` after the subcommand. `python -m ramo.expert_trial` requests an open-ended grant when trusted by default. Use `--timed` for a 600-second ceiling. A new session always starts empty. Operation timeouts, memory pressure checks and revocation still apply.

Use `LocalModel("llama", path, cpu=True, gpu=True, gpu_layers=-1, threads=4)` to request all GGUF layers on a supported GPU. A positive layer count requests partial offload. Check `model.offloaded_layers`. A missing runtime confirmation aborts the load. For CPU-only use `gpu=False` and `gpu_layers=0`. A driver or model label alone does not establish support.

To compare single-worker and concurrent generation, see the [hardware guide](https://github.com/andoma93/Ramo/blob/main/RESOURCES.md). `GenerationPool` accepts explicit model factories, estimated memory per worker and a callable returning live headroom. Calibrate with public test inputs, use `compare` to check repeated batches, then `generate_batch(..., goal="auto")` for comparable work. Each worker owns a thread, process and model. All workers must be trusted with all prompts. Invoking a peer-backed factory also requires that peer’s own permissions.

## Compare one expert layer with a peer

Select one **resident** layer by its zero-based index. With `--resident-layers N`, the index must be below N. Ramo uploads that layer's entire expert bank once to one provider. Routing stays local. Use only weights you may share and a trusted provider. The owner can inspect weights and access patterns. Remote computation also exposes activations, selected expert IDs and routing weights, which can reveal prompt information.

1. On the provider, open Ramo, choose a trusted link and enable **Offer memory**. Keep both computers awake and unlocked. Storage works on macOS, Linux and Windows. Remote computation requires an Apple silicon Mac with Metal and macOS 15 or later.
2. On the requester, [enable integrated access](#use-one-computer-identity) and run one of the commands below. The CLI asks for the prompt and runs the local reference first. Review each sharing permission, select a trusted interface and choose the provider. To bypass discovery, add one `--manual LINK IP PORT` using the requester's link ID and the provider's numeric address and port.
3. If prompted, compare both full fingerprints. The provider can approve the request or offer reduced terms. Any reduction needs separate acceptance. The CLI requests 384 MiB for 600 seconds by default. Change the quota with `--mib`. The bank must fit in the grant, with additional headroom for the runtime and temporary buffers.

### Peer storage with local computation

```sh
ramo-mlx/bin/python -m ramo generate --backend mlx --model "$MODEL_DIR" --cpu --gpu \
  --stream-experts --resident-layers 1 --expert-layer 0 --share-weights \
  --cache-mib 64 --prefetch 1 --max-tokens 12 --repetitions 3
```

This mode uses an ordinary memory grant, for example `Terms(384, 600)`. The provider stores bytes. The requester verifies each fetched expert against its local SHA-256 digest and computes locally. The bank can contain up to 256 experts of up to 16 MiB each.

- Omit both cache flags to fetch every routed record from the provider. Each distinct expert is requested once per router step.
- `--cache-mib` accepts 0–512 MiB, default 0. The budget counts whole retained records. Staging buffers and metadata use extra memory. A cache hit still requires a valid grant.
- `--prefetch` accepts 0–4 speculative records per step, default 0. Positive values require a positive cache budget. The predictor learns from past routing steps, skips uncertain predictions and pauses after a miss. Prefetch may add traffic and can stay idle. It never changes routing decisions.

Given an open model and an approved memory lease, compare two policies on the same bank. Calling `configure` clears the cache, predictor and cache counters while retaining network totals.

```python
with model.experts(lease, layer=0, share_weights=True) as storage:
    uncached = model.generate(prompt, max_tokens=12)
    storage.configure(cache_mib=64, prefetch=1)
    cached = model.generate(prompt, max_tokens=12)
    if not uncached.token_ids or uncached.token_ids != cached.token_ids:
        raise RuntimeError("Generation mismatch")
    print(storage.stats(), storage.bytes_written, storage.bytes_read)
```

### Remote expert computation

On the **requester**, use the MLX environment from [Generate locally](#generate-locally). Run the following command and review the local reference result and sharing permissions.

```sh
ramo-mlx/bin/python -m ramo generate --backend mlx --model "$MODEL_DIR" --cpu --gpu \
  --stream-experts --resident-layers 1 --expert-layer 0 --share-weights \
  --remote-compute --share-activations --mib 384 --max-tokens 12
```

On the **provider**, review the Qwen3 request and fingerprints if Ramo prompts you. Check the memory and duration, then select **Run the uploaded Qwen3 4-bit experts**, **Allow CPU** and **Allow Metal GPU**. Choose **Allow once** for a single session. Ramo starts its bundled `ramo-expert` helper. If it is unavailable, check the macOS version and reinstall the complete app. Ordinary memory grants remain available.

The first request after upgrading from the Python provider requires fresh approval. Saved storage permissions are unaffected. The requester sends BF16 activations and routing data in batches of up to 32 rows. The provider returns the weighted expert sum. Both supported layouts use a normalized router.

| Layout | Width | Expert hidden size | Experts | Top-k | Bank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Generated fixture | 128 | 128 | 8 | 2 | 216 KiB |
| Qwen3-30B-A3B | 2048 | 768 | 128 | 8 | 324 MiB |

Request at least 384 MiB. Increasing the limit cannot enlarge a fixed expert bank. Omit `--cache-mib` and `--prefetch` in this mode. In Python, after explicit consent, request a separate compute grant using `Terms(384, 600, workload="qwen", model=True, cpu=True, gpu=True)`. With an open model and that approved lease, run the following.

```python
with model.remote_experts(lease, layer=0, share_weights=True, share_activations=True) as peer:
    result = model.generate(prompt, max_tokens=12)
    print(peer.bytes_written, peer.calls, peer.sent_bytes, peer.received_bytes, peer.compute_ms)
```

## Run complete decoder layers on a peer

Use the [paired trial](https://github.com/andoma93/Ramo/blob/main/MODELS.md#move-consecutive-layers-together) with `--stage-layers 2` to test two consecutive, resident layers of Qwen3-30B-A3B 4-bit. A trusted computer can use this workload automatically. A limited expert-bank permission does not cover it. If prompted, the provider must approve **Run complete Qwen3 layers**, CPU and Metal. Hidden states, especially the first layer's input, can reveal tokens. The provider also holds attention history. Use a public prompt and weights you may share.

For the Python API, request `Terms(768, 600, workload="stage", model=True, cpu=True, gpu=True)` after consent. With the approved lease and a streamed MLX model open, use the following.

```python
with model.remote_stage(lease, layer=0, layers=2,
                        share_weights=True, share_activations=True) as peer:
    result = model.generate("The capital of Italy is", max_tokens=8)
    print(peer.bytes_written, peer.calls, peer.sent_bytes, peer.received_bytes)
```

The minimum grants for one through four layers are 448, 768, 1120 and 1440 MiB. Keep extra memory available for MLX. The provider accepts up to 32 rows per call and 4096 positions per sequence. Each generation starts at position zero. The SDK releases the local weights after upload unless the caller explicitly enables comparison mode. Close the lease after leaving the context.

## Read the comparison

`--repetitions` takes 1–10 runs per mode, default 1. The CLI runs all local trials first, then repeats the same prompt with one attachment. It stops on empty or inconsistent reference IDs or a difference from the local IDs. The expert cache and its learned history persist across repetitions without learning transitions between generations. Timing depends on the network, model, input and warm caches.

- Each JSON report includes `repetition` and per-run generation measurements under `local`, `peer_storage` or `remote_compute`. Compare first-token time (`ttft_ms`), decode rate (`decode_tps`) and total generation time (`elapsed_ms`). Model load and bank upload are separate.
- Transfer and cache counters accumulate across runs. `uploaded_bytes` and `upload_ms` cover the initial bank attachment. Payload counts exclude protocol and TLS overhead.
- Storage reports `read_bytes` and `read_ms` including speculative reads. Under `cache`, `hits` and `misses` count demand reads. `useful` counts prefetched records later requested before eviction. `resident_bytes` and `peak_bytes` measure retained records.
- Remote computation reports `calls`, `sent_bytes`, `received_bytes` and `compute_ms`. The time includes round trips to the provider and its computation.

Exiting either attachment stops the local model worker and releases the bank. Close the lease when finished. To resume local generation open a new model session. A failed transfer, worker error or revocation stops generation without a retry.

See [the model guide](https://github.com/andoma93/Ramo/blob/main/MODELS.md) for wheel installation, desktop use and measurements.

## Start from a checkout

Run these commands from the repository root. Replace `python3` with `python` on Windows.

```sh
cd sdk
python3 -m ramo info
python3 -m ramo discover
python3 sample.py
```

- `info` lists a temporary caller fingerprint, local hardware, sharing budget and link IDs. It neither browses nor starts inference. Use `--persistent info` to check the desktop identity and selected networks.
- `discover` prompts for a trusted interface and browses there. Use `--link` more than once for multiple trusted interfaces. Names, Ramo versions, OS releases and protocol compatibility are unverified hints. Incompatible providers are listed for diagnosis only.
- [sample.py](sample.py) uses a temporary identity and asks for a trusted interface, numeric address and port from a provider's Ramo window. It requests 1 MiB for 60 seconds, verifies 4 KiB of generated bytes and releases the block. It declines reduced terms.

For a separate Python environment, run `python3 -m pip install .` inside this directory. Installation adds the `ramo` command. The source checkout works without installation.

### Select the executable

Use a trusted executable from the same release. The optional `--agent` argument comes before the command. From Python, use `Client(agent=path)`. An explicit missing path fails immediately.

```sh
python3 -m ramo --agent ../dist/ramo-agent info
python3 -m ramo --agent ../dist/Ramo.app/Contents/MacOS/ramo-agent info
python3 -m ramo --agent ../dist/Ramo/_internal/ramo-agent info
python -m ramo --agent ../dist/Ramo/_internal/ramo-agent.exe info
```

By default the SDK checks repository build locations, common installed Ramo locations and absolute directories on `PATH`. For an extracted desktop build elsewhere, use its `_internal` executable directly. Keep each app bundle intact. A temporary client starts `ramo-agent --sdk`. An integrated client starts `ramo-agent --sdk-computer`, which relays its private pipes to the open desktop app through an AF_UNIX socket in a private account directory. Each connection owns a separate lease table. The bridge opens no TCP port and exports no private key. Closing the client ends its process and grants.

## Try two providers

1. On each provider, open Ramo, choose a trusted link and enable offering. Keep all computers unlocked. This example uses `--temporary` so both providers can review the terms even when they already trust the requester.
2. On each pair of screens, compare both full 64-character certificate fingerprints before granting access. The first owner can approve 256 MiB. Ask the second owner to offer 128 MiB. Review and accept the reduced amount on the requester.
3. Expect two separate limits, 384 MiB of combined capacity and a 1 MiB generated-data check on each provider. Capacity is the sum of the active quotas. The demo only writes 1 MiB per provider.
4. At the repeat prompt, revoke the second grant on its provider. Answer `yes` to check again. The first block should still match and capacity should drop to 256 MiB. Answer `no` to end the demo.

```sh
python3 -m ramo --temporary demo --providers 2 --mib 256 --partial --hold
```

For manual connections, supply one `--manual LINK IP PORT` per provider. The SDK skips discovery. In integrated mode, the requester app still needs **Browse nearby** and the selected networks. Replace the documentation addresses below with addresses and ports from the providers and link IDs from the requester's `info` output. Numeric IPv4 and IPv6 addresses are supported, including scoped IPv6 where applicable.

```sh
python3 -m ramo --temporary demo --manual linkA 192.0.2.1 5001 --manual linkB 192.0.2.2 5002 --partial --hold
```

By default, if any request fails, the SDK closes the other leases opened by that batch. With `--partial` the demo continues if at least one request succeeds. Losing a provider after approval invalidates its blocks. Losing a local interface ends sessions using it. Explicit settings changes still reset all sessions. For an independent revocation test, stop the grant on the provider.

## API

Use `with Client() as client` to close pending requests and grants even after exceptions. Each client owns private stdin and stdout pipes and its own lease table. The default identity is temporary. The SDK stores no keys on disk. Keep the client and all of its handles within the creating process and thread. Use a new client for another caller. The agent serializes commands while monitoring grants independently.

| Call | Behavior |
| --- | --- |
| `client.hardware` | Read a local hardware dictionary without starting discovery. |
| `client.links` | Read local interfaces. Integrated clients see only networks selected in the app. |
| `client.select([link_id], browse=True)` | Enable the selected links. Browsing defaults to off. Close existing leases before changing links. |
| `client.discover(seconds=2)` | List compatible, available targets with `app_version`, `os`, `os_version`, `protocol_version` and `compatible`. Missing details are empty strings. Add `include_incompatible=True` to show other versions without enabling requests. |
| `client.manual(link_id, address, port)` | Prepare a direct target on a selected link. The agent checks local reachability. |
| `client.request(target, terms, verify=compare, accept=review)` | Return one approved lease. Optional `link=` restricts discovery routes. |
| `client.request_many(targets, terms, verify=compare, accept=review, partial=True)` | Request one lease at a time and hold the successful grants together. Pass shared terms or a sequence of terms in target order. |
| `grants.leases`, `grants.failures` | Inspect the original leases and any failed requests as target/error pairs. |
| `client.refresh()`, `client.total_mib`, `grants.total_mib` | Poll the agent for live leases or the current sum of granted MiB. |
| `lease.terms`, `lease.status()` | Inspect terms, trusted and unlimited flags, allocation and route. An unlimited grant reports zero seconds remaining while active. |
| `lease.hardware`, `lease.metrics` | Read the approved provider profile and a tuple of measured route dictionaries. |
| `client.allocate(size, providers, goal="capacity")` | Place one block on one explicitly selected storage lease. |
| `client.schedule(jobs, providers, model=True, cpu=True, local=True, goal="speed")` | After consent, run independent prefix jobs and return an ordered report. |
| `lease.allocate(size)` | Reserve a block on this provider, measured in bytes. Use `block.lease` to identify its owner. |
| `block.write(data)` | Append bytes in order. Only a complete block becomes readable. |
| `block.read(offset=0, size=None)` | Read an exact range. Use `block.chunks()` to limit local buffering to 256 KiB per chunk. |
| `block.release()`, `lease.close()`, `grants.close()` | Free a block, end a lease or close the batch. A block context manager releases on exit. |
| `client.reset()` | End all leases, stop browsing and clear trusted links. Select links again before reuse. |

`Terms(mib=256, seconds=600)` requests memory only. Supported limits are 1–65536 MiB within the current host budget and 1–600 seconds per timed grant. Quota measures permitted bytes. Process overhead can use extra memory and physical residency is not guaranteed. Each allocation must fit on its chosen provider.

Implement `compare(local_fingerprint, provider_fingerprint)` as an explicit user decision on both full fingerprints. Implement `review(requested_terms, offered_terms)` as a separate user decision on reduced memory or duration. Each callback must return the Boolean `True` when invoked. See [verified reconnects](#stay-connected-to-a-trusted-provider). Omitting `accept` declines all reductions. See [the CLI](ramo/__main__.py) for interactive callbacks.

The client refreshes status on every command. There is no automatic replacement, migration or retry. A caller that needs data after a revocation must keep its own copy. A provider can inspect bytes or IDs it receives. Use generated test data and trusted devices.

| Exception | What the caller can do |
| --- | --- |
| `ValueError` | Correct invalid local arguments or select a fresh target. |
| `Declined` | The caller declined verification or an offer. Leave that provider unused. |
| `LeaseEnded` | Discard this lease and all its blocks. The message includes the agent's reason when available. Other providers may still be active. |
| `Unavailable` | Check whether the provider declined, a link disappeared or the agent stopped. |
| `ProtocolError` | Stop and check the matching agent version. |
| `RamoError` | Handle other operation failures such as insufficient provider capacity. Base class for SDK errors other than invalid arguments. |

## Hardware, measured links and placement

Local hardware fields are `os`, `arch`, `threads`, `totalMiB`, `availableMiB`, `cpu` and `gpu`. A provider may share its OS, architecture, logical CPU count and RAM tier after approval. Empty strings or zero indicate unavailable information. An absent profile returns `{}`. Use the approved quota for capacity decisions.

After a data operation, inspect `lease.metrics`. Each measured link includes `link`, `selected`, `samples`, median round-trip time in `rttMs`, `p95Ms` and combined bidirectional throughput in `mibPerSec`. Before measurement, the tuple is empty. The CLI prints resource and route details after the demo.

```sh
python3 -m ramo demo --providers 2 --goal capacity
python3 -m ramo demo --providers 2 --moe --goal throughput --jobs 8
python3 -m ramo local --goal speed --jobs 8 1 2 3
```

With a goal, the memory demo writes and verifies **one** 1 MiB block. The CPU demo schedules eight independent copies of the supplied IDs by default. Change the count with `--jobs`. Omit `--goal` for the original per-provider demo and its `--hold`, `--adaptive` and `--repetitions` options.

| Goal | Storage placement | CPU assignment |
| --- | --- | --- |
| `speed` | Lowest estimated write time | Lowest estimated job cost, favoring local work in near ties |
| `capacity` | Most unused quota | Largest eligible compute budget |
| `throughput` | Balance write cost and quota utilization | Include work already queued on each worker |

Supply a list or tuple of up to eight distinct active leases from this client. Each call uses only the listed providers. A block must fit on one storage lease and stays bound to its owner. Given approved storage grants, the following verifies a small block.

```python
with client.allocate(4, grants.leases, goal="capacity") as block:
    block.write(b"demo")
    assert block.read() == b"demo"
    print(block.lease.status())
```

For scheduling, supply 1–64 independent sequences of 1–64 integer IDs in the range 0–63. Each provider needs a compute lease. Only pass `model=True` and `cpu=True` after explicit permission for both, including local execution. The local worker is eligible by default with a 16 MiB target and 60-second deadline. Pass `local=False` to exclude it, or pass `providers=[]` for local work alone.

```python
report = client.schedule([[1, 2, 3], [4, 5]], compute_grants.leases,
                         model=True, cpu=True, local=False, goal="throughput")
for result in report["jobs"]:
    worker = report["workers"][result["worker"]]
    print(worker["provider"], result["tokens"], result["elapsedNs"])
```

Jobs retain input order and return one prediction per prefix. Each zero-based `worker` points into `workers`. A worker’s `provider` points into the supplied list, with `-1` for local execution. Workers report `budgetMiB`, calibrated `unitNs`, assigned `jobs` and `route`. The top-level report includes `goal`, `setupNs` and `runNs`. Times use nanoseconds. A provider can be excluded if calibration or connection fails. A failed operation does not silently replay your data on another computer.

## Fixed CPU experiment

The two `demo` commands use [the desktop pairing](#use-one-computer-identity). Repeating a benchmark does not require the provider to grant trust again. Each repetition measures the same sequence of 24 synthetic prefixes per plan after warm-up. The SDK rejects a report if any plan's `trials` count differs from the requested repetition count.

```sh
python3 -m ramo local 1 2 3
python3 -m ramo demo --moe --mib 16 --seconds 120 --tokens 1 2 3 --repetitions 3
python3 -m ramo demo --moe --adaptive --mib 16 --tokens 1 2 3 --repetitions 3
```

The CLI asks permission for **Ramo Mini MoE v1**, CPU execution within the displayed budget and optional adaptive placement. GPU execution stays disabled. The model uses deterministic synthetic weights. Inputs are 1–64 integer IDs in the range 0–63. Each prediction is the next ID for one successive prefix. These measurements describe this small CPU experiment only.

- After explicit model and CPU consent, call `client.local(ids, model=True, cpu=True)` for a local prediction. The local request uses 16 MiB and a 60-second deadline.
- For a provider, use `Terms(16, 120, workload="moe", model=True, cpu=True)` after consent. Compute grants require at least 16 MiB. Set `adaptive=True` only with separate permission. Memory and compute grants are mutually exclusive.
- `lease.predict(ids)` requests inference on that provider. `lease.benchmark(repetitions=3)` compares a local worker and that provider using a fixed benchmark sequence independent of `ids`. The report includes verification status, per-plan median and p95 times in nanoseconds, expert hits and the placement decision. Choose 1–20 repetitions. The adaptive trial is optional. When several providers are selected, the CLI benchmarks each pair separately.

## Offline tests

Run from the repository root. The tests use simulated providers and Python-only pipe fixtures. They do not browse interfaces, start Ramo or contact other devices.

```sh
python3 -B -m unittest discover -s sdk/tests -v
```
