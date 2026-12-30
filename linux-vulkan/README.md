# DeepSeek on a Mac and an AMD Linux PC

Ramo supports two ways to run DeepSeek V2 Lite Chat BF16 on a dedicated AMD GPU under Linux. In a split generation, the Mac processes layers 0–22 and the PC processes layers 23–26, final normalization and token selection. For an independent [agent task](#independent-agent-tasks), the PC runs all 27 layers while the Mac can work on a different request.

The first target is a Radeon RX 580 with 8 GB of dedicated memory on Debian 13 amd64. The [experimental RX 580 measurements](../RESULTS.md#experimental-middle-layers-on-a-radeon) used a different placement. Validation of the full 23 + 4 split on this card is pending. Windows and the other model formats do not use this path.

## Install on the PC

1. Close Ramo. Download [ramo_0.39.0_amd64.deb](https://github.com/andoma93/Ramo/releases/download/v0.39.0/ramo_0.39.0_amd64.deb) and [SHA256SUMS](https://github.com/andoma93/Ramo/releases/download/v0.39.0/SHA256SUMS) from the same release. In their directory, check the package and install it. This updates the copy on the Ramo Debian desktop image. No new USB or OS installation is needed.

   ```sh
   sha256sum --check --ignore-missing SHA256SUMS
   sudo apt install ./ramo_0.39.0_amd64.deb
   ```

   Check that the package itself is listed as OK. The checksum detects corruption. The Linux package is distributed through GitHub Releases and does not use Sparkle.

2. Open **Ramo → Settings → DeepSeek V2 Lite · AMD GPU** in an unlocked graphical session. Use your normal account with a working Secret Service keyring. Choose **Set up…**. This saves permission for the pinned model and GPU. A full local copy needs 29.3 GiB plus 5 GiB free. Use the SSD for the home directory. Ramo checks each file against the [catalog](../agent/modelstore/manifest.json) before inference. No Python installation is needed.
3. Select the local network and choose **Apply**. Ethernet is a good starting point. Check that the automatic budget allows 2048 MiB. Choose **Turn off** to revoke GPU permission. Removing files is a separate action.
4. On the Mac, use **Check for Updates…** to install Ramo 0.39.0 or later. Open **Settings → Cluster models** and enable **DeepSeek V2 Lite · BF16**. Check full fingerprints when [setting up trust](../RESOURCES.md#grant-and-revoke-access) in both directions. Create a cluster containing just the PC for this test. **Ask a question** and [OpenCode](../integrations/opencode/README.md) both use the selected cluster.
5. For a first check ask a short question. Open **Details**. An initial run can use the Mac alone. A result showing **Vulkan** and 23 local plus 4 remote layers used the PC. Compare the same input on the requesting Mac alone before drawing performance conclusions. Check the placement of each run in **Details**. A working GPU check alone does not demonstrate generation speed or answer quality.

If the setup card is missing, verify the Linux app version and saved identity. If the GPU is unavailable, run `/opt/ramo/_internal/ramo-vulkan --probe` on Debian as your desktop user. It must print `RAMO_VULKAN_OK`. On the Ramo image, **Ramo Hardware Check** shows which GPU the [Mesa RADV driver](https://docs.mesa3d.org/drivers/radv.html) can see. Check access to the render device, AMD firmware, Vulkan 1.1 and VK_EXT_memory_budget. Ramo rejects integrated graphics, software devices and cards without sufficient available memory for this workload. RAM sharing remains independent.

## Independent agent tasks

The Linux provider uses one Vulkan process with one GPU weight cache. Matching development builds can [run two independent sequences](#continuous-batching) inside that process. Starting a second process could exceed the device's VRAM budget. Other cluster members can work on independent tasks at the same time.

The 0.39.0 package supports split generation. For independent tasks, both computers need a build with agent support, mutual trust and the verified model. The Linux operator must have enabled DeepSeek and GPU use. The requester sends **the tokenized prompt** to the selected computer over the authenticated session. Token IDs can reveal the original text. Send only tasks whose content you can share with that computer.

For a single task in `--agent-model` mode, the Linux agent feeds the prompt and subsequent generated token IDs through local pipes to the helper. It can generate up to 64 tokens after a prompt of up to 448 tokens. The PC runs the entire sequence without a network round trip per token. This can improve throughput across independent jobs when the PC can finish its assignment before the Mac would have completed the queue alone. Measure the complete batch, including setup.

The local supervisor can reuse a healthy helper for a new independent task on the same verified model. A reset clears the attention history, mapped activation buffers, routing state and position. The worker keeps verified weights that fit the current GPU budget. The three-byte reset payload contains `0x52` and the next prompt length minus one as a little-endian uint16 (0–447). Like initialization, it uses a little-endian uint32 length prefix and expects a framed one-byte success reply. Only the local full-model pipe accepts this command. A split generation cannot reset its sequence.

Each token starts with a single 4 KiB embedding read. Layer zero has a dense feed-forward block. Layers 1–26 select six routed experts per layer and include the shared branch. In BF16 mode all weights come from the same four verified read-only files. The helper loads projections on demand and keeps a private attention cache. The GPU weight budget is still at most 5 GiB. If the dense matrices and output head (2,101.5 MiB) do not fit alongside the active experts, the full-model worker can evict and reload dense matrices. SSD bandwidth and cache misses can dominate the runtime. No command, tool or local file path is accepted from the requester.

The full-model helper groups up to eight prompt positions whose predictions are discarded. It processes the group one layer at a time so nearby tokens can reuse expert weights before moving to the next layer. Within each layer, attention still sees tokens in order. A prompt-only marker acknowledges acceptance of a row. The helper finishes any partial group before the first prediction and processes each generated token separately. Reset clears buffered rows as well as attention history. This optimization does not apply to split generation. The 60-second timeout still covers each helper exchange, including the frame that processes a group.

### Continuous batching

The development worker supports two independent slots in `--agent-batch` (BF16) and `--agent-batch-q4` (mixed precision). These modes need matching source builds on both computers. Each slot has a separate prompt buffer, position and attention history. A new task can replace a finished one while the other continues. Both slots visit the same layer before advancing to the next, reusing resident projections when possible. The helper processes up to eight prompt rows in total per step. A slot that's ready to decode can advance while its neighbor is still processing the prompt.

The requester controls stop tokens and refills over the authenticated session. A step takes one round trip with up to two active tokens. Measure network latency as well as the GPU's throughput. Each slot accepts up to 448 prompt tokens. The original profiles allow 64 output tokens. The extended Q4 profile allows up to 512 output tokens with a compatible requester and provider.

After initialization and between active frames, the Linux worker uses idle time to stage the dense projections both slots need in the first four layers. It checks for incoming frames before scheduling reads and again before each upload. A pending frame can use a read already in flight. The worker skips speculative reads of embeddings, routed experts and the 400 MiB output head. It stops warming when the supervisor parks the worker. Step counters exclude idle reads that finished before demand. When a frame waits for an unfinished prefetch, its counters include the projection's bytes once and only the foreground wait time.

The worker stores the existing BF16-rounded keys and values in 16 bits and expands them to FP32 during attention. Both histories together reserve up to 220 MiB for the original context or 439 MiB for the extended context within the same 2 GiB host budget. Device weights share the existing 5 GiB ceiling. Each slot reset clears its own attention and buffered rows, and clears shared activation scratch space. Both slots reset before the helper can be reused on a new grant.

The private supervisor pipe uses little-endian integers and a uint32 payload length. The initialization payload is `04 00 1b 00 02` in hex for 512 positions or `04 00 1b 00 04` for 1024 positions. Only `--agent-batch-q4` accepts the larger context. The success response is one byte, `01`. Each subsequent request holds two six-byte records in slot order.

| Field | Type | Meaning |
| --- | --- | --- |
| Skip | uint16 | Set to prompt length minus one (0–447) for a fresh slot, or 65535 to continue |
| Token | uint32 | Advance the slot with ID 0–102399, or 4294967295 to leave it idle |

Each 25-byte response contains `01`, two uint32 predictions in slot order, uint64 bytes requested and uint64 microseconds blocked waiting for reads. The prediction is 4294967295 for a skipped or idle slot. The two counters cover the whole step, including reads served by the OS page cache. They exclude GPU execution and upload time. Use the operating system's disk counters to measure physical SSD traffic separately.

### Optional Q4 routed experts

The experimental OpenCode model `worker-deepseek-v2-lite-chat-mixed-q4` uses locally converted routed experts on Linux and the original BF16 weights on the Mac. The extended `worker-deepseek-v2-lite-chat-q4` profile uses the same Q4 format on both computers. Compare the cluster with the Mac running the same profile to isolate the benefit of distribution. Precision can change predictions. Use the BF16 model for comparisons that require the original weights.

The full Q4 worker runs all six routed experts in one compute submission per layer. Gate and up projections, SiLU, down projections, weighting in router order and the final addition to the shared row use device-local scratch space. A lookup table covers all BF16 gate values to preserve the host rounding sequence. The host now exchanges 24,600 bytes of activations per routed branch, down from 158,720 bytes. This excludes weights, the router, the shared branch, attention and KV history. Those parts still need host coordination.

Packed cache misses share the original 16 MiB staging buffer. Up to nine complete projections fit at once. The last batch joins the next compute submission behind a transfer barrier. Changing or dropping a slot invalidates its pending copy. A reset clears the temporary activations and preserves only model data and the lookup table. The weight ceiling remains 5 GiB.

Run `dist/ramo-vulkan --probe-resident` for a byte comparison against two full-sized groups on the same GPU. The normal `--probe-q4` also checks this path when enabled. A failed Q4 probe excludes that capability. The original BF16 worker can still run independently. For a diagnostic build of the [two-submission path](../integrations/opencode/LAN_BENCHMARK.md#grouped-projections-on-the-rx-580), use `RAMO_VULKAN_Q4_HOST=1 sh linux-vulkan/build.sh dist-host test`.

When a new projection evicts one of the same size and format, the worker can upload it to the existing Vulkan buffer and reuse its descriptor. The entire previous projection is overwritten after pending GPU operations finish. When the live budget shrinks, the worker frees allocations until its cache fits.

Only the routed expert projections use four-bit codes. Each 32-value group stores 16 bytes of codes and a BF16 base and scale, 20 bytes in total instead of 64. The Vulkan worker keeps this representation from disk through the PCIe transfer and in GPU memory. Each projection miss requires 68.75% fewer bytes to read and upload. A packed projection reserves 1.75 MiB of GPU memory after alignment, down from 5.5 MiB.

The shader reconstructs each weight pair, rounds to BF16 and accumulates the products in FP32 in the same order as the BF16 path. The Q4 worker and `--probe-q4` compare a small packed matrix against a CPU-expanded copy on the selected GPU. The router, shared experts, attention, dense layers, embeddings and output head remain BF16. Keep all four original shards. The additional file takes 8.38 GiB and needs a further 5 GiB free during setup.

After verifying the files on a host with less than 40 GiB of physical RAM, the Q4 helper asks Linux to release clean cached pages for the original routed projections only. The original files stay intact. Linux can ignore this hint. The helper leaves the dense weights and other files alone.

On Linux, build the matching [agent and desktop from source](../desktop/README.md#run-from-source). Use the [build dependencies below](#test-and-reproduce) and Python 3.11 or later for this one-time conversion. Run the following in the repository root as the provider user. Set `RAMO_TEST_DEEPSEEK` to the existing verified checkpoint directory. Choose a new absolute `RAMO_DEEPSEEK_Q4_DIR` outside that directory.

```sh
sh linux-vulkan/build.sh dist
export RAMO_DEEPSEEK_Q4_DIR="$HOME/.ramo-deepseek-q4"
python3 -IB linux-vulkan/verify-agent.py --checkpoint "$RAMO_TEST_DEEPSEEK" \
    --pack-q4 dist/ramo-pack-q4
```

The script checks every catalog file against the pinned sizes and SHA-256 digests, then passes the same four open shard descriptors to the converter. It creates a private directory (0700) and publishes `deepseek.q4` (0600) only after a complete write. It refuses to overwrite an existing file.

Start the Linux agent with the same `RAMO_DEEPSEEK_Q4_DIR` environment variable. A service needs this setting in its own environment. The agent checks the [pinned size and digest](../agent/modelstore/q4.go) before passing the derived file on descriptor 7. The existing GPU permission, model permission and mutual trust still apply. To stop offering Q4, unset the variable and restart the agent.

## What happens during split generation

- Both computers read their own checkpoint. The provider receives a 4 KiB BF16 activation per position over the existing authenticated channel. Intermediate values can reveal information about the prompt. The provider returns a token ID or the prompt-only marker. The PC never accepts a path, shader, download address or executable from the requester.
- The local helper accepts only four verified read-only shard descriptors and a bounded binary protocol. It checks the exact pinned safetensors headers, tensor shapes and offsets. It runs under the desktop user as a supervised subprocess. Its Linux permissions differ from the macOS app sandbox.
- The BF16 Vulkan kernel stores two BF16 values per 32-bit word and accumulates matrix-vector products in FP32. The GPU executes attention projections, router projection, routed and shared expert projections and the output head. The CPU handles the remaining operations, including KV state, rotary embeddings, attention scores and routing decisions. A 64-lane subgroup path can reduce on capable hardware. A portable reduction works on other supported devices.
- After routing, up to three readers issue positional reads for just the missing projections of six experts, at most 99 MiB at a time. Shared expert computation can overlap these reads. The helper keeps dense matrices and the active six experts, and favors recently reused routed projections over one-time reads when space is tight. Reuse credits decay every 16 routing groups. All read buffers are local to the grant.
- The 2 GiB process limit and the GPU allocation are separate. Device weights are capped at 5 GiB with a reserve of at least 768 MiB or one eighth of the GPU heap, whichever is greater. Allocation failure, host pressure, a lost session or revocation stops work. The maximum routed set for four layers is 4,224 MiB. Dense matrices and the head add about 638 MiB. During idle intervals in an approved request, Ramo stages dense projections and the output head. It also preloads routed weights if the entire assigned stage fits the current budget. This can move work earlier and read some unused projections. Demand reuses queued reads and takes precedence over new preloads. At most three background reads or one 400 MiB head may overlap demand. A suffix worker releases its weights when the request ends. A full-model agent can retain them for up to 60 seconds. The kernel page cache can satisfy reads without physical disk traffic.
- This is a two-computer path. There is no third simultaneous stage. A decode token depends on the preceding result. Streaming improves capacity but is sensitive to SSD speed, cache misses and PCIe transfers.

## Test and reproduce

For Debian 13 x86-64, use a C++20 compiler and development packages. From the repository root run the following. The second command explicitly tests Mesa software rendering in an isolated CPU-only environment and checks that the production probe refuses it.

```sh
sudo apt install build-essential libvulkan-dev mesa-vulkan-drivers glslang-tools nlohmann-json3-dev libssl-dev
sh linux-vulkan/build.sh dist test
```

For a normal build including on a real GPU, use `sh linux-vulkan/build.sh dist` without `test`. The output must reside next to the Linux agent. The software test executable is temporary and never packaged. On a PC with hardware acceleration, run the production probe. The [desktop build](../desktop/README.md#package-and-verify) packages the helper.

### Verify an independent agent

With Python 3.11 or later and the complete local checkpoint, set `RAMO_TEST_DEEPSEEK` to the directory containing the four safetensors files and metadata. The [offline verifier](verify-agent.py) hashes the catalog files before passing their open descriptors to the helper. It checks every prompt-only marker and feeds each generated prediction back into the model. Start with the short public prompt. Omit `--case 0` to check all three prompts against the Metal reference.

```sh
python3 -IB linux-vulkan/verify-agent.py --helper dist/ramo-vulkan --checkpoint "$RAMO_TEST_DEEPSEEK" --case 0
```

Add `--reset` to test consecutive resets before the first token and replay the first prompt after the other selected cases in the same process. With `--case 0 --reset`, both passes must match all 15 positions. With `--reset` alone, the order is 0, 1, 2, 0. The test exercises consecutive resets between prompts.

For a full lifecycle check on Linux amd64, point `RAMO_TEST_VULKAN_DIR` at the absolute directory containing the matching `ramo-agent` and `ramo-vulkan` binaries and `RAMO_TEST_CLUSTER_ROOT` at the private directory containing the verified DeepSeek model. From `agent`, run `go test -count=1 -timeout 15m -v -run '^TestVulkanOfflineWarmAgent$' .`. Two independent TLS grants must produce the expected public tokens with the same helper. Disabling the test model must then stop that helper.

In the isolated software test environment, exporting `RAMO_TEST_DEEPSEEK` before `sh linux-vulkan/build.sh dist test` enables all three full-model cases on Mesa. The default tests require no model. Timings from this verifier start after initialization, exclude network and verification, and measure only the selected machine.

On Debian amd64 with Mesa llvmpipe and a 768 MiB weight cache, the full model matched all 58 prompt-only markers and all 24 greedy token IDs across three public prompts. This checks local generation from token IDs. Performance on a physical RX 580 and the time to finish a distributed batch require separate measurements.

### Verify a split generation

The offline reference comparison on an M5 used the same pinned checkpoint for Metal and an isolated x86-64 Linux worker with Mesa software Vulkan. The three public prompts produced 15, 36 and 31 input rows, including eight predictions per case. All 82 replies matched, including 24 greedy token IDs. This compares the same input rows and does not establish parity on all prompts or on a physical RX 580. A separate Linux TLS loopback run used a test-only software worker, checked 12 replies and revoked the model. A physical RX 580 run with this complete stage, subgroup path and measured Ethernet link remains open.

To generate private regression data on a Mac, use the [MLX test dependencies](../macOS/Tests/LargeStageTests.py), Python 3.11 or later, the packaged Metal helper and a full verified checkpoint. Choose a new output directory outside the checkout. The command creates case0, case1 and case2 input and expected files. Keep them private.

```sh
python3 macOS/Tests/VulkanReference.py --helper "$RAMO_TEST_EXPERT" --checkpoint "$DEEPSEEK_BF16" --out "$REFERENCE"
```

To test on an approved Linux machine, set `RAMO_TEST_VULKAN_DIR` to the release directory containing the agent and helper, `RAMO_TEST_CLUSTER_ROOT` to the private parent of the model directory, and `REFERENCE` to the reference directory. Use absolute paths. The test only uses the local model and temporary peers.

```sh
cd agent
for n in 0 1 2
do
    RAMO_TEST_VULKAN_TRACE="$REFERENCE/case$n.input" \
    RAMO_TEST_VULKAN_EXPECTED="$REFERENCE/case$n.expected" \
    go test -count=1 -timeout 15m -v -run '^TestVulkanOfflineSuffix$' . || exit 1
done
```

### Cache budget experiment

For the three reference sequences above, the software test executable was built twice. The stock software limit is 768 MiB. For the second run only, the test device's limit in `Context::available()` was changed to 5,120 MiB on a software heap of 11.78 GiB. Both runs started a fresh helper per sequence, fed the same little-endian frames on stdin and compared stdout byte-for-byte against the Metal transcript. The standalone test used host memory to simulate VRAM. It was separate from the 2 GiB production host grant.

| Case | Positions | Bytes requested with 768 MiB | Bytes requested with 5 GiB |
| --- | ---: | ---: | ---: |
| 0 | 15 | 5,375,041,536 | 3,246,956,544 |
| 1 | 36 | 9,279,414,272 | 3,662,192,640 |
| 2 | 31 | 7,687,675,904 | 3,748,700,160 |

Increasing the cap reduced logical weight reads from 20.81 to 9.93 GiB across these cases, a 52.3% reduction. No projection was evicted at the higher cap. These counters count bytes requested by the weight loader, including dense weights. They exclude initial file verification. File cache effects, actual drive traffic, physical VRAM availability and generation time need separate measurements.
