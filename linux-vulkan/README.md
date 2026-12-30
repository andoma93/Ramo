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

The Linux Vulkan worker runs one agent at a time. Each process owns its own GPU cache, so starting a second process could exceed the device's VRAM budget. Other cluster members can work on independent tasks at the same time.

The 0.39.0 package supports split generation. For independent tasks, both computers need a build with agent support, mutual trust and the verified model. The Linux operator must have enabled DeepSeek and GPU use. The requester sends **the tokenized prompt** to the selected computer over the authenticated session. Token IDs can reveal the original text. Send only tasks whose content you can share with that computer.

The Linux agent feeds the prompt and subsequent generated token IDs through local pipes to a helper in `--agent-model` mode. It can generate up to 64 tokens after a prompt of up to 448 tokens. The PC runs the entire sequence without a network round trip per token. This can improve throughput across independent jobs when the PC can finish its assignment before the Mac would have completed the queue alone. Measure the complete batch, including setup.

The local supervisor can reuse a healthy helper for a new independent task on the same verified model. A reset clears the attention history, mapped activation buffers, routing state and position. The worker keeps verified weights that fit the current GPU budget. The three-byte reset payload contains `0x52` and the next prompt length minus one as a little-endian uint16 (0–447). Like initialization, it uses a little-endian uint32 length prefix and expects a framed one-byte success reply. Only the local full-model pipe accepts this command. A split generation cannot reset its sequence.

Each token starts with a single 4 KiB embedding read. Layer zero has a dense feed-forward block. Layers 1–26 select six routed experts per layer and include the shared branch. All weights come from the same four verified read-only files. The helper loads projections on demand and keeps a private attention cache. The GPU weight budget is still at most 5 GiB. If the dense matrices and output head (2,101.5 MiB) do not fit alongside the active experts, the full-model worker can evict and reload dense matrices. SSD bandwidth and cache misses can dominate the runtime. No command, tool or local file path is accepted from the requester.

The full-model helper groups up to eight prompt positions whose predictions are discarded. It processes the group one layer at a time so nearby tokens can reuse expert weights before moving to the next layer. Within each layer, attention still sees tokens in order. A prompt-only marker acknowledges acceptance of a row. The helper finishes any partial group before the first prediction and processes each generated token separately. Reset clears buffered rows as well as attention history. This optimization does not apply to split generation. The 60-second timeout still covers each helper exchange, including the frame that processes a group.

## What happens during split generation

- Both computers read their own checkpoint. The provider receives a 4 KiB BF16 activation per position over the existing authenticated channel. Intermediate values can reveal information about the prompt. The provider returns a token ID or the prompt-only marker. The PC never accepts a path, shader, download address or executable from the requester.
- The local helper accepts only four verified read-only shard descriptors and a bounded binary protocol. It checks the exact pinned safetensors headers, tensor shapes and offsets. It runs under the desktop user as a supervised subprocess. Its Linux permissions differ from the macOS app sandbox.
- The Vulkan kernel stores two BF16 values per 32-bit word and accumulates matrix-vector products in FP32. The GPU executes attention projections, router projection, routed and shared expert projections and the output head. The CPU handles the remaining operations, including KV state, rotary embeddings, attention scores and routing decisions. A 64-lane subgroup path can reduce on capable hardware. A portable reduction works on other supported devices.
- After routing, up to three readers issue positional reads for just the missing projections of six experts, at most 99 MiB at a time. Shared expert computation can overlap these reads. The helper keeps dense matrices and the active six experts, and favors recently reused routed projections over one-time reads when space is tight. Reuse credits decay every 16 routing groups. All read buffers are local to the grant.
- The 2 GiB process limit and the GPU allocation are separate. Device weights are capped at 5 GiB with a reserve of at least 768 MiB or one eighth of the GPU heap, whichever is greater. Allocation failure, host pressure, a lost session or revocation stops work. The maximum routed set for four layers is 4,224 MiB. Dense matrices and the head add about 638 MiB. During idle intervals in an approved request, Ramo stages dense projections and the output head. It also preloads routed weights if the entire assigned stage fits the current budget. This can move work earlier and read some unused projections. Demand reuses queued reads and takes precedence over new preloads. At most three background reads or one 400 MiB head may overlap demand. The helper releases all cached weights when the request ends. The kernel page cache can satisfy reads without physical disk traffic.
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
