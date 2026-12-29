# DeepSeek on a Mac and an AMD Linux PC

The Mac processes layers 0–22. The Linux PC processes layers 23–26, final normalization and token selection. The first target is a Radeon RX 580 with 8 GB of dedicated memory on Debian 13 amd64. The [experimental RX 580 measurements](../RESULTS.md#experimental-middle-layers-on-a-radeon) used a different placement. Validation of the full 23 + 4 split on this card is pending. Windows and the other model formats do not use this path.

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

## What happens during generation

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
