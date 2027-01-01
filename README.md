<h1 align="center">
  <img src="brand/Mark.png" width="72" alt=""><br>
  Ramo
</h1>

<p align="center">
  <strong>Run local AI across the computers you already own.</strong><br>
  Share RAM across macOS, Linux and Windows. Run Qwen or DeepSeek from your Mac.
</p>

<p align="center">
  <a href="https://github.com/andoma93/Ramo/releases/tag/v0.39.0"><strong>Download v0.39.0</strong></a> ·
  <a href="#desktop-demo">Try it without a model</a> ·
  <a href="integrations/opencode/README.md">OpenCode</a> ·
  <a href="sdk/README.md">Python SDK</a> ·
  <a href="RESULTS.md">Benchmarks</a>
</p>

<p align="center">
  <img src="brand/DeepSeek.svg" width="100%" alt="DeepSeek V2 Lite example. An Apple silicon Mac runs the first 23 layers and sends a 4 KiB activation per position to a Linux PC. The PC runs the final 4 layers and returns the next token ID.">
</p>

Put a spare gaming PC to work alongside your Mac. With DeepSeek V2 Lite, the Mac can run the first 23 layers and a Linux PC can run the last four with its AMD GPU. Each machine reads its own model files, so the Mac sends just **4 KiB of intermediate data** per position and gets a token ID back during generation.

Ramo connects peers directly over Wi-Fi, Ethernet or Thunderbolt IP. Any computer can create a cluster. **No account, central server or relay.** Once the model files are verified, generation works on your local network without internet access.

## Download

**Developer preview · protocol v3.** Install the same version on both computers. You can also start with one Mac.

| Platform | Download | What you can do |
| --- | --- | --- |
| Apple silicon · macOS 14+ | [Mac app](https://github.com/andoma93/Ramo/releases/download/v0.39.0/Ramo-0.39.0-arm64.dmg) | Share RAM and try CPU jobs. On macOS 15+, run Qwen or DeepSeek with Metal and connect OpenCode. |
| Debian 13 · x86-64 | [Debian package](https://github.com/andoma93/Ramo/releases/download/v0.39.0/ramo_0.39.0_amd64.deb) | Share RAM, try CPU jobs and optionally run [DeepSeek layers on an AMD GPU](linux-vulkan/README.md). |
| Linux · x86-64 | [Desktop archive](https://github.com/andoma93/Ramo/releases/download/v0.39.0/Ramo-0.39.0-linux-x64.tar.gz) | Use the [Linux desktop](desktop/README.md) with an unlocked session and a keyring for saved trust. |
| Windows 11 · x64 | [Desktop archive](https://github.com/andoma93/Ramo/releases/download/v0.39.0/Ramo-0.39.0-windows-x64.zip) | Join a cluster, share RAM and run the CPU trial. |

[Checksums](https://github.com/andoma93/Ramo/releases/download/v0.39.0/SHA256SUMS) · [Build on Mac](GUIDE.md#build-on-a-mac) · [Build on PC](desktop/README.md#run-from-source) · [Install Debian from USB](linux-live/README.md) · [Update Ramo](GUIDE.md#updates)

### Mac app

Drag **Ramo** to **Applications**, eject the disk image and open the installed copy. macOS may block this ad hoc signed, unnotarized preview. Allow local network access and review **Settings → Networks**. On a PC, [follow the desktop setup](desktop/README.md#start-a-cluster).

> [!IMPORTANT]
> Discovery and sharing run together on selected networks. New installations select eligible local links. If upgrading from 0.37 or earlier, review your networks and [saved trust](RESOURCES.md#grant-and-revoke-access) first. Previously trusted computers can request work even on links you used only for discovery.

## Desktop demo

Start on a Mac with a second computer on the same trusted network. You can verify a real memory transfer without Python or a model download.

1. **Pair once.** Choose **Pair** under **Nearby**. Compare the full fingerprints on both screens. For automatic access, [trust the requesting Mac](GUIDE.md#desktop-demo) on the other computer, then choose **Trust until revoked** on the Mac.
2. **Create your cluster.** Choose **New cluster**, name it, select the other computer and click **Create & use**. Offline members rejoin when available.
3. **Test the connection.** Expand the member list, select **Borrow 1 MiB**, then **Test memory**. Look for **1 MiB verified byte for byte**. Choose **Stop** to release it.

<details>
<summary>See the Mac app with a sample cluster</summary>

<img src="brand/Cluster-Example.png" width="720" alt="Example Mac home screen with the Studio cluster, one member online, DeepSeek V2 Lite and the Ask a question button.">

</details>

## Ask your first question

On an Apple silicon Mac with macOS 15 or later, keep a trusted network selected. Start locally or enable the same model on each participating computer. Each needs its own verified copy **plus 5 GiB of free disk space**.

| Model | Disk per computer | Where an answer can run |
| --- | ---: | --- |
| DeepSeek V2 Lite Chat · BF16 | 29.3 GiB | One Mac, two Macs, or a Mac with a [Linux AMD Vulkan provider](linux-vulkan/README.md) |
| Qwen3 30B A3B Instruct 2507 · 8-bit | 30.2 GiB | One or two Macs |

1. On the Mac, open **Settings → Cluster models**. Choose **Set up… → Enable & prepare** to download from Hugging Face, or [import an existing checkpoint](CLUSTER_MODELS.md#ask-a-question-on-two-macs). On Linux, use **Settings → DeepSeek V2 Lite · AMD GPU**. Wait for verification.
2. Choose **Ask a question**. Try “Why can a second GPU make one answer slower?”
3. Open **Details** to see which computers and links ran the request, how long the first token took and how fast the rest arrived.

Prefer a terminal? [Use the OpenCode profile](integrations/opencode/README.md) for short text questions. Both interfaces currently accept up to **448 input tokens** including formatting and **64 reply tokens**. The Ramo agent in OpenCode cannot run tools or read files.

### Give each computer its own task

**[Ramo Agents](integrations/opencode/AGENT_TASKS.md) · source preview.** Ask one agent to look for a bug while another suggests a test. Run [up to eight OpenCode subagents in parallel](integrations/opencode/AGENT_TASKS.md#run-independent-opencode-subagents), submit a batch of independent questions, or choose `ramo-team` in OpenCode for two perspectives and a final answer on your Mac. Ramo can run two tasks per Apple silicon Mac or compatible Linux Vulkan worker. It considers memory headroom, GPU capabilities, weight reads and recent timings. Each worker needs a verified copy of its model and can read its task. When memory permits, workers keep weights ready for up to a minute between tasks. Each task starts with a fresh context. The 0.39.0 downloads predate this feature.

**[Qwen Coder in OpenCode](integrations/opencode/QWEN_CODER.md) · source preview.** Choose `ramo-coder` (7B) or [`ramo-qwen35` (9B)](integrations/opencode/QWEN_CODER.md#use-qwen35-9b) for text-only coding tasks with up to 512 reply tokens. Ramo places independent requests on your Mac and trusted Linux AMD computers as GPU slots become free. Each selected computer runs the same full model and can read its task. The [benchmark](integrations/opencode/QWEN_CODER.md#measure-correct-answers-per-minute) compares correct answers per minute with the same model on the Mac alone.

**Longer OpenCode tasks.** Try [4-bit DeepSeek experts on both machines](integrations/opencode/AGENT_TASKS.md#longer-answers-with-q4) for up to **512 reply tokens per subagent**. The original weights stay in place. Use the [matched trial](integrations/opencode/LAN_BENCHMARK.md#compare-longer-q4-replies) to check whether a second machine saves time on your tasks. The [coding benchmark](integrations/opencode/QUALITY.md) checks each answer against seven cases and reports how many tasks each setup solves per minute. Each computer needs 8.38 GiB of extra storage for the compressed experts.

## When does a second computer help?

A cluster can include **up to eight trusted peers**. A memory job can use several. Standard generation uses the Mac alone or the Mac plus **one** compatible peer with at least 2 GiB available to share.

- **When memory is tight**, a peer can take part of the model. On Linux, the Vulkan worker streams missing experts from local storage and caches up to 5 GiB of weights in GPU memory.
- **When speed matters**, Ramo normally measures a local answer first. Once both routes have timings, a switch to the peer needs a predicted saving above 5% for the whole answer. A first trial can be slower.
- **When two links are useful**, Ramo can send different parts of the prompt over both. Reply tokens depend on each other and use the preferred link.

In an [experimental M5 + Radeon RX 580 test](RESULTS.md), the first token arrived sooner on average, but the Mac alone finished eight tokens sooner. That experiment moved three middle layers. The released 23 + 4 split still needs a full hardware comparison. [How routing works](CLUSTER_MODELS.md#automatic-routing) · [Network measurements](TRANSPORT.md)

## What you share

Ramo allocates temporary blocks for participating apps. Your operating system still sees the same amount of RAM. Ramo allocates on demand and can stop work under memory pressure. The default **Medium-high** risk allows up to 85% of the [available memory after a system reserve](RESOURCES.md#choose-a-limit).

**Trust persists until revoked** and covers all supported Ramo workloads within local limits. Each computer separately enables model revisions. During split generation the prompt stays on the Mac, though intermediate values can reveal prompt information. Independent agent tasks share the full prompt as readable token IDs, including any history or text you include. Use trusted computers and non-sensitive inputs.

**Stop** ends a session. Removing a member changes routing. To end future access, [revoke trust on the provider](RESOURCES.md#grant-and-revoke-access).

## Build with Ramo

Try the two-peer simulation from a source checkout with stable Rust. It verifies a transfer and revokes access during a simulated outage. It opens no sockets.

```sh
cargo run --offline --locked --example peers
```

| I want to… | Start here |
| --- | --- |
| Borrow memory from Python | [SDK and CLI](sdk/README.md) · [Two-computer trial](sdk/PEER_TRIAL.md) |
| Connect an application | [OpenCode and local chat endpoint](integrations/opencode/README.md) · [Python model server](sdk/API.md) |
| Explore inference | [Model catalog](CLUSTER_MODELS.md) · [MLX and llama.cpp](MODELS.md) · [GPU experiments](linux-vulkan/README.md#test-and-reproduce) |
| Understand the system | [Desktop guide](GUIDE.md) · [Architecture](ARCHITECTURE.md) · [Protocol](agent/README.md) · [Memory and trust](RESOURCES.md) |
| Help improve Ramo | [Contributing](CONTRIBUTING.md) · [Roadmap](ROADMAP.md) · [Validation](VALIDATION.md) · [Report a security issue](SECURITY.md) |

## License

[MIT](LICENSE). Ramo ships without model weights. [Model terms](CLUSTER_MODELS.md) and [third-party licenses](GUIDE.md#third-party-software) apply separately.
