# Cluster models · 0.39.0 desktop preview

## Ask on this Mac

On Apple silicon with macOS 15 or later, enable a model in **Settings → Cluster models**, prepare it and choose **Ask**. Keep discovery active on a selected network. A peer can be offline. With normal memory pressure and at least 4 GiB above the host reserve, Ramo can use two local workers. DeepSeek uses 15 layers followed by 12, balancing active weights and the output projection. Both workers read the same verified files. The first verification after a restart can add seconds.

## Use a Linux PC for DeepSeek

With Ramo 0.39 on both computers, the requester can be an Apple silicon Mac and the provider a [Linux PC with a supported dedicated AMD GPU](linux-vulkan/README.md). Select DeepSeek V2 Lite Chat BF16 on both. The Mac runs 23 layers. The PC runs the final four layers and the output head with a separate 2 GiB RAM limit and up to 5 GiB of GPU weight storage. The PC streams missing projections from local files and retains them within a grant. The 8-bit Qwen path supports one or two Macs.

## Ask a question on two Macs

The app can run one model across two Apple silicon Macs with macOS 15 or later. Each Mac keeps a verified copy on disk and reads the layers it needs. The two models below each exceed 24 GiB in their original file formats. They trade disk space and read time for a smaller active memory footprint.

| Model | Disk per Mac | Layers | Catalog ID |
| --- | ---: | ---: | --- |
| [Qwen3 30B A3B Instruct 2507, 8-bit](https://huggingface.co/mlx-community/Qwen3-30B-A3B-Instruct-2507-8bit/tree/cc56d334b04419b9178729f2ced9e4003f18073b) | 30.2 GiB | 48 | `qwen3-30b-a3b-instruct-2507-8bit` |
| [DeepSeek V2 Lite Chat, BF16](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/tree/85864749cd611b4353ce1decdb286193298f64c7) | 29.3 GiB | 27 | `deepseek-v2-lite-chat-bf16` |

1. Install Ramo 0.39.0 on both Macs. [Set up a cluster](RESOURCES.md#create-a-cluster) on the requesting Mac. A provider needs at least **2 GiB** of available sharing capacity.
2. On each Mac open **Settings → Cluster models** and choose the same model. **Set up…** downloads missing files when you confirm. **On this Mac** only means the expected files and sizes are present. Choose **Enable… → Enable & verify** to verify them before use. Keep an additional 5 GiB free. For an external checkpoint, open the model’s options, enable it, then import the folder. Ramo checks its content and keeps a private copy.
3. Choose **Ask a question** on the home screen or **Ask** next to the model. Enter a short question and choose **Ask**. **Stop** ends the run. Open **Details** after generation to see the layer split and timing.

No Python environment, SDK switch or central server is needed for this path. Model permission is saved for the selected revision. An enabled model can be prepared on demand. A trusted computer cannot enable a new model for you. Downloads are direct from Hugging Face. Check the upstream model terms before enabling. Ramo includes no model weights or upstream Python code.

### Automatic routing

The app and OpenCode consider this Mac and up to one eligible member of the active cluster per answer. A member must have mutual trust, a compatible GPU, the enabled model and at least 2 GiB available. Ramo checks each checkpoint before inference. **Details** shows where the answer ran and separates the first token from later generation speed.

When local execution fits, the first answer normally measures the local baseline. A prepared member can get a subsequent request if the round trip is small compared with the work it can take over. Ramo estimates total time from startup, input length and the reply limit. A measured remote path needs a predicted advantage above 5% to replace the local path. This is an estimate. A first trial can be slower, particularly with cold caches. Recent timings stay in memory for up to 15 minutes per model and discovery instance. They contain no prompt or response. A failed path loses priority for 45 seconds. If local execution cannot fit, Ramo can use a cluster member for capacity.

Ramo can try a different eligible option during setup. Once a worker starts the question, an interruption ends the request. The app never replays the prompt automatically. The provider can see intermediate values when selected, including during a first trial. Only include trusted computers in the cluster.

### Connections

On a new installation Ramo browses eligible local networks. Review the selection on both Macs. Your saved choices take priority when you reopen the app. A trusted computer still needs an enabled model and enough free memory.

Ramo measures latency and transfer rate on verified routes. When two different links are competitive and there are enough prompt rows to recover connection setup costs, both can carry distinct positions in parallel. The provider processes them in sequence to preserve attention state. Later reply tokens depend on each previous result and use the preferred link. With a much slower backup, an older peer or a short prompt, a single link can be faster. On one link, a window of up to eight known prompt positions can overlap computation and transfer. The last prompt row and each generated token wait for a verified reply. **Details** shows which paths were used.

### What runs where

Ramo verifies the peer over TLS, compares live routes and divides consecutive layers according to each computer's RAM tier. With a 24 GiB requester and a 16 GiB provider, the default split is 29 + 19 layers for Qwen and 16 + 11 for DeepSeek. Each process separately checks for 2 GiB of headroom above the larger of 2 GiB and one eighth of physical memory. A fixed process budget, live memory pressure and the provider's limit apply throughout the run. Clean file cache and operating system overhead are separate.

The requester tokenizes the question and computes the earlier layers. [OpenCode](integrations/opencode/README.md) can also send a short text conversation. The provider computes the remaining layers and returns a token ID. Both keep their own attention cache, prioritize dense weights and reuse selected experts when space permits. While reading the prompt, the requester can prepare the next position while the provider finishes the previous one. The provider skips output projection for intermediate prompt positions. Generating the next reply token depends on the preceding result.

One 4 KiB intermediate row goes to the provider per position. **Treat these values as sensitive.** They can reveal prompt information. Raw question text, weights, file paths and tokenizer templates stay off the peer link. Quitting, revoking trust, disconnecting the selected network or disabling the model interrupts the session. A new question starts with fresh context.

This capacity preview supports greedy generation, up to 448 input tokens including formatting and 64 reply tokens. It does not guarantee a speedup over a smaller local model. Time to first token includes preparation and setup. The later rate counts generated tokens after the first. Disk speed, cache pressure and the link all affect the result.

## Smaller models and benchmarks

Expand **Smaller models & benchmarks** to find the previous 4-bit checkpoints. The [offline Qwen benchmark](macOS/QWEN_BENCHMARK.md) runs in the app. The separate experiments that select individual 4-bit expert rows require the development runner on the requester. The public SDK release does not include that runner.

| Model | ID | Disk per Mac | Routed layers | Max resident selection per grant |
| --- | --- | ---: | --- | --- |
| [Qwen3 30B A3B 4-bit](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit/tree/d388dead1515f5e085ef7a0431dd8fadf0886c57) | `qwen3-30b-a3b-4bit` | 17,190,783,781 bytes | 0–47 | 128 rows, 324 MiB |
| [DeepSeek V2 Lite Chat 4-bit](https://huggingface.co/mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx/tree/a33a8ad64477b9ca7a65b6dc1d8c06c997f87216) | `deepseek-v2-lite-chat-4bit` | 8,844,785,598 bytes | 1–26 | 64 rows, 297 MiB |

DeepSeek 4-bit expert placement is experimental. The manifest, file metadata, FP16 worker math and router integration have checks. Full checkpoint generation and cross-device numerical parity are pending. Its dense first layer and shared experts stay local. Model terms apply separately to the weights. Ramo distributes no weights.

The [embedded catalog](agent/modelstore/manifest.json) pins repositories, revisions, names, exact lengths and SHA-256 digests. Both computers need the same quantization and revision. A model name alone cannot identify compatible rows. No peer can submit a URL, a filesystem path or executable code.

### Set up 4-bit expert experiments

1. Build the [Mac app](README.md#mac-app) from this source on Apple silicon with macOS 15 or later. Run only one copy per computer. Follow [the pairing instructions](sdk/README.md#use-one-computer-identity). On the provider, trust the requester, select the network and check that at least 384 MiB is available. On the requester enable **SDK & benchmarks**. Select one link with only the intended provider visible for this example.
2. On each Mac open **Cluster models…** and enable **one** model. Review the size and access before confirming. This grants permission for that exact revision to the integrated SDK and trusted computers. It persists across launches. Computer trust alone cannot enable a download.
3. If you have the exact checkpoint, choose **Import…** and select its local folder. This makes an independent, verified private copy. The source remains untouched. Use regular files without links. A failed import has no network fallback. Otherwise use **Prepare now** or let the first catalog request start preparation on both computers. Leave room for missing files plus 5 GiB free.

On a Mac offering at least 4,096 MiB, enabling and preparing Qwen3 also lets trusted computers start the [paired public benchmark](macOS/PAIRED_BENCHMARK.md) without a separate approval. This applies to existing trusted computers after upgrading to 0.32.0.

### Privacy and limits

- Each Mac contacts Hugging Face and its CDN directly for missing or damaged assets. This reveals the requested repository and the requesting IP to those services. Only model data is fetched. Once prepared, the model works offline over the local link. There is no Ramo download or inference server.
- Downloads use private temporary files, check the hash before publication, and keep completed shards for retry. A failed or cancelled preparation needs a local retry. Verification runs again on first use after an agent restart. During a process, the store checks file identity, size and timestamps and opens verified descriptors for the provider.
- **Cancel** or disabling a model stops catalog access and closes integrated SDK sessions. Disable the model before **Remove files…**. Removal applies to Ramo's private copy. Revoking a computer's trust ends its access. Neither action can recall inputs already disclosed. Hidden states and routing can reveal prompt information.
- The provider reads selected tensor planes locally and streams them through bounded IPC frames to the sandboxed worker. The sandbox receives no model path. The requester retains its own local model and may already have the same expert cached. The sharing quota covers the provider's runtime and memory margin. Disk space and file cache are distinct from the explicit weight reservation.
- In the sparse path, multi-position prefill stays local. Single positions, including the last prompt position, use the split. Each participating layer sends a 4,096-byte activation and slot indices. The peer returns 4,096 bytes per selected route. This preserves the local reduction order and can cost more traffic than returning a single reduced vector. Missing peers or changed permissions stop the run.
