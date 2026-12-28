# Cluster models · 0.32.0 desktop preview

Two Macs can keep the same verified checkpoint on disk and exchange a list of expert coordinates. A provider reads the selected rows into its local Metal worker. The requester runs the other routes, keeps attention and the KV cache local, and restores router order before applying the original weights and reduction.

**Desktop preview.** The app manages model permissions, downloads, imports and removal. Distributed computation requires the development SDK on the requester. The public SDK in this tag does not include the experimental checkpoint runner. Use the same source revision on both Macs. Released builds through 0.26.0 lack this workload. Existing local runs and older upload-based experiments are unchanged. The new path never falls back to uploading a bank.

## Choose a model

| Model | ID | Disk per Mac | Routed layers | Max resident selection per grant |
| --- | --- | ---: | --- | --- |
| [Qwen3 30B A3B 4-bit](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit/tree/d388dead1515f5e085ef7a0431dd8fadf0886c57) | `qwen3-30b-a3b-4bit` | 17,190,783,781 bytes | 0–47 | 128 rows, 324 MiB |
| [DeepSeek V2 Lite Chat 4-bit](https://huggingface.co/mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx/tree/a33a8ad64477b9ca7a65b6dc1d8c06c997f87216) | `deepseek-v2-lite-chat-4bit` | 8,844,785,598 bytes | 1–26 | 64 rows, 297 MiB |

DeepSeek is experimental. The manifest, file metadata, FP16 worker math and router integration have checks. Full checkpoint generation and cross-device numerical parity are pending. Its dense first layer and shared experts stay local. Model terms apply separately to the weights. Ramo distributes no weights.

The [embedded catalog](agent/modelstore/manifest.json) pins repositories, revisions, names, exact lengths and SHA-256 digests. Both computers need the same quantization and revision. A model name alone cannot identify compatible rows. No peer can submit a URL, a filesystem path or executable code.

## Set up both Macs

1. Build the [Mac app](README.md#mac-app) from this source on Apple silicon with macOS 15 or later. Run only one copy per computer. Follow [the pairing instructions](sdk/README.md#use-one-computer-identity). On the provider, trust the requester, select the network and enable **Offer memory** with at least 384 MiB. On the requester enable **Browse nearby** and **SDK & benchmarks**. Select one link with only the intended provider visible for this example.
2. On each Mac open **Cluster models…** and enable **one** model. Review the size and access before confirming. This grants permission for that exact revision to the integrated SDK and trusted computers. It persists across launches. Computer trust alone cannot enable a download.
3. If you have the exact checkpoint, choose **Import…** and select its local folder. This makes an independent, verified private copy. The source remains untouched. Use regular files without links. A failed import has no network fallback. Otherwise use **Prepare now** or let the first catalog request start preparation on both computers. Leave room for missing files plus 5 GiB free.

On a Mac offering at least 4,096 MiB, enabling and preparing Qwen3 also lets trusted computers start the [paired public benchmark](macOS/PAIRED_BENCHMARK.md) without a separate approval. This applies to existing trusted computers after upgrading to 0.32.0.

### Privacy and limits

- Each Mac contacts Hugging Face and its CDN directly for missing or damaged assets. This reveals the requested repository and the requesting IP to those services. Only model data is fetched. Once prepared, the model works offline over the local link. There is no Ramo download or inference server.
- Downloads use private temporary files, check the hash before publication, and keep completed shards for retry. A failed or cancelled preparation needs a local retry. Verification runs again on first use after an agent restart. During a process, the store checks file identity, size and timestamps and opens verified descriptors for the provider.
- **Cancel** or disabling a model stops catalog access and closes integrated SDK sessions. Disable the model before **Remove files…**. Removal applies to Ramo's private copy. Revoking a computer's trust ends its access. Neither action can recall inputs already disclosed. Hidden states and routing can reveal prompt information.
- The provider reads selected tensor planes locally and streams them through bounded IPC frames to the sandboxed worker. The sandbox receives no model path. The requester retains its own local model and may already have the same expert cached. The sharing quota covers the provider's runtime and memory margin. Disk space and file cache are distinct from the explicit weight reservation.
- In the sparse path, multi-position prefill stays local. Single positions, including the last prompt position, use the split. Each participating layer sends a 4,096-byte activation and slot indices. The peer returns 4,096 bytes per selected route. This preserves the local reduction order and can cost more traffic than returning a single reduced vector. Missing peers or changed permissions stop the run.
