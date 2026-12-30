# Qwen Coder in Ramo for OpenCode

Run independent coding conversations on an Apple silicon Mac and a trusted Linux AMD computer. Select **ramo-coder** for one conversation or start several children together. Ramo places whole requests on available GPUs. Each computer needs the same weights. A single answer runs on one GPU.

This is a **source preview**. Use matching [Mac](../../macOS/build.sh) and [Linux](../../desktop/README.md#run-from-source) builds. The 0.39.0 downloads predate this feature. The default OpenCode agent and existing DeepSeek permissions stay unchanged.

## Prepare each computer

1. Use the account that runs Ramo. Create a private directory with `mkdir -m 700 ~/.ramo-coder` if needed. Save the [official Qwen2.5 Coder 7B Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/tree/13fb94bfda8c8cf22497dc57b78f391a9acb426a) there as `qwen2.5-coder-7b-instruct-q4_k_m.gguf` (4.36 GiB). Use a regular file writable only by its owner.
2. From the Ramo repository root run `sh integrations/opencode/prepare-coder.sh`. This checks the model and installs the pinned [llama.cpp b13837](https://github.com/ggml-org/llama.cpp/releases/tag/b13837) runtime for macOS arm64 or Linux x86-64. To work offline, pass the absolute path to the matching release archive. The script verifies both SHA-256 digests and refuses to replace an existing runtime directory. The runtime runs as your account, so keep its folder private.
3. Restart Ramo. For local use, select an active network and enable **OpenCode** and **Qwen Coder 7B** in **Settings → Cluster models** on the Mac. The switch appears when the files are in place. The Mac checks for 5.5 GiB of headroom before a cold load. Both machines require full GPU offload.

**Who sees the prompt?** While OpenCode is enabled, other local programs can send tasks through the Mac's loopback endpoint. Each selected provider receives the full assigned conversation over Ramo's authenticated connection. Keep sensitive content out of tasks unless every eligible computer is trusted with it. The model runs offline through a private local socket. OpenCode can keep its own local history.

## Add a Linux provider

[Pair both computers and enable mutual trust](../../desktop/README.md#start-a-cluster) on the intended network. [Select a cluster](../../RESOURCES.md#create-a-cluster) containing the Linux computer on the Mac. If Linux has an active cluster, include the Mac there too. The Linux account needs Vulkan access and at least 5.5 GiB of free AMD VRAM. A four-slot worker needs 6 GiB free at startup.

On Linux, explicitly allow one Mac for this model. Copy the full **public** fingerprint shown by Ramo on the Mac, verify it against the paired computer, and run the following as the Ramo user.

```sh
(
  set -eu
  umask 077
  cd "$HOME/.ramo-coder"
  printf 'Trusted Mac fingerprint > '
  read -r pin
  pin=$(printf '%s' "$pin" | tr -d ' ' | tr 'a-f' 'A-F')
  printf '%s\n' "$pin" | grep -Eq '^[0-9A-F]{64}$'
  file=$(mktemp ./access.XXXXXXXX)
  printf 'provide-v1 %s\n' "$pin" > "$file"
  mv -f "$file" access
)
```

This replaces the previous model permission. For a service, the directory must be visible under the service account's actual home. To revoke access, remove `~/.ramo-coder/access` on Linux or turn off **Qwen Coder 7B** on the Mac. The files remain installed. Loss of trust, membership or the selected network stops affected work.

## Run a conversation

Use OpenCode 1.18.35. From the repository root, try the [dedicated profile](opencode.json) for one command.

```sh
OPENCODE_CONFIG="$PWD/integrations/opencode/opencode.json" \
  opencode run --agent ramo-coder 'Write a Python function to validate a date range.'
```

Or start independent child sessions with Python 3.11+ and the local OpenCode CLI.

```sh
python3 integrations/opencode/parallel.py --isolated --qwen-coder \
  --ramo-port 19427 --max-tokens 512 \
  'Write a small Python ring buffer.' \
  'Give three edge cases for a bounded queue.' \
  'Explain how to test cancellation of an async task.' \
  'Write a Python iterator over overlapping windows.'
```

The agent accepts text only and has no tools or file access. Keep the formatted conversation within 8,192 bytes and 1,536 input tokens, with up to 512 output tokens. Ramo rejects excess input. With at least 384 reply tokens, an explicit implementation request gets additional guidance on simple code, ordering and boundary cases. A short question can still ask for a precise answer without code. Responses arrive after generation completes. Review generated code before use.

## How scheduling works

The coordinator briefly groups new work (55 ms), prioritizes larger budgets and promotes waiting requests after two seconds. It considers selected links, available GPU slots, model permissions, memory and active jobs. When all waiting jobs fit on the Mac it avoids starting a second GPU. When the Mac is full or short of memory, a compatible peer can pick up work. In a mixed queue it prefers the Mac for the longest replies when a wide peer can process the next group. Free slots take waiting work without a fixed split. The Mac has four slots. Each Linux provider can offer two or four. A failed reservation can fall back locally before any conversation is submitted. A submitted request is never silently replayed.

Each GPU can keep its model warm for up to three idle minutes. Requests start with fresh contexts. Memory pressure can release the worker earlier. Model files stay on their respective machines. SSH and the earlier Python placement adapter are unnecessary during inference.

## Measure correct answers per minute

Use the [isolated evaluator](QUALITY.md#grading-boundary) with a locally prepared Docker image. Run on idle machines on power. Use the same Ramo bridge twice to keep the runtime, GPU settings and model identical on the Mac.

```sh
python3 integrations/opencode/native_coder.py --local-port 19427 \
  --cluster-port 19427 --warmup --cycles 3 > native-results.json
```

The local control explicitly forbids peer work. A loopback observer matches each result to a real OpenCode child session and records placement and timing. Three parents launch four children each, with 128, 256 and 512 reply token budgets available concurrently. Time includes parent and child creation, queueing, network and the last answer. Model preparation, optional warm-up, starting OpenCode and offline grading are separate. The JSON omits prompts, generated code and device identifiers.

Each task must meet all seven [checks](quality_cases.py), finish within budget, and follow the requested format and documentation rules. Divide total solved tasks by total elapsed minutes for each configuration. The stability check requires both orders in at least three cycles, a gain strictly above 60% in every pair and overall, four overlapping Mac control runs, overlapping local and remote work, matched input token counts and no task-level quality regression. The twelve [public tasks](quality_workloads.json) repeat across cycles. A budget is a ceiling, so the report also counts correct answers actually reaching 256 tokens.

## Results on an M5 and a Radeon RX 580

The native bridge was tested with temporary identities and a direct LAN route on a 24 GiB M5 and an 8 GiB RX 580 running Linux. OpenCode 1.18.35 sent real requests through the app's HTTP handler and the Ramo TLS provider. The test supplied the peer route and trust in isolation. It did not exercise installation, discovery, or the user's saved permissions. Both sides used the same Q4_K_M weights, llama.cpp b13837, greedy generation and four Mac slots. The cluster could add four Vulkan slots.

| Cycle | First | Mac seconds | Cluster seconds | PC replies | Gain in correct answers/min |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Mac | 32.324 | 20.206 | 6 | +59.97% |
| 1 | Cluster | 34.642 | 20.013 | 6 | +73.10% |
| 2 | Mac | 33.858 | 20.254 | 6 | +67.17% |
| 2 | Cluster | 32.863 | 19.385 | 6 | +69.53% |
| 3 | Mac | 32.947 | 20.049 | 6 | +64.33% |
| 3 | Cluster | 31.317 | 19.604 | 6 | +59.75% |

Both sides solved the same five of twelve tasks in every comparison. The pooled rate rose from **9.09 to 15.06 correct answers per minute** (+65.63%). Four of six pairs exceeded 60% with all checks satisfied. The stability target remains open. Warm-up took 3.204 seconds on the Mac and 18.567 seconds for the cluster after the Mac was warm. A short session can pay more in startup time than it saves in parallel work.

| Reply limit | Solved on each side | Passed checks on each side | Truncated on each side | Replies from the PC |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 18/24 | 144/168 | 0 | 12 |
| 256 | 6/24 | 84/168 | 6 | 24 |
| 512 | 6/24 | 108/168 | 0 | 0 |

All six long solves came from one task, `reconcile`, with 263 generated tokens. The earlier adapter solved zero long tasks, passed 60/168 long checks and truncated six long replies on the same exercises. That is a historical comparison. The new instructions were developed using these public exercises, so this is not a general coding accuracy estimate. Routing preserved all per-task grades, with 66/72 identical answer texts. The Mac finished the last reply in five of six cluster batches.

Before the small-group change, the same twelve-task queue gained 62.40% overall with four of six pairs above 60%. The earlier series is separate from the table.

In a separate check, four new Python exercises covered increasing runs, billing, rolling ranges and adjacent cancellation. Both configurations solved three tasks and passed 27/28 checks. No reply reached 256 tokens. With two jobs sent to the PC this group took 11.719 seconds against 10.990 locally. With the new small-group rule all four ran on the Mac (9.889 seconds with automatic placement, 10.155 seconds in the paired local control). This single check informed placement and is excluded from the main rate.
