# Clusters, memory and access

Use matching Ramo 0.39.0 builds. Each computer can coordinate its own requests and lend resources to trusted peers. Ramo connects directly over selected local networks.

## Create a cluster

1. On each computer, open **Settings** and check **Networks**. Select only links you trust. On Linux and Windows, choose **Apply**.
2. [Pair the computers and verify trust in both directions](#grant-and-revoke-access). To rename this computer, click the pencil next to its name on macOS or **Rename this computer…** on Linux and Windows. Choose 1–32 printable characters. Trusted peers see the new name after the next status refresh. Public discovery uses a temporary alias.
3. Choose **New cluster**, name the group and select up to eight trusted computers. Saving makes the group active. Each coordinator keeps up to 16 groups locally. Offline members stay in the group. With no group selected, automatic routing can use all trusted computers.
4. To check the connection, expand the member list and choose **Borrow 1 MiB** on macOS. Click **Test memory** on the active session to write, read and verify the bytes. On Linux and Windows, enter a test amount and choose **Borrow from cluster**. **Stop** releases a session. You can skip this test and start a [cluster model](CLUSTER_MODELS.md) directly.

A memory test can use several providers. A model request currently uses the requesting Mac and one compatible provider. Each side must enable the model separately. Removing a member changes routing and keeps its trust. Revoke trust on the provider to withdraw permission.

## Read the cluster dashboard

Open **Activity** to inspect current desktop sessions. This view starts no new work.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/Cluster-Dark.png">
  <img src="brand/Cluster-Light.png" width="455" alt="Sample macOS dashboard with two borrowed grants, one shared grant and a pending request">
</picture>

The preview uses synthetic sessions. **Borrowed** capacity comes from other computers. **Shared** capacity comes from this computer. The occupancy bars use only grants with measured block allocations or reserved weights. A CPU grant has a quota and no allocation counter. Local worker resident memory includes runtime costs and can differ from weight size.

The workload counts indicate active grants. Hardware labels show capabilities. Ramo does not infer a CPU or GPU utilization percentage from those counts. A route without measurements displays no speed until a supported data connection has been measured. A nearby computer contributes no capacity until it approves a request.

Integrated SDK callers use the desktop fingerprint but have independent sessions. These appear on the provider. The requester's dashboard shows its own desktop sessions. To inspect the [local API](sdk/API.md) process use its authenticated `GET /v1/cluster` endpoint.

## Choose a limit

Choose **Risk** on macOS or **Memory risk** on Linux and Windows. Ramo computes the maximum for a new grant as available RAM minus a reserve of 512 MiB or one eighth of physical memory, whichever is larger. The maximum stays between zero and 64 GiB. The risk setting selects a share of this maximum, rounded down to whole MiB.

| Risk | Share | Example with 16 GiB installed and 8 GiB available |
| --- | ---: | ---: |
| Low | 40% | 2,457 MiB |
| Medium | 65% | 3,993 MiB |
| Medium-high (default) | 85% | 5,222 MiB |
| High | 100% | 6,144 MiB |

In this example, the system keeps a 2 GiB reserve at every level. Ramo grants only the amount requested. Changing risk affects the next grant. An active grant keeps its agreed size unless a safety check ends it. A busy provider reports zero capacity for new work.

Trusted peers can see the amount available to borrow, the OS family, GPU support and readiness of supported cluster models. Sharing detailed memory readings requires separate permission.

On macOS, Ramo counts free pages (including speculative pages) plus the smaller of inactive and file-backed pages. This estimate excludes swap and compressed memory. It accepts a shorter kernel statistics record when all required counters are present. A missing reading, headroom at or below the reserve and macOS memory pressure have distinct pause messages.

The agent checks memory again before admission and during uploads. On macOS an elevated pressure signal also blocks new grants. Linux respects visible cgroup v2 headroom. Windows takes the lower of available physical memory and available commit. Three low samples in a row or one below half the reserve stop a live grant. An upload can stop sooner. Unknown headroom prevents new grants. Recovery never starts a new session automatically.

Reserving a block charges all its logical bytes immediately. The private Rust worker backs it in segments of at most 1 MiB as writes arrive. A reader cannot access an unfinished block. The OS may swap pages. A quota excludes runtime overhead and does not pin memory. Large transfers must still finish before expiry. At 5 MiB/s a 2 GiB write and read would need at least 819 seconds, longer than the 600-second maximum for timed sessions. For longer jobs use a trusted connection with no time limit.

## Saved network settings

On a fresh installation with a persistent identity, Ramo selects eligible private or link-local Wi-Fi, Ethernet and direct cable connections. Discovery and sharing run together on selected networks. Previously selected links with either role enabled now use both. Explicitly deselected links and saved stops stay disconnected.

Changing the network selection ends current sessions. **Disconnect all** on macOS or **Stop all** on Linux and Windows also clears the selection. Quitting releases active grants. Lock, sleep and memory safety pauses preserve saved choices. None of these actions removes trust.

At launch, Ramo waits up to five seconds for matching adapters and private subnets. Review changed links before adding them. Different networks can use the same subnet. Disconnect before moving to an untrusted network.

## Grant and revoke access

1. Choose **Pair** on macOS or **Pair computer** on Linux and Windows. Check the full fingerprints on both screens. Cancel if they differ.
2. Review the incoming request on the provider. Choose **Trusted** or **Trust computer…** for ongoing access. For a single test, choose **Once** or **Allow once**.
3. For automatic routing, trust the provider on the requesting computer too. Manage saved permissions in **Settings → Fingerprint & devices** on macOS or **Devices** on Linux and Windows.
4. **Revoke trust** or **Revoke access** ends incoming access and removes that computer from local groups. **Stop** ends only the current session. Blocking or forgetting also removes the rule.
5. If saving fails, retry before restarting. Review permissions after restoring a backup, which can restore old approvals.

| Mac approval | Linux and Windows | What the provider allows |
| --- | --- | --- |
| Once | Allow once | One timed request. Any previous rule stays in place. |
| Limited | Save limits… | Matching requests on one interface, for one workload and its compute options, up to the approved amount and duration. |
| Trusted | Trust computer… | All current Ramo workloads supported on this provider, up to the provider's live sharing limit, across all enabled links. Sessions may have no time limit. |

**Trust includes application data, CPU work, adaptive scheduling, model weights and supported GPU workloads.** The current request's size is not a permanent cap for a trusted computer. Ramo still limits memory, checks the host reserve and runs only built-in operations. Trust gives no general file, shell or system access. Remote update requests and detailed memory diagnostics require separate local permission.

Automatic cluster borrowing requests an open-ended session. When both sides agree, the active session shows **No time limit**. A timed request or a provider without support keeps the ordinary duration of up to 600 seconds. Each side can stop the session. Disconnecting, closing the app or pausing sharing ends the live grant and releases its data.

Only one saved rule applies to each verified requester identity. A new approval from Pending is saved when the worker is ready. Both saved modes survive relaunch until revoked. When a trusted computer reconnects, the app verifies the certificate and checks the current quota and available memory. A request over budget fails without asking you to repeat trust. Reduced terms still need acceptance. A new device identity requires fresh verification. An interface name alone cannot identify a trusted Wi-Fi network.

### SDK and benchmark access

The desktop and integrated tools use the same certificate. If the provider already trusts the requester, no second approval is needed for benchmarks. Pair new devices through the desktop apps first. **Once** remains a single grant and limited rules still apply. The provider can revoke trust once to stop incoming access for that fingerprint.

On the requester, enable **SDK & benchmarks** in **Fingerprint & devices** or **Devices**. Keep Ramo open on selected networks. An active named cluster restricts the integrated SDK to its trusted members. Programs running under this OS account can then request grants as the computer from paired devices. Turn the switch off to close SDK connections without removing device trust. For Python use `Client(persistent=True, reconnect=True)`. For one-time requests use `--temporary`. Older versions used a separate SDK certificate. Review and revoke unwanted legacy grants separately. See [SDK setup](sdk/README.md#use-one-computer-identity).

## Use a compatible GPU

Use the [backend setup](MODELS.md#set-up-one-backend) and select a trusted local environment. The Mac app can check for a Metal device. Whether a given model can use it depends on the selected runtime, the model and available memory. On Apple silicon both CPU and GPU share host memory. On a discrete GPU the host budget does not measure free VRAM.

- **MLX** requires Apple silicon and Metal for the supported model path. Qwen3 can delegate one expert bank or [one to four complete decoder layers](MODELS.md#move-consecutive-layers-together). Each mode needs its own model, CPU and Metal approval. Only the requester needs a separate MLX environment. The provider uses the sandboxed helper included in Ramo on Apple silicon with macOS 15 or later.
- **GGUF** uses the CPU by default. For GPU execution install a compatible llama.cpp build. On macOS, use `-DGGML_METAL=ON` instead of `-DGGML_METAL=OFF` when building the optional dependency. In the Mac model screen enable Metal for the selected GGUF. The SDK can also request partial offload. A missing offload confirmation fails the operation.
- **Linux with dedicated AMD graphics** can run the last four layers of [DeepSeek V2 Lite BF16](linux-vulkan/README.md). Local model consent, a successful Vulkan test and a trusted requester are required. The 2 GiB RAM budget and up to 5 GiB of dedicated weight buffers are accounted for separately.
- **Linux and Windows** can provide storage and run the CPU demonstration. A compatible local GGUF build can be tested through the Python SDK. GPU runtime support and VRAM availability must be checked on the actual device. See the [Vulkan checks](linux-vulkan/README.md) for the supported Linux path.

With a trusted GGUF path in `GGUF_FILE` and the SDK installed in the active environment, try one generation. Replace `-1` with a positive layer count if the whole model would exceed GPU memory. Remove both GPU options for CPU-only execution.

```sh
python -m ramo generate --backend llama --model "$GGUF_FILE" --cpu --gpu --gpu-layers -1 --threads 4
```

## Benchmark independent generations

This command requires a matching local agent and the llama.cpp environment. It starts two model processes and no network discovery. Each has a 512-token context. The initial budget estimate is twice the GGUF file size plus 512 MiB per process. Runtime costs vary. Start with a small checkpoint and a short public input. The comparison repeats the prompt many times.

```sh
python -m ramo benchmark-hardware --model "$GGUF_FILE" --cpu --gpu --threads 4 --jobs 8 --max-tokens 12 --repetitions 10
```

The scheduler measures a warm-up and three calibration requests per worker, verifies matching token IDs and ranks their elapsed times. Single-worker mode uses the fastest measured worker for a batch. Throughput mode schedules independent requests on available workers, starting longer inputs first. It avoids sending the last jobs to a worker predicted to finish too late. Results are restored to input order. A failure closes the workers without rerouting a failed prompt.

The benchmark alternates the order of the two modes. A decision to use concurrency requires at least a 5% median gain and a win in at least 80% of paired trials. Recalibrate when input lengths, memory pressure or hardware change. A repeated short prompt cannot establish accuracy or performance on a different workload.

## Measurements

On a 24 GB Apple M5, the Rust release worker transferred and verified 1,280 MiB byte for byte on loopback in 3.12 seconds, with a combined write and read rate of 820.5 MiB/s and zero bytes left allocated. A second test with the packaged worker changed only the test quota and transferred 4,096 MiB in 10.09 seconds at 811.6 MiB/s combined. It verified every byte and ended with zero allocated bytes. A process sample during the transfer showed about 4,111 MiB of resident memory in the worker. Both transfers used the same host. A separate worker test reserved a 3 GiB block, wrote a partial payload and verified that reads remained blocked before release.

The local generation benchmark used llama-cpp-python 0.3.38 with a temporary Q4_1 GGUF repacked from the same Qwen3-4B 4-bit MLX checkpoint for both workers. The GPU loader reported 37 offloaded layers. Both processes used four CPU threads. The test prompt was `The capital of Italy is`. Each of ten paired trials generated eight independent 12-token completions per mode. Each completion started with fresh KV state. The times exclude startup and calibration and include generation, scheduling and result delivery.

| Mode | CPU jobs | GPU jobs | Median aggregate tokens/s |
| --- | ---: | ---: | ---: |
| Fastest single worker | 0 | 8 | 40.64 |
| Concurrent workers | 3 | 5 | 48.99 |

All token IDs matched. The concurrent configuration won 10 of 10 pairs with a 20.6% increase in median aggregate throughput. This result is specific to independent jobs on one Mac. It establishes no corresponding improvement for a single stream, a second physical GPU, Qwen3-30B-A3B or Infer Ring.

A second test used eight different prompts at the same 12-token limit. The comparison stopped on a token mismatch and produced no speed ranking. Running each input twice in opposite orders on each worker showed stable output within each backend. Seven of the eight outputs matched across backends. On `Two plus two equals`, CPU produced ` four.` and Metal produced ` four,` at the first two tokens. The second token also differed with 18 of 37 layers offloaded. This test measures exact token agreement. It does not measure accuracy. A successful calibration does not guarantee identical outputs for new inputs. Keep one backend when reproducibility matters.

## CPU and Metal trial

The [hardware trial](sdk/HARDWARE.md) used the same M5, GGUF, prompt, context and four threads per worker as the previous test. The requested partial placement was 18 layers. Each single-worker configuration ran one warm-up and six measured 12-token completions. All token IDs matched for this input. Medians follow.

| Worker | Confirmed GPU layers | First token | Decode tokens/s | Completion tokens/s including startup of the prompt |
| --- | ---: | ---: | ---: | ---: |
| CPU | 0 | 123.0 ms | 29.22 | 24.02 |
| Partial Metal | 18 | 78.0 ms | 34.18 | 30.04 |
| Full Metal | 37 | 26.4 ms | 41.81 | 41.46 |

The individual trials exclude model loading. Full Metal was fastest on this input. The first attempt to start the two-worker trial stopped at the headroom check after the individual runs. The released command waits up to 15 seconds for memory to become available. On a new run the wait was 0.51 s. The system reserve remained 3,072 MiB.

Across six alternating pairs of eight independent requests, median aggregate throughput rose from 40.09 to 47.21 tokens/s with CPU and Metal working together. The concurrent pool won all six pairs, a 17.8% increase in median throughput on this batch. The result does not predict single-chat speed. No temperature, power or discrete VRAM readings were available on this Mac. The Linux AMD checks have automated fixture coverage only.

A second run using the installed SDK and the agent from the release ZIP again matched every token ID. Median single-request decode reached 29.24 tokens/s on CPU, 34.17 with 18 GPU layers and 41.44 with 37 GPU layers. For eight independent requests, aggregate throughput rose from 41.01 to 49.34 tokens/s. Concurrent execution won all six pairs on this repeat, a 20.3% increase.
