# Ramo roadmap

[Current release](README.md#download) · [Measurements](RESULTS.md) · [Implementation history](#build-plan) · [Benchmark plan](#benchmarks) · [Release checklist](#release-checklist)

## What ships today

| Milestone | Available in the preview |
| --- | --- |
| [0.39 · Adaptive generation](agent/placement.go) | Use live timings for local or paired generation. Overlap prompt positions and preload eligible Vulkan weights within the current budget. |
| [0.38 · Named clusters](RESOURCES.md#create-a-cluster) | Name nodes, remember groups, size grants on demand and share across selected networks. |
| [0.37 · Linux GPU provider](linux-vulkan/README.md) | Split DeepSeek between Apple silicon and a supported dedicated AMD GPU. Install a Debian package without rebuilding the OS. |
| [Built-in models](CLUSTER_MODELS.md) | Prepare a pinned checkpoint on each machine, ask a short question and inspect placement. The [OpenCode integration](integrations/opencode/README.md) uses the same routing. |
| [Trusted computers](RESOURCES.md#grant-and-revoke-access) | Share the paired desktop identity with the optional SDK, revoke access, and opt into [diagnostics](macOS/PAIRED_BENCHMARK.md#check-a-trusted-providers-memory) or [signed remote updates](macOS/REMOTE_UPDATES.md). |

## Next measurements

- [ ] Compare the released 23 + 4 split on a physical RX 580 with the local 15 + 12 baseline. Verify every output ID and the selected route. Include cold setup, warm generation, SSD reads and peak host and device memory.
- [ ] Compare Wi-Fi, Ethernet and a verified Thunderbolt IP path under matched conditions. Separate the effect of overlapping prompt processing from the time per generated token.
- [ ] Check whether independent requests benefit from more than one provider. Measure the first interactive answer alongside total queue completion time.
- [ ] Validate placement on changing prompts and under changing memory pressure. Keep a faster local path available whenever it fits.

The milestones below record decisions at the time of each experiment. Earlier UI labels, defaults and open questions can differ from the current release. Use the [desktop guide](GUIDE.md) for current controls.

## Build plan

Checked items describe implementation work. Physical validation and performance gates are recorded separately. Steps 1–5 established the original memory demo. Step 6 added Linux and Windows in 0.3.0. Version 0.4.0 added the SDK and the experiments in steps 7–9. Version 0.5.0 implements the scheduling features in steps 10–12. Version 0.6.0 adds local models and trained expert storage in step 13. Version 0.7.0 adds three ways to reduce expert transfer costs in steps 14–16. Version 0.8.0 covers hardware budgets, scoped access and measured CPU/GPU scheduling in steps 17–21. Version 0.9.0 adds three reproducible hardware trials in steps 22–24. Version 0.10.0 adds the sandboxed Mac provider in step 25. Run physical tests with internet access disabled and all required software already installed.

### Step 1 — Prove the permission model locally

- [x] Define device, route, request, lease, and block records. Use bytes and monotonic elapsed time in the core.
- [x] Implement a fake clock, two in-process devices, a simulated network, and a small bounded store.
- [x] Test approval, lower offers, denial, duplicate requests, expiry, and revocation without opening a network port.

**Verified in simulation.** Generated data survives a round trip. Denied operations leave the payload allocation unchanged. Revocation releases every block in the affected lease.

### Step 2 — Build the Mac discovery window

- [x] Add **Nearby**, **Offer memory**, network selection, and a clear permission explanation.
- [x] Browse independently of offering. Start the listener and publish the service only after opt-in. Implement add, change, removal, and manual address entry.
- [x] Collect the available routes for each candidate and show why a route is unavailable.

**Hardware validation pending.** Version 0.4.0 retires sessions affected by a lost local interface. Verify that unrelated sessions continue on a different link. Pass when two opted-in Macs find each other on each supported test link. Disconnecting one of two active links removes its routes and ends only sessions using it. With both links down, the app reports the peer as unavailable and local work continues.

### Step 3 — Connect the two approval screens

- [x] Add protected device identities, first-use verification, and an authenticated session after approval.
- [x] Wire **Review** and **Decline** to the local pending request. Recheck that the request is current when the owner clicks.
- [x] Add **Stop sharing**, **Block**, and **Forget device**. Merge verified routes and keep same-name devices separate.

**Local tests cover fresh approval, expiry, changed certificates and simulated lock state.** Test on physical Macs. Pass when a paired Mac without a standing permission still needs approval for each new request. An expired notification, a changed identity, or a locked screen cannot open a session.

### Step 4 — Transfer real bytes

- [x] Launch the supervised worker and enforce one incoming grant at a time on each peer. Implement the SDK operations and bounded transfer frames.
- [x] Show the quota and current usage on both computers. Compare the returned data locally with the generated source.
- [x] Cancel during a write, exceed the quota by one byte, close twice, and force the worker to exit.

**Verified on loopback.** The 256 MiB test compares every byte, rejects excess allocation and keeps incomplete uploads hidden. Tests check zero live bytes and the exit of the process that held the large allocation.

### Step 5 — Finish the two-Mac demo

**Earlier local memory tests.** The packaged macOS UI completed two full 256 MiB tests with a separate process on the same host. Reciprocal grants, one-way revocation, worker death, socket loss and safety resets run on a single computer. Physical links and two-computer tests remain open.

- [x] Compare allowed links using the same sample sizes. Show the selected connection and a reason for the choice.
- [ ] Exercise unplugging, sleep, reconnect, network changes, pressure, and revocation during transfer.
- [ ] Have both Macs lend and borrow simultaneously. Revoke one grant locally and verify that transfers in the other direction still work.
- [ ] Package a desktop build and run the [desktop demo](GUIDE.md#desktop-demo) on clean machines with internet access disabled.

**Pass when** the owner can stop sharing during a large transfer, a lost session releases its memory on detection, and neither app silently changes networks or restores permission.

### Step 6 — Add Linux and Windows

**Historical 0.3.0 results.** The [0.3.0 desktop workflow](https://github.com/andoma93/Ramo/actions/runs/52090039584) passed on all three runners. Linux and Windows archives are available in [Releases](https://github.com/andoma93/Ramo/releases/tag/v0.3.0). These results cover the earlier protocol. Physical compatibility remains unverified.

- [x] Port discovery, protected identity storage, consent UI, worker supervision, and pressure monitoring to Linux and Windows.
- [x] Ship a normal desktop app on each platform. Keep **Pending** accessible without a tray icon or actionable notifications.
- [ ] Test each OS pair in both directions, including simultaneous requests. Check IPv4, scoped IPv6, manual entry with blocked multicast, and firewall prompts. Record unsupported link combinations explicitly.

**Pass when** the same demo works for Mac–Linux, Mac–Windows, and Linux–Windows with either side requesting memory. Run same-platform tests before publishing a support claim.

### Step 7 — Expose the SDK and add multiple providers

- [x] Publish the [Python API, CLI and generated-data example](sdk/).
- [x] Request separate grants from up to eight providers, show the individual and combined limits, and support a choice between keeping partial grants and closing the batch on failure.
- [x] Bind handles to one caller and provider. Invalidate lost grants independently. Cover reduction, revocation and surviving reads in [SDK tests](sdk/tests/) and the [loopback harness](agent/python_test.go).
- [ ] Repeat the [three-device demo](GUIDE.md#try-a-second-provider) on physical machines. Disconnect the coordinator and check that providers release its grants after detecting loss while unrelated work continues.

### Step 8 — Add optional inference workers

- [x] Support local CPU predictions and directly approved pairwise benchmarks. A memory-only lease cannot start computation. GPU requests are rejected.
- [x] Require explicit model and CPU permission, a time limit and at least 16 MiB. Accept typed IDs for one fixed [model revision](agent/inference/model.go). Reject arbitrary programs, remote paths and uploaded weights.
- [x] Add standalone [MLX and llama.cpp checks](backends/README.md) using a different generated model.
- [ ] Measure a trained model on real computers. Compare remote block reads, independent requests and a whole-layer split with matched inputs, precision and runtime. Validate cancellation and resource use under load.

### Step 9 — Evaluate dynamic expert placement

- [x] Run a single layer with eight experts and top-two routing. Record expert hits, remote calls and visible wait time. Check the router picks, weights and output scores against local execution on every fixed prefix.
- [x] Compare fixed four-plus-four placements with one optional decision after eight prompt prefixes. Use only observed routing history for that decision. Both workers regenerate assigned experts from deterministic seeds. No trained weights are transferred.
- [x] Include planning and placement changes in elapsed time. Compare against the fastest tested fixed split, including a baseline calibrated on the entire benchmark trace.
- [ ] Establish a reproducible gain on unseen inputs and physical links, including the cost of loading real weights. Validate free generation and memory use with a trained model.

The [selection rule](agent/inference/benchmark.go) requires at least ten timed trials, a move in at least 80% of trials, a win in at least 80% and at least a 5% median time reduction against the best tested fixed split. Otherwise it selects that fixed split. This decision covers expert placement only. Local execution or another baseline may still be faster.

### Step 10 — Detect hardware capabilities

- [x] Read OS, architecture, logical CPU count, CPU and display labels, total memory and estimated available memory, with explicit unknowns.
- [x] Keep hardware out of discovery. Limit post-approval summaries to OS, architecture, logical CPU count and a coarse RAM tier.
- [ ] Validate GPU execution separately for each runtime and device. An OS display label does not establish backend support.

### Step 11 — Measure and choose verified links

- [x] Measure median and p95 latency, jitter and combined payload rate with bounded parallel probes. Support legacy v3 echoes.
- [x] Choose a single verified route by workload, show the measured alternatives and respect manual link overrides. End an affected grant on route loss.
- [ ] Compare Wi-Fi, Ethernet and Thunderbolt IP on physical pairs with simultaneous links and controlled disconnections.

### Step 12 — Schedule independent operations

- [x] Rank explicit grants by estimated latency, usable capacity or throughput. Allocate a whole block on one provider. Check grant budgets and time before dispatch.
- [x] Run independent Mini MoE jobs in parallel across selected CPUs and return results in input order. Keep setup timing separate and avoid replay after failure.
- [ ] Evaluate on trained models and real hardware with unseen inputs. Measure both end-to-end response latency and simultaneous request throughput.

### Step 13 — Run trained models

- [x] Generate text locally using a trusted MLX folder or GGUF file, with explicit CPU and Metal controls, fresh generation state and bounded execution.
- [x] Use the SDK to store a Qwen3 MoE expert bank in one approved block. Check each selected record against its local digest before computing on the requester. Compare generated IDs and verify release.
- [x] Test an optional lower-memory path that reads the second half of the expert layers from local files.
- [x] Run a trained Qwen3 checkpoint with a second Mac holding the first expert bank over Wi-Fi. Compare the output IDs and transfer volume with the same local setup.

### Step 14 — Cache expert records

- [x] Limit local retention to a user-selected number of MiB. Verify each downloaded record against a local digest. Track demand hits, misses, evictions and bytes. Drop records when leaving the attachment.
- [x] Test cold and warm runs, a change of prompt and a revoked lease with cached data.
- [ ] Measure longer conversations across several domains, including total process memory and the cost of the initial upload.

### Step 15 — Predict the next expert reads

- [x] Learn only from completed routing decisions. Limit speculation by observed misses, confidence, recent errors and available cache slots. Preserve the actual router choices and compare token IDs.
- [x] Report speculative reads and how many a later demand used. Keep prediction off by default.
- [ ] Establish a reproducible gain over the same cache with prediction disabled on held-out workloads.

### Step 16 — Execute a trained expert bank on the provider

- [x] Require explicit permissions for weights, activations, CPU and Metal. Accept one fixed-layout Qwen3 bank at a time. Run the router on the requesting Mac and combine the selected experts on the provider.
- [x] Compare the returned IDs with local output, account for the full bank and release it. Test the installed MLX worker using two processes on one Mac.
- [x] Benchmark remote computation on two Macs over Wi-Fi against the same local configuration.
- [ ] Repeat over Thunderbolt. Compare with the fastest local runtime and a matched Infer Ring run before claiming any speed advantage.

### Step 17 — Set a live memory budget

- [x] Measure available host RAM, subtract a reserve and show low, moderate and high risk ranges. Provide a slider, a precise amount and a recommendation on desktop platforms.
- [x] Refresh the budget as the machine changes. Require an explicit action to increase the sharing limit. Keep a zero live budget closed to new grants.

### Step 18 — Authorize a peer until revoked

- [x] Keep one-time approval as the default. Save a separate local rule for a verified identity, interface, workload, permissions, memory and maximum session duration. Use the desktop identity for integrated clients.
- [x] Stop active access on revocation and test a fresh request after restarting the provider. Keep offering off on first launch and recheck memory before every new session.

### Step 19 — Support larger grants under pressure

- [x] Carry quotas above 1 GiB through the SDK, placement code, supervisor and storage worker. Charge the full block at allocation and commit memory progressively. Verify both 1.25 GiB and 4 GiB blocks on loopback.
- [x] Recheck available memory during uploads. End an affected grant when headroom runs out. Keep a 64 GiB per-grant protocol ceiling.
- [ ] Repeat large transfers under controlled load on different physical computers and compare peak RSS with logical quotas.

### Step 20 — Verify hardware at execution time

- [x] Separate hardware labels from runtime support. Require explicit permission for GPU use. Check actual GGUF layer offload before reporting success. Support a thread limit, partial placement and full offload in the SDK.
- [x] Compare real CPU and Metal generations on an M5. Account for unified memory once.
- [ ] Test discrete GPU memory and a compatible build on an actual RX 580. Verify its available VRAM and output before including it in a deployment plan.

### Step 21 — Schedule independent trained generations

- [x] Calibrate explicitly selected workers, check available RAM before launch, preserve input order, compare generated IDs and avoid automatic retries. Benchmark one worker against a concurrent pool.
- [x] Use the measured result for comparable batches only. Require a 5% median gain and a win in at least 80% of paired runs. Record the [M5 measurements](RESOURCES.md#measurements).
- [x] Compare eight different prompts across CPU, full Metal and partial Metal execution. Record disagreement and withhold the mixed-batch ranking when any token differs.
- [ ] Repeat with independent physical GPUs, power and thermal measurements and the full Qwen3 MoE layer on a second Mac.

### Step 22 — Test repeated access and revocation

- [x] Add a [guided two-computer trial](sdk/PEER_TRIAL.md) with one-time approval, a saved rule, a provider restart, revocation during reads and a new manual request. Keep operator observations separate from measured transfers. A second provider is optional.
- [x] Sample resident memory of the local provider worker and show it separately from logical bytes. Verify two simultaneous providers over loopback, including revocation in the middle of a write.
- [ ] Repeat the complete sequence over physical Wi-Fi and Thunderbolt. Check both owners' local readings and verify the third computer stays available.

### Step 23 — Compare one prompt with resident peer experts

- [x] Upload one MLX expert bank once, alternate the order of local and delegated runs, check a new prompt and release the local control bank. Report startup, time to first token, decode, bytes, paired wins and the change in peak MLX allocation.
- [x] Run all 48 Qwen3-30B-A3B layers on one Mac using two processes. [Read the measurements](MODELS.md#paired-placements-on-one-mac).
- [x] Run [ten paired trials over Wi-Fi](MODELS.md#qwen3-computation-over-wi-fi) with a separate MLX provider. Record upload, latency and requester memory savings.
- [ ] Repeat the paired experiment over Ethernet and Thunderbolt before considering additional layers.

### Step 24 — Compare CPU, partial GPU and full GPU execution

- [x] Add a [local hardware trial](sdk/HARDWARE.md) that verifies the number of GPU layers, checks RAM and discrete AMD VRAM where supported, reads available sensors, and tests independent jobs. Reject comparisons with differing output IDs.
- [x] Measure CPU, partial and full Metal placement and independent jobs on an M5. [Read the results](RESOURCES.md#cpu-and-metal-trial).
- [ ] Run on an actual RX 580 with a compatible Linux runtime. Confirm the card, free VRAM and sustained performance before considering a third computer.

### Step 25 — Lend memory and Metal with one app

- [x] Read the Mach memory counters common to supported macOS versions. Explain a missing reading, low headroom and system pressure separately. Preserve the system reserve and repeat the check before approval.
- [x] Include a fixed, sandboxed MLX worker in the Mac app. The requester sends one bank and bounded numerical inputs over an approved direct session. The provider needs no separate environment, checkpoint or runtime download. Require fresh consent after migration from the Python worker.
- [x] Check native worker replies against the Python reference, including release, reload and invalid inputs.
- [x] Verify the packaged provider on a second Mac without a separate Python environment. Check a [small memory grant](VALIDATION.md#two-macs-over-wi-fi) and compare the full checkpoint against the requester alone.

### Step 26 — Run consecutive decoder layers in one call

- [x] Add a distinct permission for complete Qwen3 decoder layers on an Apple silicon provider. Reject incompatible checkpoints, quotas and sequence positions.
- [x] Upload each layer once and exchange one activation batch per stage. Keep the attention cache on the provider and reset it between generations.
- [x] Add an alternating full-model trial with a held-out prompt, token checks and a final run after releasing the local copies.
- [x] [Compare stage sizes on one Mac](MODELS.md#one-to-four-complete-layers-on-one-m5) with matching MLX builds, per-run local controls and transfer counters.
- [ ] Compare the same two-layer placement on two Macs over Wi-Fi and an active Thunderbolt Bridge. Report upload cost, first token, decode speed, overall time and memory separately.

### Step 27 — Trust a computer until revoked

- [x] Keep one-time and limited approvals. Add a separate, explicit trust decision for all supported workloads across enabled networks. Never promote old permissions automatically.
- [x] Negotiate sessions without a time limit for trusted requesters. Retain the local sharing limit, memory pressure checks, link checks and worker cleanup.
- [x] Exercise automatic approval after restart, timed fallback and revocation with isolated test identities.
- [ ] Repeat on two physical computers with the same requester identity across relaunch.

### Step 28 — Give Ramo a visual identity

- [x] Package the [Ramo mark and icons](brand/README.md) with the three desktops. Use pine, mint and teal, native type and readable status labels.
- [x] Refresh the macOS Nearby screen, memory gauge, trusted computer controls and Linux and Windows desktop controls.

### Step 29 — Live cluster dashboard

- [x] Separate borrowed and shared quotas, measured occupancy, worker memory and local hardware in the three desktop apps.
- [x] Show active connections, pending approvals and measured links. Keep missing measurements distinct from zero.
- [ ] Verify on separate computers with multiple live routes, including expiry and revocation during generation.

### Step 30 — Choose decoder layers from live measurements

- [x] Measure the authenticated route before upload, check local memory and grant duration, and size one resident range of up to four Qwen3 layers.
- [x] Rank up to eight approved grants in the SDK. Explain a partial placement or a local decision. Recheck the selected provider.
- [ ] Calibrate upload estimates across Wi-Fi and Thunderbolt. Measure when a smaller stage improves time to first token on separate Macs.

### Step 31 — Serve a local model to other apps

- [x] Add an opt-in loopback API with bearer authentication, a fixed model, chat, text, incremental output and token counts.
- [x] Use the same model runtime with an optional approved stage. Keep all peer controls out of HTTP requests.
- [ ] Test more clients and measure long-running requests under changing load on two physical computers.

### Step 32 — Cache experts across layers

- [x] Share one capped pool across streamed Qwen3 expert banks in a local model. Promote reused experts and evict cold entries first.
- [x] Expose the budget and measurements in the Mac app, Python SDK, CLI and local API. Keep grants and peer storage separate.

### Step 33 — Overlap local reads and Metal work

- [x] Read missing rows on a background thread while dispatching resident experts for the same token. Restore routing order before reduction.
- [x] Check mixed batches, failures, slot reuse, sorted prefill and generated token IDs. [Rotate the policies](examples/expert_cache.py) with the same expert payload budget.

### Step 34 — Prototype one native MoE block

- [x] Build a standalone [Rust and Metal experiment](backends/inferrax/README.md) with a pinned Inferrax checkout. Keep it outside distributed workers and release binaries.
- [x] Compare routing and numerical output against MLX on layer zero. Record projection reads, cache hits, evictions and Metal waits.

### Step 35 — Expand the local comparison

On the 24 GiB M5, three mixed runs with a 6,000 MiB expert pool delivered **27.24 decode tokens/s** in aggregate. Individual replies ranged from 16.71 to 40.39. Of 36 immediate repeats, 35 cleared 28. Only two of 24 other short prompts did. [See the workload, latency and limits](STABILITY.md) before choosing a budget.

- [x] Measure first use, repeats, prompt changes, code, prose and a longer prefill. Record process reads, token gaps and pressure. Compare fixed banks with a shared pool at equal weight capacity and sweep the pool budget separately.
- [x] Avoid unused cached forward passes. Submit selected file ranges together on supported Macs. Verify output IDs before comparing speeds.
- [x] Check [four native layers](backends/inferrax/README.md#compare-packed-gate-and-up-projections) and measure the cost of combining gate and up projections with and without route reuse.
- [ ] Compare fully resident MLX on a host with enough headroom. The development M5 reached memory pressure with an 8 GiB pool.

### Step 35.1 — Retain local weights and profile prompt changes

With a different prompt on each request, the 24 GiB M5 delivered **24.69 decode tokens/s** in two 12-request runs at 6,000 MiB with adaptive caching and asynchronous reads. Individual replies ranged from 17.93 to 31.04 tokens/s. In a separate [Swift bridge test](VALIDATION.md#version-0160-results), keeping one worker open cut the mean time for 12 complete requests from **54.60 to 24.67 seconds**, including process startup and reply delivery.

- [x] Add opt-in Mac sessions with fresh context, explicit unloading and an idle timeout.
- [x] Respect the local memory ceiling and resize between requests as headroom changes.
- [x] Profile routing waits, file reads, CPU time and Metal synchronization. Check identical outputs across policies on 12 distinct prompts.
- [ ] Sustain 35 decode tokens/s on every prompt. Keep the [changing-prompt benchmark](SWITCHING.md) separate from warm repeats.

### Step 35.2 — Measure local Metal decode with changing prompts

The [experimental decoder](METAL.md) supports the full 4-bit Qwen3-30B-A3B checkpoint on Apple silicon. It starts off. Enable **Experimental Metal decode** in the Mac expert cache controls or add `--experimental-metal` to a local cached MLX command.

On the 24 GiB M5 with a 6,000 MiB cache, all three changes together reached **24.98 decode tokens/s** across two runs with different prompts on every request, up from 24.43 with the same SDK. The second set of topics reached 23.90 compared with 23.64. For 128-token responses the rates were 27.57 and 27.34. The [kernel-only benchmark](METAL.md#m5-results) reached 25.89, 25.07 and 27.46 on those workloads. The 35 tokens/s goal remains open.

- [x] Select eight experts on Metal and verify groups of hot layers with one host check. Recompute from the first miss and restore subsequent attention positions.
- [x] Hint selected file ranges using the next router or recent activity, with a per-token budget and per-request history.
- [x] Fuse the quantized gate, up and SwiGLU operations. Check BF16 outputs against MLX and compare greedy token IDs on changed and held-out prompts.
- [ ] Reach at least 35 decode tokens/s on **every** changing prompt, including first use.

### Step 35.3 — Adapt local decoding to each request

Select **Adaptive Metal decode** in the Mac expert cache controls or add `--adaptive-metal` when starting a cached local MLX job. Use the [matching SDK](MODELS.md#set-up-one-backend). The default stays **Standard MLX**. The adaptive mode is experimental and can add latency.

On the 24 GiB M5 with a 6,000 MiB cache, adaptive mode reached **24.26 decode tokens/s** on the first 12 topics, **23.71** on a second set and **27.59** on longer replies. Standard MLX delivered 24.80, 22.91 and 27.34 respectively. None of the 48 adaptive responses reached 35. The [individual measurements](ADAPTIVE.md#m5-measurements) show where cache retention helped and where verification delayed delivery.

- [x] Propose continuations from the current request and check them against the full target model before emitting any token.
- [x] Let prefill routes and reuse guide retention in a bounded shared expert pool.
- [x] Choose between fused execution, GPU grouping and predictive reads during the response.
- [ ] Sustain 35 decode tokens/s on every changing prompt. Check the [method and measurements](ADAPTIVE.md) before choosing a mode.

### Step 35.4 — Change how local experts reach Metal

Use the [local expert guide](STORAGE.md) to compare the new options. All three are opt-in. The Mac app starts with **Standard MLX**. The matching SDK and local model stay in your own environment.

On one 24 GiB M5, combining three mapped layers and native execution raised decode throughput from **24.20 to 25.62 tokens/s** across 36 short replies with 24 different prompts. The same setup reached **28.70** across 12 longer replies compared with 28.42 on standard. Just one of the 48 combined responses reached 35. Each mixed-precision variant changed 23 of 24 complete short replies. See the [timings, quality checks and limitations](STORAGE.md#m5-measurements).

- [x] Share read-only mapped weights with MLX on a bounded number of layers. Reserve their full size inside the cache ceiling.
- [x] Calibrate the most frequently selected experts on separate inputs, keep those at 4 bits and compare 3-bit and 2-bit files on the rest. Measure output fidelity separately from speed.
- [x] Move streamed row copies and single-position expert operations into an optional C++ extension using MLX Metal.
- [ ] Sustain 35 decode tokens/s on every changed prompt with the original output.

### Step 35.5 — Reduce stalls when topics change

Choose **Streamlined Metal** in the local Mac model window to try these options. The [streaming guide](STREAMING.md) explains the cache limits, disk requirements and how to reproduce the measurements. The original 4-bit checkpoint is required. Standard MLX remains the default.

- [x] Keep space for a round of new selections when the cache is large enough. Compare two budgets and topic sets.
- [x] Limit promotion during prompt processing separately for each streamed layer. Count first reuse, copies and process reads.
- [x] Pack each expert's nine fields together without requantization. Check the source, layout and payload, and measure conversion, startup and request latency separately.
- [ ] Reach at least 35 decode tokens/s on **every** changed prompt with identical token IDs.

On an [M5 with 24 GiB](STREAMING.md#m5-measurements), reserving one decode step improved throughput from 24.07 to 25.40 tokens/s across 24 changing prompts at 5,120 MiB with three mapped layers and Native Metal. At 6,000 MiB the previous hybrid settings reached 25.64 tokens/s, ahead of all three options together at 23.81. Only one of 336 replies reached 35. All token IDs matched the reference.

### Step 35.6 — Test where the remaining decode time goes

The [decode guide](DECODE.md) covers the optional dynamic reserve and direct groups in **Streamlined Metal**. The [profiling guide](examples/STREAM_PROFILE.md) explains how to time ordinary generation, file access, copies and sampled Metal command buffers separately.

- [x] Measure per-token source page access, slot copies and sampled GPU execution on the same inputs. Include immediate warm replays.
- [x] Trigger the reserve only when recent selections repeatedly miss at the current budget. Check both recovery and the cost of switching back on new topics.
- [x] Compare direct views of small, aligned groups of packed rows against copying into the cache. Limit mapped bytes, verify every output and measure first-token and worst-response latency.
- [ ] Sustain 35 decode tokens/s on **every** changed prompt with the reference output.

On the [M5 test host](DECODE.md#m5-measurements), dynamic reservation raised the minimum from 15.54 to 16.17 tokens/s on 24 short answers at 6,000 MiB. Aggregate decode moved from 23.40 to 23.45. No configuration reached 35 on any of the 228 changing-prompt replies. Six of 12 immediate repeats did so in a separate profiling run.

### Discovery and computer trust

- [x] Display the Ramo version, platform, OS release, protocol and compatibility on discovered routes. Keep trust out of DNS-SD.
- [x] Reuse verified trust across desktop restarts and repeated SDK trials. Distinguish temporary callers and enforce revocation.
- [x] Use the desktop fingerprint for the SDK and benchmarks. Enforce the selected networks and existing pairings. End integrated sessions when disabled.
- [x] Keep the repetition count across benchmark runs in the same session and report the completed count separately from the prefix count.
- [x] Restore selected interfaces, browsing, offering and quota on relaunch. Save disabled states and keep safety pauses separate.
- [ ] Repeat on two updated physical Macs after each app restarts, then disable sharing and check revocation.

### Step 35.7 — Reduce time spent waiting for cold rows

On the 24 GiB M5, [four readers with immediate overlap](READS.md) finished 22 of 24 short replies faster than one reader. Including prompt processing, throughput rose from **16.13 to 17.65 tokens/s**. Decode alone rose from **24.31 to 25.14 tokens/s** and used 12.26% more process CPU time. In the Mac local model window, choose **Streamlined Metal → Use M5 test settings** to try this configuration. It requires the updated native extension.

- [x] Compare one, two and four simultaneous reads under the same memory limit. Track process reads relative to copied bytes, CPU time and tail latency across both prompt sets.
- [x] Measure when splitting a layer between hits and misses is worth the extra Metal submissions. Compare a single dispatch with asynchronous overlap by number of misses.
- [x] Compare keeping costly rows against keeping frequently selected rows. Select settings on the first schedule, freeze them and alternate run order on the held-out set.
- [ ] Sustain 35 decode tokens/s on every changed prompt while preserving the original token IDs.

### Step 35.8 — Shorten waits on individual misses

The [latency and placement comparison](LATENCY.md) covers three local policies and three ways of sharing work with a trusted M2 Pro. At 5,120 MiB, parallel projections raised M5 decode from 23.85 to 24.01 tokens/s on 24 prompts. Limiting the M2 to prompt processing kept decode at 23.85 tokens/s but increased generation time by 2.9% before uploads. Keep the four-reader Rows preset for now.

- [x] Compare one reader per expert with bounded parallel copies across the three projections of a single missing expert. Keep the same overall reader limit.
- [x] Measure time waiting in the reader queue separately from read advice, row copies and Metal submission. Test dispatch overhead on already resident pages.
- [x] Test whether backing off to fewer readers on small batches can keep the first-token gain while reducing CPU time and long token gaps. Repeat on changed prompts and longer replies with exact token checks.
- [x] Compare a mapped bank, the first streamed bank and selective prompt processing on a trusted peer under the same local cache limit. Measure upload and exchange costs separately.
- [ ] Reach 35 decode tokens/s on every changed prompt while preserving all token IDs.

### Step 35.9 — Reduce the time an answer spends waiting for weights

The [read and pipeline measurements](PARALLEL.md) show why **Skip repeat hints** defaults to **Off**. Filtering the last 4,096 loaded rows saved 53.8% of hint submissions at 5,120 MiB. Decode rose from 23.11 to 23.26 tokens/s on 24 short answers but fell from 27.59 to 25.55 on longer ones. Generating all answers took longer with the filter.

- [x] Measure advice and copy times by miss count and reuse, including fresh pools and 128-token replies.
- [x] Separate packing, exchange, provider IPC, transport estimate and conversion in a local timing fixture. Reuse one bank for two sets on the physical M2 Pro. Verify in-flight revocation with isolated identities.
- [x] Compare prompt-only delegation and overlapping independent requests on both Macs. Check every answer, measure latency and throughput separately and keep the benchmark local when the measured transfer would cost more.
- [ ] Measure the provider and transport components separately on the physical link with both agents upgraded. The older provider supports ordinary bank evaluation only.
- [ ] Sustain 35 decode tokens/s per changed prompt and outperform the matched M5 controls on two computers.

With 4,096 MiB of local cache, the M5 finished 24 answers in 60.09 seconds. The fastest two-Mac run finished in 60.79 seconds after a 21.21-second upload over USB networking. Alternating independent answers hid 95.8% of exchange time but took 64.64 seconds before upload costs. The automatic benchmark selected local execution for both latency and throughput.

### Step 35.10 — Test larger units of parallel work

- [x] Measure shared expert IDs, copies and page faults on the same pairs. Separate a second live KV cache from interleaving and group compatible expert rows while checking every output token.
- [x] Check the provider's capacity before placing an independent request. Compare one remote bank on one lane with the same bank on both. Reuse weights within the grant, include startup and verify release.
- [x] Repeat local, hybrid and grouped remote trials in reverse order on verified USB networking. Compare both prompt sets at the same cache budget, including the slowest answer.
- [ ] Verify a Thunderbolt IP route with two updated agents. Separate provider work from transport and require a gain on both prompt sets in both orders.

The [paired measurements](PAIRS.md) show that keeping two attention caches alive added 24 MiB. Alternating the two answers increased copies into the expert pool from 204 to 349 GiB. Grouping local expert work raised total throughput by 9–12% on the repeated local controls, but slowed individual answers. The M2 Pro's physical memory cannot hold a second resident copy of this checkpoint with a 2,048-token context. Its sustainable budget was unavailable. The benchmark keeps a request local when it cannot verify capacity or a speed advantage.

### Steps 35.11–35.22 — From individual experts to whole requests

- [x] Compare expert reuse and read scheduling under a fixed local memory budget. Check changed prompts separately from immediate repeats.
- [x] Test one expert bank, consecutive layers and independent requests. Keep verification and upload time separate from decode time.
- [x] Introduce a [pinned model catalog](CLUSTER_MODELS.md#smaller-models-and-benchmarks), with model access approved on each computer. Keep prepared files available after the session.
- [x] Add an [offline Qwen benchmark](macOS/QWEN_BENCHMARK.md) and a [paired public benchmark](macOS/PAIRED_BENCHMARK.md). Expose optional capacity readings to trusted requesters. The paired test needs a separate development runner.
- [ ] Qualify sustained 35 tokens/s across changing prompts on the M5. Compare complete sessions on matching physical machines, including verification and release.

### Desktop and PC node follow-up

- [x] Simplify the Mac home and desktop controls. Keep permissions, stop and revocation available.
- [x] Separate discovery and live offers from [transport costs](TRANSPORT.md). Measure an activation round trip on warm loopback connections.
- [x] Add an [installable Xfce image recipe](linux-live/) and a local diagnostic for Vulkan, VRAM and optional SSD reads.
- [x] Verify pairing and memory and CPU requests between an Apple silicon Mac and a physical Radeon PC. See [the scope of the checks](RESULTS.md).
- [ ] Compare serial and parallel storage reads on the installed PC under the same cache conditions.
- [ ] Verify a local Vulkan expert kernel against CPU output before advertising GPU inference. Measure repeated prompts, cache misses and eviction under a separate VRAM budget.

### Step 36 — Evaluate placement on physical computers

- [x] Measure a [USB network between two Macs](MODELS.md#qwen3-computation-over-usb-networking) with a one-bank control. Check which interface carried the traffic.
- [ ] Resolve the [complete-layer discrepancy](MODELS.md#checking-complete-layers) with one and two layers on the physical M2 Pro before using timings.
- [ ] Compare the best local policy against approved distributed runs over Wi-Fi and Thunderbolt. Include upload, prompt processing, decoding and revocation.

### DeepSeek on a Linux provider

- [x] Add an explicit AMD GPU opt-in, a Vulkan numerical check and a fixed 23 + 4 split over the existing authenticated channel.
- [x] Read missing experts on demand, overlap the shared branch with up to three readers and keep a bounded VRAM cache.
- [x] Replay three Metal reference sequences with a [Linux software Vulkan worker](linux-vulkan/README.md#test-and-reproduce). Check 82 position replies and exercise the real checkpoint over loopback.
- [ ] Compare output tokens on a physical RX 580, record cold and warm SSD reads, time to first token, throughput and peak host and device memory.

### Automatic clusters · 0.38

- [x] Name computers over authenticated connections, remember trusted names offline and save coordinator-owned groups.
- [x] Size new grants from current headroom and the local risk level. Retain system pressure checks, explicit revocation and model permissions.
- [x] Split RAM tests across available members. Route app and OpenCode generations to one eligible provider, retrying setup only before prompt processing. Scope integrated SDK connections to the selected group.
- [ ] Measure multi-provider generation and per-model latency before extending the current two-computer layer split.

### Adaptive generation · 0.39

- [x] Measure local setup, prompt processing and decode separately. Rank eligible peers by predicted completion time and current link costs.
- [x] Overlap known prompt positions and keep provider state ordered.
- [x] Preload eligible expert weights under the live Vulkan budget. Check numerical agreement separately from generation speed.

### Next placement decisions

Keep one backend for requests that need repeatable tokens. Prefer running the expert near its weights when that reduces measured delay. Keep a worker idle if scheduling it would increase completion time or compromise the host reserve. Compare with Infer Ring on the same checkpoint, quantization, prompts and hardware before claiming a speed advantage.

## Benchmarks

See the [trained model results](MODELS.md#measurements), [0.5.0 scheduler comparison](SCHEDULING.md#same-host-results) and the [0.4.0 expert experiment](BENCHMARKS.md). The table below is a broader evaluation plan. Measure three outcomes separately. **Capacity** asks whether the job fits. **Latency** asks how long one user waits. **Throughput** asks how many requests finish together. More available memory can improve capacity even when one response becomes slower.

For example, the theoretical minimum for sending 2 MiB over a 1 Gbit/s link is about 16.8 ms in one direction before protocol overhead. At 50 tokens per second, the entire time budget is 20 ms per token. This is why running an operation where its data lives is worth testing.

| Test | Compare | Record |
| --- | --- | --- |
| Discovery | Each link alone, then two links together | Time to appear, duplicate rows, stale routes, and reconnect time |
| Network | 4 KiB, 1 MiB, and 64 MiB in both directions | Median and 95th-percentile delay, useful bytes per second, and actual interface |
| Storage | Local RAM, local disk cache, and remote memory | Read and write time, peak resident bytes, swap activity, and errors |
| Single response | Best local implementation, same runtime locally, whole layers, and expert placement | Time to first token, tokens per second, long gaps, output differences, and peak memory per node |
| Parallel requests | One, two, then three peers issuing jobs from their own queues | Completed requests per minute, per-request latency, failures, and work per device |
| Recovery | Decline, revoke, unplug, sleep, worker exit, and memory pressure | Time to stop, bytes still reserved, stale permissions, and unaffected sessions |

Use the same inputs, model revision, context length, sampling rules, and quantization within a comparison. Separate cold starts from warmed runs. Start with ten repetitions per configuration, alternate run order, and report variation. Collect enough individual transfer samples to estimate tail latency. Record compute and network waits separately with local monotonic clocks. Do not subtract timestamps from different computers.

Publish a result only when the configuration and test method can be reproduced. Label estimates explicitly. Keep the local path available whenever distribution would make a supported job slower.

## Release checklist

Keep private experiments, machine-specific files and model weights outside the public repository.

### Repository checks

- [ ] Confirm the project name and check the provisional service name against the [IANA registry](https://www.iana.org/assignments/service-names-port-numbers/service-names-port-numbers.xhtml) before wider distribution.
- [x] Choose an [open-source license](https://opensource.org/licenses), add its full text, and review dependency and model redistribution terms. [GitHub's licensing guide](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository) explains why a public repository needs a license.
- [x] Add ignore rules for local state, credentials, signing files, build output, model weights, captures, and diagnostic logs.
- [x] Keep all documentation, UI strings, example data, and contributor instructions in English. Use relative paths and platform configuration APIs. Generate test identities at runtime.
- [ ] Review tracked files and history for secrets, personal details, machine-specific paths, network identifiers, and private screenshots. Enable [secret scanning](https://docs.github.com/en/code-security/secret-scanning/introduction/about-secret-scanning) and [push protection](https://docs.github.com/en/code-security/secret-scanning/introduction/about-push-protection) where available.

### Before wider distribution

- [ ] Provide simple install, update, and removal instructions for each tested platform. Verify them on clean machines. Document how to stop sharing and delete remembered device identities.
- [x] Document [contributions](CONTRIBUTING.md), [private security reporting](SECURITY.md) and [what providers can see](ARCHITECTURE.md#trust-and-privacy).
- [ ] Run automated build, protocol, quota, and lifecycle tests on all supported platforms. Use simulated peers in continuous integration and real machines for multicast, notification, and physical-link tests.
- [ ] Verify discovery, consent, transfers, and revocation on an isolated LAN. Confirm that each peer works alone and that direct sessions survive the loss of an unrelated peer.
- [ ] Complete an independent review of pairing, local caller isolation, and lease enforcement. Check signed release packages and publish a compatibility table that distinguishes tested, untested, and unsupported combinations.
