# Running the paired Qwen benchmark

**Ramo 0.39.0 uses saved computer trust for every paired run.** This includes computers you already trust when you upgrade. Once the provider is set up, a trusted requester can run either public order repeatedly, including after a restart. No one needs to open the benchmark panel on the provider.

The provider needs Ramo on Apple silicon, the verified model and enough free memory. Start the test from the matching development runner on the requester. The public SDK release does not include that runner. For a test with the app alone, use the [offline benchmark](QWEN_BENCHMARK.md).

## Set up the two Macs

1. On both Macs choose **Check for Updates… → Install Update → Install and Relaunch**. Verify that both show 0.39.0 and check the same network in **Settings → Networks**. Selecting a network enables discovery and on-demand sharing together. For a comparison, use AC power, at least 50% battery charge and no Low Power Mode. Finish other model jobs.
2. If the Macs have never connected, choose **Pair** under **Nearby**. Compare the full fingerprints on both screens. Confirm the 1 MiB request, choose **Trusted → Trust & allow** on the provider, then **Trust until revoked** on the requester. For an existing pair, check **Settings → Fingerprint & devices** on both Macs. If the requester uses a named cluster, include the provider in that cluster. [Computer trust](../RESOURCES.md#grant-and-revoke-access) covers all supported workloads within the provider's settings. **Once** and **Limited** do not cover this benchmark.
3. On both Macs open **Settings → Cluster models → Smaller models & benchmarks** and review access before enabling **Qwen3 30B A3B · 4-bit**. For a first install, use **Prepare now** or **Import** and wait for verification. After relaunch the provider can verify its existing copy offline when a trusted order arrives. The paired benchmark never downloads the model or transfers weights between Macs.
4. Check **On demand** in the provider’s memory diagnostics using the info button next to **Risk**. The benchmark requires 4,096 MiB, including a 2,048 MiB expert cache. Ramo recalculates the budget as memory use changes. At the default **Medium-high** risk, it uses up to 85% of the live maximum after the host reserve. On a 16 GiB Mac with a 2,048 MiB reserve, allow at least 6,867 MiB available for this setting. Leave extra room for fluctuations.
5. On the requester, enable **Settings → Fingerprint & devices → SDK & benchmarks**. Keep both apps open. The runner requires an existing pairing and exactly one visible provider on this link.

## Start and stop a run

On the requester, select the route and enable the public benchmark in the runner. Each order uses a fresh connection. The provider checks trust, the enabled network, model access and memory on each run. Each order selects three groups of four bundled prompts. A peer can send only the order and group numbers. The provider returns public token IDs, elapsed times, reserve, headroom and memory measurements.

On the provider, **Stop benchmark** in the main window ends only the current job. A trusted computer can start a new one. To disconnect this Mac and end all sessions, choose **Settings → Disconnect all**. Select networks again to reconnect. To stop current and future access from one computer, open **Fingerprint & devices** and choose **Revoke trust**.

Each native worker handles at most three groups, with fresh attention state per group, a 90-second idle limit and a five-minute lifetime. The worker stops on lost connection or memory pressure. These limits apply to the job. The saved trust decision persists.

## Check a trusted provider's memory

This check is optional. On the provider, open the info button next to **Risk** and turn on **Share memory diagnostics** once. This choice is off by default and persists across launches. Trusted computers on selected networks can then read the current estimate, reserve, live maximum, pressure flag and sharing budget. Basic cluster availability and the computer name are already visible to trusted computers without this option. Turn the switch off to stop sharing readings with all computers, or revoke an individual computer's trust.

On the requester, use the source checkout from this release. Open Ramo, enable **SDK & benchmarks**, and select one network with a single compatible provider. Use the existing verified pair. Keep `RAMO_AGENT` (the requester app's agent), `LINK` (network interface), `REQUESTER_FP` and `PEER_FP` (verified requester and provider fingerprints) in the local environment. Run from the repository root with Python 3.10 or later.

```sh
python3 -I -B examples/peer_capacity.py
```

The method `Client.capacity_snapshot(target, link=link, fingerprint=provider_pin)` uses a separate authenticated connection. No grant, model permission or worker is needed. The values stay out of public discovery. The command prints just the five fields and a Qwen memory check. Keep its output private.

If the current budget falls short, free memory or review the risk level. **Low**, **Medium**, **Medium-high** and **High** use up to 40%, 65%, 85% and 100% of the live maximum respectively. The setting affects all incoming workloads. Higher levels leave less room for your other apps. Memory pressure may prevent a run even when the displayed numbers look sufficient. The agent checks again at admission and startup. A successful reading guarantees neither free memory later nor permission to run.

## Checking numerical consistency

Ramo 0.33.0 changes how the M2 Pro processes the initial prompt in the offline and paired Qwen benchmarks. For short prompts it computes keys and values together. The router, longer projections and attention scores for five to eight prompt rows use an explicit sum order to reproduce the M5 calculation. The change leaves single-token decoding, general stage requests and the M5 path alone. It uses the real GPU reported by Metal. No architecture override is required.

To check the projections on an Apple silicon development Mac, run `RAMO_TEST_PREFILL=1 sh macOS/build.sh`. The test uses synthetic tensors for all 12 public prefix lengths. It compares 60 projections and 64 short attention cases with fixed M5 digests. A successful projection test is only the first check. Run both complete orders on the physical Macs before reporting throughput.

## Reading the result

Each order runs 27 requests with 32 output tokens each. The requester keeps 15 and the provider runs 12. Compare the time to the first complete answer, last answer and final release against all 27 running locally in the same order. Aggregate throughput counts all 864 tokens in the session. It does not measure how fast one conversation decodes. A local simulation cannot establish a speedup on two computers.

## If a public group stops

On the provider, look for a local notice in Ramo. From 0.30.1, checkpoint verification, worker startup, memory protection and generation failures have distinct notices. A reference mismatch identifies the order and group using one-based numbers, as in the offline benchmark. The worker discards incorrect replies. The requester receives no private error details. From 0.31.0 the two Macs can also identify the first mismatched public prompt in a failed group. With 0.33.0 on both Macs, a rejected reply can also identify the first different token, counted from 1 to 32. The position is diagnostic only. Both agents still require the original full-answer hashes. No partial group counts toward throughput. A generic disconnection alone does not establish a mismatch or a memory problem.

For an authorized public group, the requester can also distinguish a worker failure from a stop to protect memory. These fixed codes carry no worker output, prompt text or device information. An interrupted connection may still give only a generic closure.

To retry, check the provider's available memory and start a fresh order from the requester. Interrupting a run leaves the trust decision in place.
