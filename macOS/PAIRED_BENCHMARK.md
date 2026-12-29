# Running the paired Qwen benchmark

**Ramo 0.36.0 uses saved computer trust for every paired run.** This includes computers you already trust when you upgrade. Once the provider is set up, a trusted requester can run either public order repeatedly, including after a restart. No one needs to open the benchmark panel on the provider.

The provider needs Ramo on Apple silicon, the verified model and enough free memory. Start the test from the matching development runner on the requester. The public SDK release does not include that runner. For a test with the app alone, use the [offline benchmark](QWEN_BENCHMARK.md).

## Set up the two Macs

1. On both Macs choose **Check for Updates… → Install Update → Install and Relaunch**. Verify that both show 0.36.0 and select the same network. For a comparison, use AC power, at least 50% battery charge and no Low Power Mode. Finish other model jobs.
2. On the provider, open **Fingerprint & devices** and check the requester's full fingerprint against the one on the requesting Mac. Verify that the provider trusts the requester. [Computer trust](../RESOURCES.md#grant-and-revoke-access) covers all supported workloads within the provider's settings. **Once** and **Limited** do not cover this benchmark.
3. On both Macs open **Cluster models → Smaller models & benchmarks** and review access before enabling **Qwen3 30B A3B · 4-bit**. For a first install, use **Prepare now** or **Import** and wait for verification. After relaunch the provider can verify its existing copy offline when a trusted order arrives. The paired benchmark never downloads the model or transfers weights between Macs.
4. On the provider, enable **Offer memory** on the chosen network and set **Sharing limit** to at least 4,096 MiB. This limit also applies to other approved workloads. Keep at least 4,096 MiB available beyond the host reserve. A 16 GiB Mac needs at least 6,144 MiB available. The process budget includes a 2,048 MiB expert cache.
5. On the requester, enable **SDK & benchmarks** and **Browse nearby** on the selected network. Keep both apps open. The runner requires an existing pairing and exactly one visible provider on this link.

## Start and stop a run

On the requester, select the route and enable the public benchmark in the runner. Each order uses a fresh connection. The provider checks trust, the enabled network, model access and memory on each run. Each order selects three groups of four bundled prompts. A peer can send only the order and group numbers. The provider returns public token IDs, elapsed times, reserve, headroom and memory measurements.

On the provider, **Stop benchmark** in the main window ends only the current job. A trusted computer can start a new one. To pause incoming requests, turn off **Offer memory**. To stop current and future access from one computer, open **Fingerprint & devices** and choose **Revoke trust**.

Each native worker handles at most three groups, with fresh attention state per group, a 90-second idle limit and a five-minute lifetime. The worker stops on lost connection or memory pressure. These limits apply to the job. The saved trust decision persists.

## Check a trusted provider's memory

This check is optional. On the provider, open **Sharing limit** and turn on **Share memory diagnostics** once. This choice is off by default and persists across launches. While **Offer memory** is on, any computer trusted by this provider on an enabled network can read the current estimate, reserve, live maximum, pressure flag and saved limit. Turn the switch off to stop sharing readings with all computers, or revoke an individual computer's trust.

On the requester, use the source checkout from this release. Open Ramo, enable **SDK & benchmarks** and **Browse nearby**, and select one network with a single compatible provider. Use the existing verified pair. Keep `RAMO_AGENT` (the requester app's agent), `LINK` (network interface), `REQUESTER_FP` and `PEER_FP` (verified requester and provider fingerprints) in the local environment. Run from the repository root with Python 3.10 or later.

```sh
python3 -I -B examples/peer_capacity.py
```

The method `Client.capacity_snapshot(target, link=link, fingerprint=provider_pin)` uses a separate authenticated connection. No grant, model permission or worker is needed. The values stay out of public discovery. The command prints just the five fields and a Qwen memory check. Keep its output private.

A low saved limit and low available memory are independent. If the limit is too low, **Use 4,096 MiB for the Qwen3 benchmark** fills the field when the current estimate allows it. Review the risk and press **Save limit** to change the quota. Memory pressure may prevent a run even when the displayed numbers look sufficient. The agent checks again at admission and startup. A successful reading guarantees neither free memory later nor permission to run.

## Checking numerical consistency

Ramo 0.33.0 changes how the M2 Pro processes the initial prompt in the offline and paired Qwen benchmarks. For short prompts it computes keys and values together. The router, longer projections and attention scores for five to eight prompt rows use an explicit sum order to reproduce the M5 calculation. The change leaves single-token decoding, general stage requests and the M5 path alone. It uses the real GPU reported by Metal. No architecture override is required.

To check the projections on an Apple silicon development Mac, run `RAMO_TEST_PREFILL=1 sh macOS/build.sh`. The test uses synthetic tensors for all 12 public prefix lengths. It compares 60 projections and 64 short attention cases with fixed M5 digests. A successful projection test is only the first check. Run both complete orders on the physical Macs before reporting throughput.

## Reading the result

Each order runs 27 requests with 32 output tokens each. The requester keeps 15 and the provider runs 12. Compare the time to the first complete answer, last answer and final release against all 27 running locally in the same order. Aggregate throughput counts all 864 tokens in the session. It does not measure how fast one conversation decodes. A local simulation cannot establish a speedup on two computers.

## If a public group stops

On the provider, look for a local notice in Ramo. From 0.30.1, checkpoint verification, worker startup, memory protection and generation failures have distinct notices. A reference mismatch identifies the order and group using one-based numbers, as in the offline benchmark. The worker discards incorrect replies. The requester receives no private error details. From 0.31.0 the two Macs can also identify the first mismatched public prompt in a failed group. With 0.33.0 on both Macs, a rejected reply can also identify the first different token, counted from 1 to 32. The position is diagnostic only. Both agents still require the original full-answer hashes. No partial group counts toward throughput. A generic disconnection alone does not establish a mismatch or a memory problem.

For an authorized public group, the requester can also distinguish a worker failure from a stop to protect memory. These fixed codes carry no worker output, prompt text or device information. An interrupted connection may still give only a generic closure.

To retry, check the provider's available memory and start a fresh order from the requester. Interrupting a run leaves the trust decision in place.
