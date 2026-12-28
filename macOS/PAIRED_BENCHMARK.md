# Running the paired Qwen benchmark

Ramo 0.31.0 can run three groups of four complete requests for one trusted requester on Apple silicon. The provider needs only Ramo, the verified model and enough free memory. The requester needs the matching development runner. The desktop release does not launch a paired test automatically.

## Before the test

1. On both Macs choose **Check for Updates… → Install Update → Install and Relaunch**. Verify that both show 0.31.0. Select the same network. For a comparison, use AC power, at least 50% battery charge and no Low Power Mode. Finish other model jobs.
2. On each Mac open **Cluster models**. Enable **Qwen3 30B A3B · 4-bit** only after reviewing model access. Use **Prepare now** or **Import**, then wait for verification. An existing copy of the exact revision can be verified again. No model weights move between Macs.
3. On the provider run the [offline benchmark](QWEN_BENCHMARK.md) first. It requires no network permission. Keep the report to check whether the provider can finish the groups quickly enough.
4. Check the requester's full fingerprint in **Fingerprint & devices** on both Macs. This experiment requires the provider to already trust that computer. Trust has a broader scope and persists independently. Skip the test if that grant is inappropriate.
5. On the requester, enable **SDK & benchmarks** and **Browse** on the selected network. Keep Ramo open. The runner requires exactly one visible provider on this link and an existing pairing with that provider.

## Check a trusted provider's memory

On the provider, open **Sharing limit** and turn on **Share memory diagnostics** once. This choice is off by default and persists across launches. While **Offer memory** is on, any computer trusted by this provider on an enabled network can read the current estimate, reserve, live maximum, pressure flag and saved limit. Turn the switch off to stop sharing readings with all computers, or revoke an individual computer's trust. This setting does not approve the public benchmark.

On the requester, use the source checkout from this release. Open Ramo, enable **SDK & benchmarks** and **Browse nearby**, and select one network with a single compatible provider. Use the existing verified pair. Keep `RAMO_AGENT` (the requester app's agent), `LINK` (network interface), `REQUESTER_FP` and `PEER_FP` (verified requester and provider fingerprints) in the local environment. Run from the repository root with Python 3.10 or later.

```sh
python3 -I -B examples/peer_capacity.py
```

The method `Client.capacity_snapshot(target, link=link, fingerprint=provider_pin)` uses a separate authenticated connection. No grant, model permission, benchmark slot or worker is needed. The values stay out of public discovery. The command prints just the five fields and a Qwen memory check. Keep its output private.

A low saved limit and low available memory are independent. If the limit is too low, **Use 4,096 MiB for the Qwen3 benchmark** fills the field when the current estimate allows it. Review the risk and press **Save limit** to change the quota. Memory pressure may prevent a run even when the displayed numbers look sufficient. The agent checks again at admission and startup. A successful reading guarantees neither free memory later nor permission to run.

## Allow one comparison

On the provider, enable **Offer memory** on the chosen network with **Sharing limit** set to at least 4,096 MiB. This limit also affects ordinary approved workloads. Keep at least 4,096 MiB available beyond the host reserve. A 16 GiB Mac needs at least 6,144 MiB available. The process budget includes a 2,048 MiB expert cache.

When the requester is ready, open **Cluster models → Qwen3 → Benchmark… → Allow a peer**. Choose the verified fingerprint, select **I approve only these public groups for this requester** and click **Allow for 10 minutes**. You can close the sheet. Use **Revoke** in the sheet or main window to stop. After the test, restore your previous sharing preferences.

The requester must explicitly enable the public benchmark and select the route. Each order uses a separate connection. The peer sends only an order and a group number for this operation. Prompt text, arbitrary token sequences, model paths and generation settings are not accepted. The provider returns public token IDs, elapsed times, reserve, headroom and memory measurements. Standard peer discovery and cluster permissions still apply.

The permission is temporary and limited to one run in each of two orders. It ends on expiry, completion, revocation, disabling the model or stopping the offer. Quitting Ramo clears it. One native worker handles at most three groups, with fresh attention state per group, a 90-second idle limit and a five-minute lifetime. The worker stops on lost connection or memory pressure. Computer trust is unchanged.

## Reading the result

Each order runs 27 requests with 32 output tokens each. The requester keeps 15 and the provider runs 12. Compare the time to the first complete answer, last answer and final release against all 27 running locally in the same order. Aggregate throughput counts all 864 tokens in the session. It does not measure how fast one conversation decodes. A local simulation cannot establish a speedup on two computers.


## If a public group stops

On the provider, look for a local notice in Ramo. From 0.30.1, checkpoint verification, worker startup, memory protection and generation failures have distinct notices. A reference mismatch identifies the order and group using one-based numbers, as in the offline benchmark. The worker discards incorrect replies. The requester receives no private error details. From 0.31.0 the two Macs can also identify the first mismatched public prompt in a failed group. The label identifies a full reply. It cannot locate the first differing token. No partial group counts toward throughput. A generic disconnection alone does not establish a mismatch or a memory problem.

For an authorized public group, the requester can also distinguish a worker failure from a stop to protect memory. These fixed codes carry no worker output, prompt text or device information. An interrupted connection may still give only a generic closure.

If an approved order is interrupted, the remaining temporary permission ends. Confirm memory headroom again and grant a new comparison only when ready. Persistent computer trust is unchanged.
