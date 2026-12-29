# Offline Qwen benchmark for Apple silicon

This benchmark, introduced in 0.28.0, measures how quickly one Mac can complete the background work of a two-computer experiment. It does not measure a second computer or a network. You do not need Python, a developer account, a cable, a trusted peer or an active memory offer.

## Run on a Mac

1. Use an Apple silicon Mac with Metal and macOS 15 or later. Connect power. For a comparison run, charge the battery to at least 50%, turn off Low Power Mode and finish other model jobs.
2. In Ramo, choose **Check for Updates… → Install Update → Install and Relaunch**. For a first install, use the [0.37.0 DMG](https://github.com/andoma93/Ramo/releases/tag/v0.37.0). The app is ad hoc signed and has no Apple notarization.
3. Open **Cluster models → Smaller models & benchmarks** and review the permission for **Qwen3 30B A3B · 4-bit**. Model permission also covers the normal cluster features, including preparation by approved callers. You can leave sharing and SDK access off for this local benchmark.
4. Choose **Import** for the exact local checkpoint, or **Prepare now** for a download of about 16 GiB. Keep an extra 5 GiB free. If you already have this revision, verify it again. Wait until it is ready.
5. Choose **Benchmark…** and **Run 24 public prompts**. Keep the panel open. Cancel to stop. If the run reports insufficient memory, wait until the system has enough headroom. The memory-sharing slider does not control this local job.
6. Use **Copy report JSON** to copy timings, memory measurements, the public revision and match count. The report excludes prompts, token IDs, network addresses, identities and file paths. Nothing is submitted automatically.

The worker processes three groups of four requests in each of two orders. Each prompt has a fresh attention cache and exactly 32 output tokens. Ramo verifies every output against the bundled public references. A mismatch or interruption discards the result. Each order includes file verification and worker startup and release. A group time covers all four complete answers. The first-token measurement is internal to the helper.

The local process budget is 4,096 MiB, including a 2,048 MiB expert cache. The protected host reserve is the larger of 2,048 MiB and one eighth of physical memory. A 16 GiB Mac therefore needs at least 6,144 MiB available to start. Memory pressure or crossing the reserve stops the run. The report shows sampled peaks and logical KV bytes. Allocated KV capacity is higher.

## Optional Terminal command

Run from the directory containing the preview app. The command requires the verified files already in Ramo's private model store. It cannot download weights, accept custom prompts or start a listener.

```sh
./Ramo.app/Contents/MacOS/ramo-agent --benchmark-qwen --allow-public-prompts
```

The packaged benchmark is local. It never uses an existing trust decision to share text. The separate [paired benchmark](PAIRED_BENCHMARK.md) uses only built-in group identifiers. From 0.32.0 a trusted requester can start it whenever the provider offers enough memory on the selected network and has enabled and prepared Qwen3.
