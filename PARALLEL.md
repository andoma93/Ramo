# Read hints and overlapping Qwen3 requests

Step 35.9 measures changes at two different levels. A reader can skip a redundant file hint within one answer. A pipeline can give the GPU work from a second answer while a bank request is in flight. One answer still needs its previous token before it can generate the next one.

## Settings and measurements

Use the [0.26.0 SDK](MODELS.md) and [build Native Metal](STORAGE.md#build-native-metal) inside its trusted MLX environment. With **Streamlined Metal**, asynchronous reads and Native Metal enabled, **Skip repeat hints** accepts Off, 2,048, 4,096 or 8,192 rows. The SDK spelling is `hint_window`. Off is the default.

For each missing expert the worker always copies all nine original tensor fields. A positive window suppresses only file advice when the same layer and expert were loaded within the last N row loads. Hits do not count as loads. Every ID in a batch sees the same prior history. The bounded history belongs to one pool and contains no tensors or prompts. It resets after a failed read, a resize or an unload.

The M5 with 24 GiB used the full 48-layer Qwen3-30B-A3B 4-bit MLX checkpoint, CPython 3.13, MLX and MLX Metal 0.33.0 (macOS 15 arm64 wheels), and MLX-LM 0.32.2. The initial 6,000 MiB control changed capacity, so we discarded its timings. The comparisons below all kept 5,120 MiB active, three mapped layers, adaptive read parallelism with up to four readers and immediate overlap. We checked pressure, full token counts and SHA-256 digests of the token IDs against the same step 35.6 references. Memory pressure was normal at the recorded boundaries.

### Changing prompts

Each window started a fresh worker per set with an empty expert pool. The OS file cache was left alone. We ran the [first 12 topics](examples/results/hints-changes-m5.csv) in ascending window order and the [second 12 topics](examples/results/hints-held-m5.csv) in reverse order. Every answer used a fresh attention cache. The first request in each worker counts toward the result.

| Recent rows | Decode tokens/s | Min–max | Generation tokens/s | First token ms | P95 gap ms | CPU ms/gap | File advice submissions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 23.11 | 13.50–33.42 | 16.43 | 604 | 56.6 | 36.4 | 32,318 |
| 2,048 | 22.93 | 17.36–33.53 | 16.17 | 564 | 72.8 | 34.3 | 20,180 |
| 4,096 | 23.26 | 16.22–32.65 | 16.16 | 643 | 64.9 | 32.8 | 14,944 |
| 8,192 | 20.21 | 12.91–32.12 | 13.55 | 783 | 77.0 | 32.9 | 10,815 |

Decode divides all gaps after the first token by their combined duration. Generation includes the prompt and excludes model startup. First token and within-reply p95 gap are medians. CPU measures process time summed across threads. The 4,096-row window saved 53.8% of submissions but finished the full workload slightly later. The first replies from the two fresh workers took 739 and 1,067 ms to emit the first token with advice always enabled, compared with 757 and 1,039 ms at 4,096. A single pass cannot isolate small policy differences from file residency or background load.

On [12 answers of 128 tokens](examples/results/hints-long-m5.csv), always advising reached 27.59 decode tokens/s (22.41–33.63) and 24.59 including the prompt. Skipping recent hints at 4,096 reached 25.55 (19.33–31.29) and 22.53 respectively. No short or long answer in these comparisons sustained 35 decode tokens/s.

### Where a hint helps

Two separate instrumented passes over the first 12 topics tracked a 4,096-row history. The [control](examples/results/hints-profile-0-m5.csv) advised all rows. The [filtered pass](examples/results/hints-profile-4096-m5.csv) skipped recent ones. The same 23,980 of 31,054 rows loaded after the first token had appeared recently. The table shows mean microseconds per decode batch, including skipped advice at zero cost. Native copy includes page faults.

| Decode case | Batches per pass | Control advice | Control copy | Filtered advice | Filtered copy |
| --- | ---: | ---: | ---: | ---: | ---: |
| One miss, recently loaded | 3,338 | 35.50 | 106.96 | 0 | 215.93 |
| One miss, outside history | 1,451 | 119.95 | 595.02 | 116.93 | 519.87 |
| Two misses, one recent | 1,071 | 181.05 | 687.80 | 119.86 | 749.35 |
| Two misses, both recent | 1,426 | 60.52 | 238.79 | 0 | 418.35 |
| All decode batches | 11,836 | 134.66 | 430.13 | 69.40 | 549.45 |

The native copy cost for recently loaded rows rose enough to outweigh saved advice time. A previous load does not guarantee that the mapped source pages remain in memory. The default continues to issue advice. These timers overlap with other work and are excluded from the headline comparison.

### Reproduce the local comparison

From the repository root set `MODEL_DIR` to the trusted checkpoint. For older systems without vector read advice the detailed comparison stops.

```sh
py=ramo-mlx/bin/python
measure() {
  "$py" -I -B examples/expert_stability.py --cpu --gpu --model "$MODEL_DIR" \
    --policy adaptive_async-5120 --native-metal --mapped-layers 3 \
    --readers 4 --read-policy adaptive --read-counters "$@"
}
for n in 0 2048 4096 8192; do
  measure --changes --tokens 32 --hint-window "$n" > "w$n.csv" || exit 1
done
"$py" -I -B examples/compare_stability.py w0.csv w2048.csv w4096.csv w8192.csv > measured.csv
"$py" -I -B examples/summarize_reads.py measured.csv examples/results/decode-changes-m5.csv
measure --changes --tokens 32 --hint-window 4096 --hint-profile > detail.csv
"$py" -I -B examples/summarize_hints.py detail.csv examples/results/decode-changes-m5.csv
```

For the other 12 topics use `--held-out` with `decode-held-m5.csv`. For the longer comparison use `--changes --tokens 128` and `decode-long-m5.csv`. Repeat the detailed profile with window zero. Keep each schedule in separate output files.

## Independent answers with one reusable bank

[The benchmark](examples/parallel_banks.py) loads the full model once and processes both sets of 12 public prompts in one worker. A remote run uploads one 324 MiB bank at layer index 3, the first streamed MoE layer, once per grant. The requester retains the router, attention, the other banks and all KV caches. The provider receives the selected experts, scores and hidden states for this layer. One SDK thread owns the connection, and only the model thread operates on MLX arrays.

- `local` runs one answer at a time on the M5. `interleaved` runs two independent answers on that same Mac, alternating their forward passes.
- `prefill` delegates this bank for prompt processing only. All 32 decode steps per answer stay local. There are 24 calls per grant.
- `serial` delegates the bank for the prompt and each decode step of one answer at a time. `overlap` delegates the same 792 calls while alternating two independent answers. A pending result for one sequence can return while the other makes progress. Each sequence preserves its own token order.

Every run checks prompt lengths, token counts and the digest of each answer. A budget change, incomplete bank, changed output or failed release invalidates the run. The two sets share a warm pool, so the second set starts with a different pool state from the read-hint comparison. Each row represents one pass, 768 tokens in total. Small differences need repetition in reverse order.

### What the clocks measure

- **Throughput** divides 768 by wall seconds for both schedules, including prompt processing and per-answer checks. The second rate adds the bank upload once. Both exclude model startup, connection setup and teardown.
- **Decode** is the median individual answer rate over the 31 gaps after its first token. **First** and **End** are median milliseconds to first and last token, counted from the start of the individual request or pair. A higher total rate can coincide with longer waits for each person.
- **Exchange** covers the SDK call on the worker thread. **Overlap** intersects exchange intervals with time spent in the owner's forward passes. It measures concurrent wall time, including CPU work. It does not measure simultaneous GPU utilization or guaranteed time saved.
- `pack_ms` includes routing and encoding after the preceding MLX operations have been evaluated. `convert_ms` covers the local conversion of the reply. `wait_ms` measures the owner's exposed wait for the pending result and can include queue scheduling. These timers are not additive.

### M5 controls at 5,120 MiB

A separate native helper on the same M5 isolates the cost of crossing a process boundary. It uses pipes and the original Qwen3 bank without a network or peer grant.

| Mode | Wall s | Throughput | With upload | Decode | First ms | End ms | Upload s | Exchange ms | Overlap ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Local](examples/results/pipeline-local-m5.json) | 43.27 | 17.75 | 17.75 | 25.46 | 475 | 1,705 | 0 | 0 | 0 |
| [Interleaved](examples/results/pipeline-interleaved-m5.json) | 42.77 | 17.96 | 17.96 | 11.17 | 806 | 3,668 | 0 | 0 | 0 |
| [Helper prefill](examples/results/pipeline-helper-prefill-m5.json) | 44.75 | 17.16 | 16.70 | 25.34 | 559 | 1,751 | 1.24 | 833.7 | 0 |
| [Helper serial](examples/results/pipeline-helper-serial-m5.json) | 45.80 | 16.77 | 16.36 | 25.18 | 549 | 1,806 | 1.14 | 491.2 | 0 |
| [Helper overlap](examples/results/pipeline-helper-overlap-m5.json) | 43.78 | 17.54 | 17.09 | 11.43 | 920 | 3,810 | 1.16 | 554.3 | 551.3 |

The helper hid almost the entire exchange in overlap mode. It still finished behind both local controls. Across 792 calls the mean pack, helper exchange and conversion costs were 0.418, 0.700 and 0.011 ms. The helper measured 0.575 ms inside the exchange on average. Packing and merging remain on the model thread.

### Optional provider timing

The [timing extension](agent/README.md) requires both agents to support operation `0x07` (0.26.0). The provider times the native helper request, including IPC. The requester times the enclosing socket write and read. Their difference estimates the transport cost including TLS, agent work and scheduling. The remaining exchange time is the local SDK bridge. No clock synchronization is required. An invalid duration or malformed output aborts the run. Older v3 peers keep using `0x03` and report unavailable components as `null`.

With two local 0.26.0 agents and a real native helper, 32 small synthetic calls averaged 644 µs for the socket round trip, 581 µs for provider IPC and processing and 63 µs for the remainder. These numbers apply only to the loopback fixture. A separate in-flight revocation test verified worker cancellation, rejection of late results and removal of the persistent permission using temporary identities.

### M5 and M2 Pro over USB networking at 4,096 MiB

The USB link reappeared after a disconnect. Both computers selected it again in Ramo. Only the USB interface carried the benchmark sessions. The Thunderbolt bridge was inactive. The M5 used SDK 0.26.0 with its installed 0.23.0 desktop identity. The 16 GiB M2 Pro ran 0.22.0. All three sessions used the existing trusted pairing and checked the selected route. Each requested a 384 MiB grant, transferred 324 MiB once, reused the bank for both sets and verified zero remaining payload before closing. The operator did not have to approve again. We left the pairing intact.

The M5 could no longer start a matched 5,120 MiB pool. We lowered the budget to 4,096 MiB for all five runs here, including both local controls. We ran overlap, prefill, serial, local, then interleaved. The cable runs used the standard v3 exchange. The recorded times separate packing, exchange, exposed wait and conversion. Separating the provider and transport on these physical computers will require newer agents on both ends.

| Mode | Wall s | Throughput | With upload | Decode | First ms | End ms | Upload s | Exchange ms | Overlap ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Local](examples/results/pipeline-usb4096-local-m5.json) | 60.09 | 12.78 | 12.78 | 17.97 | 696 | 2,355 | 0 | 0 | 0 |
| [Interleaved](examples/results/pipeline-usb4096-interleaved-m5.json) | 64.05 | 11.99 | 11.99 | 7.42 | 1,213 | 5,375 | 0 | 0 | 0 |
| [M2 prefill](examples/results/pipeline-usb4096-peer-prefill-m5.json) | 60.79 | 12.63 | 9.37 | 18.42 | 725 | 2,414 | 21.21 | 802.9 | 0 |
| [M2 serial](examples/results/pipeline-usb4096-peer-serial-m5.json) | 63.87 | 12.02 | 8.98 | 16.63 | 720 | 2,575 | 21.63 | 3,207.4 | 0 |
| [M2 overlap](examples/results/pipeline-usb4096-peer-overlap-m5.json) | 64.64 | 11.88 | 8.96 | 7.76 | 1,377 | 5,348 | 21.09 | 3,315.4 | 3,177.4 |

Delegating the prompt alone avoided 768 decode calls. The serial and overlapping modes made 792 calls each. Mean packing, exchange and conversion in overlap mode were 0.482, 4.186 and 0.015 ms per call. The owner spent 139 ms waiting, down from 3,227 ms in serial mode. Despite hiding 95.8% of exchange time, alternating independent requests added 0.77 seconds of wall time relative to serial delegation. It also more than doubled the median response time. The remaining work on the M5 dominates. This test cannot attribute the extra time to any one source of contention.

Even without a peer, alternating two answers on the M5 took 3.96 seconds longer than processing one at a time. Adding the M2 to the paired schedule took another 0.59 seconds before upload. This makes local handling of two sequences a priority for profiling.

The closest remote result was prefill only. Including its upload, throughput was 26.7% below the sequential M5. Without the upload it was 1.1% lower. With only one run per configuration this small warm difference is inconclusive. The 18.42 median decode rate excludes prompt processing and cannot establish a faster response. Both benchmark goals chose local execution for every physical candidate.

### Run and compare

Use the trusted Python environment from the local comparison. Set `MODEL_DIR` to the original checkpoint. The benchmark requires Native Metal, the cache size shown and normal memory pressure. For the controls using a separate local process set `RAMO_TEST_EXPERT` to the trusted native helper inside the built Ramo app.

```sh
py=ramo-mlx/bin/python
measure_bank() {
  "$py" -I -B examples/parallel_banks.py --model "$MODEL_DIR" --cpu --gpu --cache-mib "$BUDGET" "$@"
}
BUDGET=5120
measure_bank --mode local > local-5120.json
measure_bank --mode interleaved > interleaved-5120.json
for mode in overlap prefill serial; do
  measure_bank --mode "$mode" --helper "$RAMO_TEST_EXPERT" > "helper-$mode.json" || exit 1
done
```

For the physical run, enable **SDK & benchmarks** and **Browse nearby** on the requester. On the already paired provider enable **Offer memory** with at least 384 MiB. Select the same direct link on both computers. Verify both public fingerprints in **Fingerprint & devices**. Set `REQUESTER_FP`, `PEER_FP`, `LINK` and the trusted requester executable `RAMO_AGENT` locally. Use only a model you have permission to share. The example refuses new pairings. It requires exactly one compatible provider on the selected link.

```sh
BUDGET=4096
measure_peer() {
  measure_bank --agent "$RAMO_AGENT" --link "$LINK" --fingerprint "$PEER_FP" \
    --requester-fingerprint "$REQUESTER_FP" --share-weights --share-activations "$@"
}
for mode in overlap prefill serial; do
  measure_peer --mode "$mode" > "peer-$mode.json" || exit 1
done
measure_bank --mode local > local.json
measure_bank --mode interleaved > interleaved.json
"$py" -I -B examples/summarize_pipeline.py local.json interleaved.json peer-*.json
```

Add `--timed-provider` only when both agents support the timing extension. The [offline comparison](examples/summarize_pipeline.py) checks schedule order, token digests, call counts, budget, SDK version, duration consistency and release. To inspect the recorded measurements without loading a model or contacting a peer, use the matching SDK and run the following command.

```sh
p=examples/results/pipeline-usb4096
"$py" -I -B examples/summarize_pipeline.py "$p-local-m5.json" "$p-interleaved-m5.json" "$p"-peer-*.json
```

Use `measure_peer --mode auto --goal throughput --control local.json --candidate peer-prefill.json` for a **new benchmark**. This option applies only to the example. It selects a physical candidate only if both 12-prompt sets beat the sequential local control after charging each set half of the single upload. With `--goal latency`, every individual answer must also finish sooner after allocating one twenty-fourth of the upload to it. Otherwise the benchmark runs locally without opening a grant. Only use fresh measurements from the same model, host pair and link. The files omit network and computer identifiers, so they cannot check that association. A selected remote run still verifies the actual pairing and permission. A failure during generation stops the run.

## Two-sequence experiments in step 35.10

These are opt-in [benchmark modes](examples/parallel_banks.py) with the same model, prompts, token checks and cache limit. The regular app still generates one answer at a time.

- `dual` retains two KV caches while decoding the answers sequentially. `interleaved` switches answers each step.
- `grouped` keeps attention, router scores, weighted reductions and sampling separate. It combines two independent tokens into one expert gather per layer. Each position sees only its own KV cache.
- `independent` sends the fourth expert bank for the first answer to the provider while the second answer runs entirely on the requester. It uses 396 calls. Full replication would require at least 16,571 MiB for this checkpoint and a 2,048-token KV cache, before scratch space. The SDK's `ramo.placement.plan_independent` reports the authorized capacity and missing prerequisites. Current grants do not authorize a full replica.
- `grouped_peer` combines two decode positions into a single provider frame. Two separate prefix calls and 32 combined calls per pair give 408 exchanges.
- `hybrid` overlaps one remote prefix with one local prefix, then runs the paired decode locally. It needs 12 exchanges.

Use `measure_bank --mode grouped --profile-pairs` to collect shared IDs, copies, KV allocation, evictions, page faults and process reads. Repeat with `local`, `dual` and `interleaved`. Timing comparisons reject instrumented records.

### Verify a new connection

Run the following from the repository root with the trusted environment and pairing described above. Choose the active IP interface in Ramo on both Macs. A USB cable alone cannot qualify a Thunderbolt route. The Thunderbolt comparison requires Ramo 0.26.0 on both ends and the timed evaluation extension.

```sh
"$py" -I -B examples/cluster_trial.py --against grouped --mode hybrid \
  --cpu --gpu --cache-mib 4096 --model "$MODEL_DIR" \
  --agent "$RAMO_AGENT" --link "$LINK" --fingerprint "$PEER_FP" \
  --requester-fingerprint "$REQUESTER_FP" --share-weights --share-activations \
  --require-transport thunderbolt --timed-provider > calibration.json
```

The controller starts four fresh processes in local, peer, peer, local order. Each peer run uses a separate approved grant and one upload. The route check uses the OS interface topology, assigned IP, active status, selected agent probe and live grant. Use `--require-transport usb` for USB networking. Compare `--against local` for sequential latency and `--against grouped` for paired throughput. Check `verdict.qualified` for both sets in both orders, including upload and process costs. The 35 tokens/s floor is a separate verdict. Break-even values hold other times constant. A missing threshold means the measured work cannot recover that cost through a faster upload alone.

To use the result immediately, run `examples/parallel_banks.py` with the same flags, replacing `--against grouped --mode hybrid` with `--mode auto --goal throughput --calibration calibration.json`. Auto recomputes the verdict and stays local if it fails. Use new measurements whenever the hardware, link, model or settings change. An offline record cannot identify a computer or grant access.
