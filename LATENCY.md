# Expert read latency and two-Mac placement

## Run the comparison

Use the original Qwen3-30B-A3B 4-bit MLX checkpoint. Install the [matching 0.25.0 SDK](MODELS.md) and [build Native Metal](STORAGE.md#build-native-metal) inside the same trusted environment. Rebuild the extension after changing SDK versions. The local comparison needs no peer. Set `MODEL_DIR` to the checkpoint directory.

On the Mac choose **Streamlined Metal → Use M5 test settings**. With **Parallel reads** set to 2 or 4, choose a **Read policy**. The M5 preset still uses **Rows**. The CLI accepts `--read-policy` on both `generate` and `serve`. The Python option is `read_policy`. Changing it requires Native Metal and asynchronous loading.

| Policy | One miss | Two misses | Three or four misses | More misses |
| --- | --- | --- | --- | --- |
| `rows` | One reader | Up to two | Up to the reader limit | Up to the reader limit |
| `projections` | Gate, up and down in parallel | Same as rows | Same as rows | Same as rows |
| `adaptive` | One reader | One reader | Up to two | Up to the reader limit |

The reader limit always applies. Projection copies include the original weights, scales and biases. They write disjoint regions of one reserved slot. The cache admits the expert only after the group finishes. A mixed eight-way decode can reuse the positions and inverse permutation for an identical hit pattern across layers. The pool holds at most 254 mixed patterns. It never saves weights, expert IDs or token data in those patterns. The wait before reusing a slot remains in place.

Run from the repository root with a trusted Python environment. Use a smaller cache when needed. The budget covers the three mapped layers and the shared expert pool. It excludes other weights, attention state, temporary buffers and the OS file cache.

```sh
py=ramo-mlx/bin/python
for mode in rows projections adaptive; do
  "$py" -I -B examples/expert_stability.py --cpu --gpu --model "$MODEL_DIR" \
    --policy adaptive_async-5120 --changes --tokens 32 --native-metal \
    --mapped-layers 3 --readers 4 --read-policy "$mode" --read-counters \
    > "$mode.csv" || exit 1
done
"$py" -I -B examples/compare_stability.py rows.csv projections.csv adaptive.csv > measured.csv
"$py" -I -B examples/summarize_reads.py measured.csv examples/results/decode-changes-m5.csv
```

Replace `--changes` with `--held-out` and use the `decode-held-m5.csv` reference for the second 12 topics. For longer replies, use `--changes --tokens 128` and `decode-long-m5.csv`. Keep separate files for each schedule. A different MLX wheel or model can change the greedy sequence. Reject changed outputs, memory pressure, cache bypasses and differences in active budgets.

### Separate profiling runs

Add `--read-profile` to **every** arm of a separate comparison. Use the same verifier. The profile covers work after the first token. The production workers do not enable these timers.

| Counter | What each sample measures |
| --- | --- |
| `queue` | From immediately before submitting a mixed batch to entry on the single Python reader, including scheduling |
| `advice` | Time inside the read-ahead submission call, including its decision to skip a hint |
| `copy` | Native batch call through completion, including page faults, lane coordination and return to Python |
| `submit` | The owner's `mx.async_eval` call for already cached experts, excluding GPU completion |
| `wait` | Remaining time in `Future.result()` after the owner has launched the hit computation |

Intervals overlap. Adding them would double-count time. The queue, submit and wait counters cover splits. Advice and copy also include all-miss calls. The earlier adjacent-layer measurements include other work between routing decisions.

To isolate scheduling on already touched pages, use this separate synthetic control.

```sh
"$py" -I -B examples/resident_reads.py --iterations 120 --readers 4 > resident.csv
```

It pre-touches eight full-size synthetic source rows and their destination slots. Each row is 2,654,208 bytes. After six warm-up pairs per configuration, the test rotates configurations and alternates inline and queued calls. Handoff is the submit-to-result interval minus that same call's time inside the worker. This includes waking the owner. The control checks the nine destination fields and unused slots. It runs without disk advice or GPU inference.

### Compare one bank on a trusted Mac

This separate developer benchmark uses the desktop SDK identity. Use an existing verified pairing, enable **SDK & benchmarks** and browsing on the requester, and offer at least 384 MiB with Qwen3 compute on the provider. Use only a trusted link with one compatible provider. Confirm the full provider and requester fingerprints out of band. Set the variables below locally. No fingerprint belongs in a public results file.

The provider receives **324 MiB of model weights** plus BF16 hidden states, expert IDs and routing weights derived from public prompts. Only use weights you may share. The provider needs the app and its bundled helper. All three commands below use the same local layout as the Rows control.

```sh
run_bank() {
  "$py" -I -B examples/cluster_reads.py --model "$MODEL_DIR" --agent "$RAMO_AGENT" \
    --link "$LINK" --fingerprint "$PEER_FP" --requester-fingerprint "$REQUESTER_FP" \
    --cpu --gpu --share-weights --share-activations --cache-mib 5120 --tokens 32 "$@"
}
run_bank --bank 0 > peer.csv 2> peer.log
run_bank --bank 3 > streamed.csv 2> streamed.log
run_bank --bank 3 --prefill-only > prefill.csv 2> prefill.log
```

Use a fresh worker and grant per schedule. Add `--held-out` for the second set. Include the local `rows.csv` first in `compare_stability.py` and compare against the corresponding reference. Successful logs include the one-time upload, number of calls, aggregate transport measurements and confirmation of release. The harness stops on a pairing mismatch or resize. It emits a CSV only after all reference digests and lengths match, the bank is released and the lease is closed.

- **Bank 0** replaces a mapped bank. Its mapping remains charged locally. This control isolates the cost of delegating a bank that would require no local slot copies.
- **Bank 3** replaces the first streamed bank. Upload borrows the read-only original planes. The local pool can use its existing slots for the remaining layers.
- **Bank 3, prefill only** sends the multi-position portion of each prompt. The last prompt position and every subsequent token run locally. This keeps remote round trips out of the decode loop.

The experiment keeps attention, routing and sampling on the requester. It changes placement for one of 48 expert banks. It does not divide a single expert's matrix operations between computers or modify the default placement of application requests.

## M5 measurements

The requester was an Apple M5 with 24 GiB. It ran the full 48-layer model in MLX and MLX Metal 0.33.0 (macOS 15 arm64 wheels), MLX-LM 0.32.2 and CPython 3.13. Every arm used greedy sampling, one worker per 12-prompt schedule, fresh attention state per prompt, three mapped banks and immediate overlap on mixed batches. We kept the original 4-bit values and disabled cost-based retention. We left OS caching and background system activity in place. Small differences from one pass can reflect the order of the runs.

The initial available memory was too low to start a 6,000 MiB comparison consistently. For the main run we chose **5,120 MiB** and required every request to retain that budget with normal pressure. The first 972 MiB cover the mapped banks. The remaining 4,148 MiB fit 1,638 streamed expert rows. The [first 12 topics](examples/results/latency-changes-m5.csv) ran in the order Rows, Projections, Adaptive. We reversed that order on the [other 12 topics](examples/results/latency-held-m5.csv). Both sets requested 32 tokens per answer.

Decode throughput divides the number of gaps after the first token by their combined elapsed time. Generation throughput includes prompt processing. It excludes loading, discovery and the initial bank upload. First-token latency and the within-answer p95 gap are medians across replies. CPU time is the requester's process time across threads per decode gap. A passing 35 tokens/s run requires **every** answer to reach that rate.

### Short replies

| Policy | Decode tokens/s | Min–max | ≥35 | Generation tokens/s | First token ms | P95 gap ms | CPU ms/gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rows, 1 reader | 22.56 | 12.33–34.88 | 0/24 | 15.29 | 666 | 63.6 | 30.6 |
| Rows, 4 readers | 23.85 | 14.46–34.70 | 0/24 | 17.04 | 560 | 62.6 | 37.5 |
| Projections, 4 readers | 24.01 | 15.47–35.34 | 1/24 | 17.14 | 548 | 61.2 | 38.2 |
| Adaptive, up to 4 readers | 23.25 | 14.69–33.75 | 0/24 | 16.90 | 546 | 59.0 | 36.1 |

Projections improved aggregate decode by 0.68% and won 11 of 24 decode comparisons against four fixed readers. Adaptive reduced CPU time by 3.83% and the median p95 gap by 3.6 ms relative to four fixed readers. Its total decode time rose from 31.20 to 32.00 seconds. The small speed differences do not justify a default change.

The one-reader control ran last, second set first. Adaptive kept the first-token advantage over one reader, reducing the median by 120 ms. It still used more CPU time per gap than one reader. To repeat the control, use `--readers 1 --read-policy rows`.

We also repeated the previous SDK's four-reader control at 5,120 MiB. The [first run](examples/results/latency-previous-changes-m5.csv) preceded the other benchmarks and the [second](examples/results/latency-previous-held-m5.csv) followed them. Together they reached 24.01 decode and 17.11 generation tokens/s. The new Rows control was slightly slower in aggregate and faster on 14 of 24 individual replies. This comparison does not establish a speedup from reusing merge patterns.

### Increasing the cache

When sufficient RAM became available, we repeated the [first set](examples/results/latency-6000-changes-m5.csv) in the order Projections, Rows, Adaptive at 6,000 MiB. We reversed the order on the [second set](examples/results/latency-6000-held-m5.csv). These are separate runs with the same 24 prompts.

| Policy | Decode tokens/s | Min–max | ≥35 | Generation tokens/s | First token ms | P95 gap ms | CPU ms/gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rows | 24.09 | 13.93–33.94 | 0/24 | 16.96 | 574 | 55.9 | 30.6 |
| Projections | 24.64 | 17.62–33.68 | 0/24 | 17.39 | 556 | 61.3 | 31.3 |
| Adaptive | 24.90 | 17.77–34.57 | 0/24 | 17.64 | 582 | 64.1 | 28.3 |

Adaptive beat Rows on 17 of 24 decode comparisons and finished 16 answers sooner. Its worst reply took 2.60 seconds versus 2.99 for Rows. The median p95 gap increased by 8.2 ms. All three policies copied 131.5 MiB per gap at the larger budget, down from 229.0 MiB. Process reads rose from 29.7 to 33.9 MiB per gap for Rows. Fewer copies did not guarantee fewer disk reads.

The [earlier four-reader run](READS.md#m5-measurements) on these inputs at 6,000 MiB reached 25.14 decode and 17.65 generation tokens/s. This run's best short-answer configuration did not exceed those aggregate rates. The previous long-answer comparison used 6,000 MiB, so its numbers are not directly comparable to the 5,120 MiB run below.

### Longer replies

The [128-token run](examples/results/latency-long-m5.csv) used the first 12 topics, with Adaptive first, then Rows and Projections. All three kept the 5,120 MiB budget.

| Policy | Decode tokens/s | Min–max | ≥35 | Generation tokens/s | First token ms | P95 gap ms | CPU ms/gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rows | 27.09 | 21.33–33.92 | 0/12 | 24.45 | 506 | 50.0 | 29.3 |
| Projections | 27.51 | 22.17–34.10 | 0/12 | 24.70 | 549 | 51.4 | 30.0 |
| Adaptive | 26.73 | 22.29–32.03 | 0/12 | 24.13 | 514 | 53.7 | 28.0 |

Projections won eight of 12 decode comparisons against Rows. Adaptive used the least CPU time but its median p95 gap was 3.7 ms longer than Rows. The short-answer improvement in tail latency did not carry over to longer generation.

### Where time goes

The [instrumented set](examples/results/latency-profile-m5.csv) repeated the first schedule separately in the order Projections, Rows, Adaptive. Each policy produced 11,294 split batches and 11,836 total read batches after the first token. The table shows arithmetic means in microseconds per call.

| Policy | Reader queue | Advice | Native copy | Metal submission | Remaining wait |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rows | 19.64 | 122.65 | 380.53 | 40.07 | 469.54 |
| Projections | 21.11 | 124.85 | 364.96 | 41.69 | 453.88 |
| Adaptive | 21.76 | 120.58 | 398.77 | 42.50 | 487.51 |

For Rows, queue entry accounted for **0.60 ms per decode gap** across the 45 streamed layers. The owner's remaining wait was **14.26 ms per gap**. A 35 tokens/s target allows 28.57 ms per gap. Removing the queue delay alone would leave most of the gap to target. One-miss intervals between adjacent routing decisions averaged 714.59 µs for Rows and 687.23 µs for Projections over 4,716 samples each.

On [pre-touched pages](examples/results/latency-resident-m5.csv), splitting one expert reduced median queued time from 57.19 to 52.10 µs. Its p95 rose from 87.92 to 103.46 µs. The median handoff cost rose from 9.94 to 14.38 µs. Two-row medians were 79.38 µs with Rows and 78.10 µs with Adaptive. These measurements isolate the copy path. They are separate from prompt generation.

## Two Macs over USB networking

The M5 used SDK 0.25.0 with the installed 0.23.0 desktop identity. The 16 GiB M2 Pro ran Ramo 0.22.0. Both spoke protocol v3. This was an interoperability test with a previously trusted provider. The active cable carried IP over USB. These measurements do not establish Thunderbolt performance.

The same 24 prompts used the 5,120 MiB four-reader Rows configuration. We ran bank 0 on the first set, bank 3 on both sets, bank 0 on the second set, then prompt-only bank 3 on the second and first sets. The six trusted sessions required no new consent or change to the M2. Each requested 384 MiB, transferred 324 MiB once, verified the output and returned to zero provider payload bytes before closing. A single bank stayed loaded throughout each 12-prompt session.

| Placement | Calls | Decode tokens/s | Slowest reply tokens/s | Generation tokens/s | Faster replies vs local | Generation s | With uploads s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M5 only | 0 | 23.85 | 14.46 | 17.04 | — | 45.07 | 45.07 |
| M2 bank 0 | 792 | 21.59 | 14.13 | 15.69 | 9/24 | 48.93 | 98.10 |
| M2 bank 3 | 792 | 22.28 | 14.31 | 16.15 | 7/24 | 47.54 | 97.76 |
| M2 bank 3, prefill only | 24 | 23.85 | 16.14 | 16.56 | 9/24 | 46.39 | 96.38 |

Moving the first streamed bank cut local decode copies from 229.0 to 213.2 MiB per gap. The median time to first token fell from 560 to 504 ms. The total time to finish all answers still increased by 2.47 seconds before uploads. Delegating only the initial prompt batch removed 768 round trips and recovered the local decode rate. Its generation time was still 2.9% longer. The small increase in minimum decode rate on that run deserves a repeat before drawing conclusions.

To reproduce the comparison using the two verified schedules and [transfer summaries](examples/results/latency-usb-m5-m2pro.json), run `python3 -I -B examples/summarize_placement.py`. The output estimates the mean exchange time that would match local generation while holding all other measured work fixed. Subtract the measured exchange time from remote generation, subtract that remainder from local generation, then divide by the number of calls. An empty field means the remaining work already consumed the local time budget.

For bank 3 the measured mean was **4.183 ms per exchange**. The calculated break-even value was **1.068 ms** before uploads. This includes provider work, message handling and transport inside the timed exchange. It is not a forecast for a faster cable. The other two placements had no positive allowance under this calculation. Keep single-answer generation local on this setup when optimizing for time. A future placement test should measure useful work overlapped with communication and reuse already authorized weights across requests.
