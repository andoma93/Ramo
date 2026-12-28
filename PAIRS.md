# Grouped decoding and physical placement

[Run the experiment](PARALLEL.md#two-sequence-experiments-in-step-3510) · [Raw measurements](examples/results/pairs)

The M5 has 24 GiB of unified memory. The M2 Pro has 16 GiB. Both use a trusted direct connection. The requester uses the complete Qwen3-30B-A3B 4-bit MLX checkpoint, the 0.26.0 SDK, CPython 3.13, MLX and MLX Metal 0.33.0 and MLX-LM 0.32.2. The worker maps three layers and uses Native Metal and up to four adaptive readers with repeated file advice enabled. The two sets of 12 public prompts have 32 generated tokens per answer. Every accepted answer matched the length and digest of the step 35.6 token IDs. Timing excludes diagnostic passes.

## What changes with two simultaneous answers

The first grouped experiment sent two rows through the router together. Its fifth answer differed from the reference and the experiment was discarded. The retained path keeps attention, router calculation and the weighted sum separate for each answer. It uses one shared expert gather per layer for two input positions. The causal history, positions and output token selection remain independent.

[Profile each pair](examples/pair_profile.py) separately from the speed trials. The four passes below use the same pairs, 4,096 MiB of expert cache and identical counts of shared expert IDs at every streamed layer. KV is peak allocated storage for the active requests. Copy totals count actual streamed row admissions after the prompt prefix, including the step that produces the first token. Evictions, process faults and disk reads include prefill. The OS page cache is left alone. Its state can vary across runs.

| Local schedule | KV MiB | Shared IDs | Copies GiB | Evictions | Minor faults | Major faults | Disk GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 24 | 14,063 | 206.36 | 116,504 | 463,479 | 3,808,455 | 58.23 |
| Two live prefixes, sequential decode | 48 | 14,063 | 204.17 | 116,039 | 368,477 | 3,225,585 | 49.31 |
| Alternating | 48 | 14,063 | 348.77 | 173,074 | 641,195 | 1,633,327 | 24.94 |
| Grouped | 48 | 14,063 | 445.91 | 212,725 | 174,950 | 1,757,367 | 26.87 |

Of 276,480 individual expert selections in the streamed layers, grouping eliminated 14,063 duplicate selections (5.09%). The union of the two working sets increases pressure on the pool. Merely keeping both attention caches alive did not cause the extra copies. The grouped worker can still be faster because it makes one combined dispatch per layer. Fault counts and file reads vary independently from copies into the expert pool.

## Capacity and trust

The paired provider reported 16,384 MiB of physical RAM and an empty 384 MiB Qwen3 grant. A resident replica would need 17,174,622,208 bytes of weights and 192 MiB for one 2,048-token KV cache. The resulting 16,571 MiB lower bound already exceeds the entire M2 Pro memory, before workspace or the operating system. The grant does not authorize full-model generation. The [capacity check](sdk/ramo/placement.py) fails closed when headroom or workspace is unknown. Streaming a separate replica on the provider would be a different workload.

Each physical trial uploads one 324 MiB bank at layer index 3 to the approved helper and keeps it for both schedules. The provider receives only the data allowed by the bank protocol. The trial checks the trusted reconnect, both computer fingerprints and the selected interface. It checks bank usage at both set boundaries, then zero payload and a closed grant. Closing the grant preserves trust.

## Initial controls

These one-way measurements preceded the reverse-order trials. The provider used 0.22.0, the requester app used 0.23.0, and the requester SDK used 0.26.0. Each row represents 768 tokens. The warm rate includes prompt processing. With upload adds the initial transfer to the measured generation time. Individual decode is the median of the per-answer rates after the first token. Cache sizes are separate experiments.

| Local cache MiB | Placement | Warm tokens/s | With upload | Median individual decode | Slowest individual decode |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,096 | M5 sequential | 16.41 | 16.41 | 23.81 | 15.84 |
| 4,096 | M5 alternating | 15.65 | 15.65 | 9.91 | 9.00 |
| 4,096 | M5 grouped | 20.83 | 20.83 | 12.19 | 11.80 |
| 4,096 | M2 bank on first request only | 17.63 | 11.24 | 11.11 | 8.85 |
| 4,096 | M2 bank on both requests | 18.41 | 11.50 | 11.48 | 9.80 |
| 5,120 | M5 sequential | 17.49 | 17.49 | 24.75 | 15.51 |
| 5,120 | M5 grouped | 20.13 | 20.13 | 12.48 | 10.87 |

With one remote lane, the M5 hid 1,770.17 of 1,770.67 ms of exchange time by finishing the local lane first. Both lanes on the remote bank hid 2,934.95 of 3,087.51 ms. The two transfers cost 24.75 and 25.09 seconds respectively. Neither arrangement beat the grouped M5 even after the upload. A subsequent prefix-only run lost its session during upload. We excluded it, fixed cleanup for borrowed tensor views on an interrupted transfer and added an offline regression test.

## Repeating the M5 comparison

In a separate control at 4,096 MiB, we ran sequential then grouped, followed later by grouped then sequential. Each of the four measurements started a fresh worker. The [qualification tool](examples/qualify_cluster.py) checks full output digests, four separate timing traces and two schedules in both orders. We also measured complete process time, including interpreter startup, allocation and shutdown.

| Order | Mode | Generation s | Process s | Aggregate tokens/s | Median individual decode |
| --- | --- | ---: | ---: | ---: | ---: |
| Forward | Sequential | 48.88 | 50.93 | 15.71 | 22.72 |
| Forward | Grouped | 43.72 | 45.77 | 17.57 | 10.72 |
| Reverse | Grouped | 44.26 | 46.45 | 17.35 | 10.87 |
| Reverse | Sequential | 48.44 | 50.61 | 15.86 | 22.48 |

Grouping raised total throughput by 11.51% and 12.06% on the two forward sets and by 9.54% and 9.33% in reverse. It finished both whole processes faster. The slowest grouped answer decoded at 8.34 tokens/s. Prefer sequential mode for interactive latency. The initial 27% throughput gain in the first one-way comparison was larger than the repeatable improvement.

One extra diagnostic at the same budget reserved a full 720-row round for two sequences across 45 streamed layers by lowering the protected slot limit. It reduced streamed decode copies from 445.91 GiB to 236.76 GiB. Recorded process disk reads rose from 26.87 to 44.59 GiB and profiled wall time rose from 43.29 to 44.79 seconds. This single diagnostic did not justify changing the default.

To check the repeated local measurements from the repository root, no model or network is required.

```sh
p=examples/results/pairs
python3 -I -B examples/qualify_cluster.py "$p/a-local.json" "$p/a-grouped.json" \
  "$p/solo-grouped.json" "$p/solo-local.json"
```

## Two physical Macs on USB networking

The M5 ran Ramo 0.26.0 with the app's paired identity. The M2 Pro advertised Ramo 0.22.0 throughout these runs. Each worker used the 4,096 MiB local cache budget. The provider separately reserved 384 MiB. The selected IP interface was active, carried the Ramo probe and matched the USB networking device. The Thunderbolt bridge was inactive. The old provider returned total exchange timings only. Provider and transport components are absent in the raw results.

The hybrid trial sent layer 3 of the first prompt prefix in each pair to the provider while the M5 processed the other prefix. Both answers then decoded together locally. The grouped remote trial sent both prefixes separately and combined both rows in each decode call. This reduces 792 requests to 408 but puts the provider on the critical path during decode.

The forward order was local grouped, hybrid, then grouped remote. The reverse order was grouped remote, hybrid, then local grouped. The local forward controls are shared with the preceding comparison. Other measurements occurred between runs. This is a check for sensitivity to order, with only two observations per mode. Full process times include connection setup where applicable, plus worker startup and cleanup. The longest reply measures one 32-token answer from its start after bank upload.

| Order | Mode | Calls | Upload s | Generation s | Process s | Warm tokens/s | With upload | Median individual decode | Slowest individual decode | Longest reply s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forward | M5 grouped | 0 | 0.00 | 43.72 | 45.77 | 17.57 | 17.57 | 10.72 | 9.65 | 4.38 |
| Forward | Hybrid | 12 | 24.45 | 43.73 | 75.13 | 17.56 | 11.26 | 10.95 | 10.05 | 4.20 |
| Forward | Grouped remote | 408 | 24.80 | 51.51 | 83.02 | 14.91 | 10.06 | 9.04 | 8.37 | 5.18 |
| Reverse | Grouped remote | 408 | 24.43 | 49.78 | 80.97 | 15.43 | 10.35 | 9.12 | 8.78 | 4.83 |
| Reverse | Hybrid | 12 | 24.43 | 42.57 | 73.75 | 18.04 | 11.46 | 10.88 | 10.00 | 4.12 |
| Reverse | M5 grouped | 0 | 0.00 | 43.26 | 45.22 | 17.75 | 17.75 | 11.03 | 9.56 | 4.13 |

The hybrid schedule covered all but 0.057 ms and 0.076 ms of the measured exchanges with local work. Generation alone was nearly tied in the first order and 0.69 seconds faster in reverse. Against grouped local execution the four warm throughput changes were −2.53%, +2.55%, +1.88% and +1.36%. With transfer they were −37.18%, −34.56%, −35.32% and −35.54%. Both full processes also lost. The first set was slower even without an upload. At these generation times there is no upload speed that wins all four comparisons.

The grouped remote path spent 6.79 and 6.76 seconds in exposed exchanges. Even removing those entire intervals and the upload would leave 44.71 and 43.03 seconds against 43.72 and 43.26 seconds locally. This optimistic calculation holds other work fixed and removes provider computation too. It cannot demonstrate a Thunderbolt advantage.

The benchmark's automatic mode therefore stays local for these comparisons. The app still generates one answer at a time. Rerun the [physical comparison](PARALLEL.md#verify-a-new-connection) with two updated agents before attributing time to either the provider or the link. A Thunderbolt result requires a new measurement over a verified bridge.

To reproduce the decision, run the following from the repository root. Both comparisons should return `qualified: false`. Requesting `thunderbolt` for the same records also fails verification.

```sh
p=examples/results/pairs
for mode in hybrid grouped_peer
do
  python3 -I -B examples/qualify_cluster.py "$p/a-grouped.json" "$p/a-$mode.json" \
    "$p/b-$mode.json" "$p/b-grouped.json" --transport usb
done
```

## Reading the records

The 22 records contain 528 answers and 16,896 generated tokens. Eleven local and six two-computer runs contributed speed measurements. Five additional local profiles include the experimental reserve run. No individual answer reached 35 decode tokens/s. The 24 inputs repeat across modes and trials.

- `legacy-*` and `5120-*` are the initial sequential and grouped local measurements. The alternating, independent and overlap records with prefix `a-` are exploratory runs without a reverse counterpart.
- `profiles-*` and `pilot-reserve` are diagnostics only.
- The repeated M5-only comparison uses the `a-` local controls followed by `solo-*`. The two-computer comparison uses the same forward local controls and the later `b-` controls. At the end of the latter sequence, the M5 alone produced 16.43 aggregate tokens/s sequentially and 17.75 grouped. Per-answer median decode fell from 23.22 to 11.03 tokens/s.
- `a-hybrid` and `b-hybrid` would need more than 108.31 MiB/s for the upload to beat the **sequential** M5 on all four sets, holding generation times fixed and excluding other startup costs. The faster **grouped** M5 sets a higher bar. A faster upload alone cannot win that comparison.
