# Ramo 0.4.0 benchmark

**Local execution won on this fixture.** Adaptive placement improved median elapsed time by 17.4% over the better generic fixed split. It took 32.6% longer than a fixed placement calibrated on the complete sequence. The benchmark therefore selected `fixed-profiled` for this expert comparison. The adaptive performance goal remains open.

## One Mac, two CPU workers

An Apple M5 running macOS 27.0 hosted both peers over loopback TLS. The test used Go 1.27.5, a single Go scheduler thread per model worker and separate processes for the two model workers. No external weights, second computer or physical network link were involved.

The [fixture](agent/inference/model.go) uses generated, untrained FP32 weights, 64 input IDs, width 32, one top-two MoE layer and eight experts. The [trace](agent/inference/benchmark.go) contains 24 successively longer prefixes. Each run evaluates the same prefixes without feeding predictions back. These timings cannot be converted into language generation speed.

| Plan | Median ms | p95 ms | Median remote wait ms | Remote calls |
| --- | ---: | ---: | ---: | ---: |
| Local CPU | 0.678 | 0.863 | 0 | 0 |
| Independent requests | 1.153 | 1.213 | 0.756 | 12 |
| Whole MoE layer | 3.268 | 3.720 | 2.114 | 24 |
| Fixed contiguous | 2.913 | 3.022 | 1.546 | 17 |
| Fixed striped | 2.478 | 2.622 | 1.122 | 12 |
| Fixed profiled | 1.543 | 1.854 | 0.107 | 1 |
| Adaptive | 2.046 | 2.257 | 0.611 | 7 |

Times cover one complete 24-prefix run. Each mode had one warm-up and ten timed runs in alternating order. At this sample size nearest-rank p95 is the slowest run. Time starts after initial placement. It includes local IPC, any planning and reassignment and all model calls. The coordinator times visible waiting, including remote computation. Independent requests overlap two complete model evaluations per pair, so that row measures parallel work on known inputs. Every run matched the local routing IDs, routing weights, all 64 output scores per prefix and predictions exactly.

## Why the adaptive plan lost

Experts 0 through 7 received `[1, 11, 16, 3, 0, 0, 17, 0]` selections. The first eight prefixes informed one possible change from experts 0–3 to a new local set of four. The [planner](agent/inference/benchmark.go) requires savings in both prompt halves and projected savings above 125% of measured setup cost. Both owners must allow a change. The two workers regenerate only newly assigned experts from deterministic seeds. No trained weights travel over the network.

In all ten trials the adaptive plan reached the same set of experts as the profiled baseline, 1, 2, 3 and 6. The move took a median 0.102 ms. The profiled baseline knew the entire trace in advance and needed only one remote call, the minimum over all 70 four-expert allocations. The adaptive trial had already paid for early remote calls and needed a placement acknowledgment. The comparison requires at least ten paired runs, moves and wins in at least 80% of runs each and at least a 5% median gain over the best measured fixed split. The result is a recommendation for this trace only.

## Memory controls

A separate storage-only grant measured 48 sequential 16 KiB reads, the size of two FP32 expert matrices per expert, two experts per prefix. The test cycles through eight generated blocks of bytes within one allocation, with no cache. It verifies all 768 KiB per trial. After one warm-up, ten runs took a median 1.982 ms and p95 2.844 ms. This measures transport and comparison alone. It performs no model operations.

A separate test wrote the entire 256 MiB and 128 MiB granted by two providers. After revoking the smaller grant, the test compared every byte of the remaining 256 MiB. On coordinator shutdown the surviving worker exited and an unrelated 1 MiB job remained readable. These are process-level tests on one machine.

## Reproduce

From the repository root with Rust and Go installed, run the following commands. The full capacity test temporarily allocates more than 384 MiB. Leave sufficient headroom for the processes.

```sh
cargo build --release --locked --offline --bin ramo-worker
export RAMO_WORKER="$PWD/target/release/ramo-worker"
cd agent
go mod download
RAMO_BENCHMARK=1 go test -count=1 -timeout 120s -v -run '^(TestApprovedCompute|TestReadBaseline|TestFullSurvivingGrant)$' .
```

`MEASUREMENT` includes every trial in nanoseconds, initial placement time, wait, masks, expert hits and decisions. `READ_BASELINE` lists raw storage comparison times in nanoseconds. For a live pair use the [SDK instructions](sdk/README.md) with `--moe --adaptive --repetitions 10`. Keep both computers on the same release. Report the physical link, CPU, peak memory and operator-approved limits separately. A trained model, unseen prompts, real weight movement, autoregressive decoding and a matched Infer Ring comparison are still required to establish a practical speedup.
