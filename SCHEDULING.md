# Choosing a worker in Ramo 0.5.0

A requester schedules its own work. There is no cluster controller, registration service, relay or shared job queue. Each provider enforces its own grant. Applications select the eligible grants explicitly. A given storage block has one owner. A given CPU job runs on one worker.

## Start here

In the desktop app approve a Mini MoE CPU request on both sides. Choose a goal and **Run scheduler** on an active outgoing CPU grant. The desktop uses eight generated jobs, this computer and that provider. **Run benchmark** still evaluates the separate [expert placement experiment](BENCHMARKS.md).

The [Python SDK](sdk/README.md) can select up to eight providers. From `sdk`, after building or installing the matching agent, try a local run or start an interactive demo.

```sh
python3 -m ramo info
python3 -m ramo local --goal speed --jobs 8 1 2 3
python3 -m ramo demo --providers 2 --goal capacity
python3 -m ramo demo --providers 2 --moe --goal throughput --jobs 12
```

Compare both full fingerprints before granting access. Use generated data and trusted equipment. A CPU worker sees the token IDs you assign to it. A storage worker sees its blocks.

## Resource information

The [hardware package](agent/hardware/) reads the OS, processor architecture, logical CPU count available to the process, CPU and display labels, physical RAM and an estimate of memory available. The agent refreshes the estimate on its one-second tick. A missing label or a zero memory reading conveys no usable estimate. Device labels do not imply accelerated computation.

| System | Local memory estimate | Display hint |
| --- | --- | --- |
| macOS | Free pages plus a conservative estimate of reclaimable file pages with Mach, free pages only without cgo | IOKit model if available |
| Linux | MemAvailable constrained by visible cgroup v2 limits | First available DRM PCI vendor and product |
| Windows | Lower of available physical memory and available commit | Primary active display adapter |

An approved provider may return its OS, architecture, logical CPU count and total RAM rounded down to whole GiB. Advertisements never include that inventory. Device labels and available memory stay local. The requester treats a peer's profile as descriptive. Only actual grants, timing measurements and deadlines qualify it for work. Ramo never adds graphics memory to system memory.

## Route measurements

Before the first operation on a grant, the requester probes up to 16 selected, verified paths, with up to four simultaneous tests per grant. Each trial uses the approved identity and a new direct TLS connection. A four-second limit per route and six-second limit per probe round bound the wait. Concurrent paths can contend for the same hardware.

Each modern probe uses a 1 KiB warm-up, 21 echoes of 32 bytes and three 256 KiB echoes. The agent checks the returned bytes. Each direction carries 788,128 application bytes plus a response marker from the provider. The display reports median round-trip time, nearest-rank p95 and the median two-way application rate. Jitter here means p95 minus median. An older protocol v3 provider can fall back to three timed small exchanges and a single large echo.

Storage prefers the highest measured rate. CPU calls prefer the lowest sum of median and p95 round-trip time. An explicit link choice limits candidates. A lost control or data connection ends the grant. A new path requires fresh approval.

## Scheduling rules

| Goal | One new storage block | Independent CPU jobs |
| --- | --- | --- |
| Speed | Lowest estimated write time | Lowest estimated operation cost with a 5% penalty for remote execution |
| Capacity | Largest unused grant that can fit the block | Largest eligible compute budget, then lowest estimated cost |
| Throughput | Estimated write time weighted by the fraction of quota already in use | Earliest estimated finish including work already assigned to each worker |

**Storage.** The [planner](agent/scheduler/planner.go) uses the combined echo rate as an approximation for write speed, adds a latency allowance for synchronous chunks and leaves a 10% time margin. For throughput the cost is multiplied by total quota divided by remaining quota. The agent never splits a block across separate grants. Placement occurs before writing user data.

**CPU.** The built-in, untrained Mini MoE uses integer IDs. The [dispatcher](agent/schedule.go) estimates each worker's cost with a warm-up and three timed predictions on the same three public IDs. It checks all four runs against the expected output. One operation is a setup call or a prefix call. The time per operation includes IPC or network delay. A remote estimate lasts up to 30 seconds on that grant. Observed batch cost contributes 25% of each refreshed estimate. A new grant starts fresh.

A batch contains 1–64 independent sequences with 1–64 input IDs apiece. The planner considers longer sequences first. Each worker has a single serial queue. Workers run in parallel and results retain the caller's order. Each estimated finish must fit the remaining time with 10% plus 1 ms to spare. The provider still enforces the real deadline. A local candidate requires consent, a 16 MiB runtime target and at least 256 MiB of estimated additional headroom. It has a 60-second deadline. Process overhead can exceed the target.

A failed calibration can exclude a worker before assignment. After assignment a failed job fails the batch without replaying inputs elsewhere. The scheduler makes no changes to permitted workloads, expert placement or model weights. Capacity mode cannot make a single oversized model fit by combining grants.

## Same-host results

On one Apple M5 with 24 GiB running macOS 27.0, the installed Python wheel and the agent from the update ZIP used the Wi-Fi interface to discover four temporary providers. Two providers stored blocks under 256 and 128 MiB grants. Two CPU providers offered 32 and 16 MiB. All processes ran on the same machine. This test exercises the network stack without measuring a physical Wi-Fi hop.

The [fixture](agent/testdata/packaged.py) compares 12 independent inputs with different lengths, ten rounds per mode with alternating order. Every one of the 480 returned token sequences matched its local reference. Connections were warm. The local worker starts fresh for each batch. Total time is the sum of setup and execution on the coordinator clock, excluding Python command transport. Each column has its own median. With ten runs p95 is the slowest sample.

| Mode | Setup ms | Batch ms | Total ms | Total p95 ms | Jobs local / larger / smaller |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local only | 5.422 | 4.571 | 10.004 | 11.538 | 120 / 0 / 0 |
| Speed | 5.643 | 4.886 | 10.292 | 12.722 | 120 / 0 / 0 |
| Capacity | 5.457 | 12.425 | 17.871 | 20.580 | 0 / 120 / 0 |
| Throughput | 5.548 | 4.500 | 10.013 | 10.982 | 64 / 29 / 27 |

Throughput mode used all three CPU workers. Its median total time was effectively tied with local execution. No speedup is established. These measurements do not measure free generation, a trained model or Infer Ring. The three 1 MiB blocks also passed read-back. After revoking one storage grant, the remaining blocks and both CPU providers still worked.

## Reproduce the package check

Use an installed SDK wheel in an isolated Python 3.10+ environment, the matching app, and Go 1.26 or later. This optional test advertises four temporary test providers on the interface you explicitly choose. It grants only the test client's matching identity and terms. It requires the complete packaged app and sufficient memory. Run `ramo info` first to find your link ID.

```sh
export RAMO_SDK_PYTHON="$(python3 -c 'import sys; print(sys.executable)')"
export RAMO_SDK_AGENT="$PWD/dist/Ramo.app/Contents/MacOS/ramo-agent"
export RAMO_WORKER="$PWD/dist/Ramo.app/Contents/MacOS/ramo-worker"
export RAMO_TEST_LINK="your-trusted-interface"
cd agent
go test -count=1 -run '^TestPackagedSDK$' -v -timeout 120s .
```

For other platforms select the matching executables in the extracted desktop package. Follow the [physical run sheet](VALIDATION.md#physical-run-sheet) separately. Keep service names, addresses, fingerprints and local paths out of shared reports.
