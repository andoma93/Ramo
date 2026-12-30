# Compare a Mac and a Vulkan PC

These developer tests use DeepSeek V2 Lite Chat BF16 on two physical computers. The Mac runs the same batch API as the [command-line client](AGENT_TASKS.md). One Vulkan worker on the PC can serve two independent sequences at a time. The tests use temporary identities, a private TCP port and direct Ramo TLS. SSH carries the public pairing information and test controls. The model stays on each computer.

Use the same checkout on both computers. Prepare and verify the model on each first. Set `RAMO_TEST_CLUSTER_ROOT` to the absolute path of the directory containing the model folder on each machine. The tests run offline and do not download files. Leave both computers free of other inference workloads. Use a direct private IPv4 link and a verified SSH connection from the Mac to the Linux account with GPU access.

## Start the provider

In the SSH session, build the [Linux Vulkan helper](../../linux-vulkan/README.md) with the normal hardware settings. From the repository root, run the following in a fresh shell.

```sh
set -e
sh linux-vulkan/build.sh dist
export RAMO_TEST_VULKAN_DIR="$(mktemp -d)"
cp dist/ramo-vulkan "$RAMO_TEST_VULKAN_DIR/"
cd agent
go test -c -o "$RAMO_TEST_VULKAN_DIR/ramo-agent" .
RAMO_TEST_LAN=provider "$RAMO_TEST_VULKAN_DIR/ramo-agent" \
  -test.v -test.timeout 100m -test.run '^TestWarmLANProvider$'
```

Wait for `PROVIDER` and the temporary public fingerprint. Only the Mac's source address from this SSH connection can reach the test handler. The provider enables a temporary trusted identity with a 2 GiB grant ceiling. The listener stops on `STOP`, end of input or timeout.

## Start the requester

Build the [Mac app](../../GUIDE.md#build-on-a-mac) from source. From the repository root in another terminal on the Mac, run the following in a fresh shell.

```sh
set -e
export RAMO_TEST_EXPERT="$PWD/dist/Ramo.app/Contents/Helpers/RamoExpert.app/Contents/MacOS/ramo-expert"
client="$(mktemp -d)"
cd agent
go test -c -o "$client/requester" .
RAMO_TEST_LAN=client "$client/requester" \
  -test.v -test.timeout 100m -test.run '^TestWarmLANClient$'
```

1. Copy only the Mac's public fingerprint after `CLIENT` into the provider terminal and press Return.
2. The provider prints `ROUTE`. In the Mac terminal enter the provider fingerprint followed by all three values after `ROUTE` on one line, separated by spaces. Omit the labels. Keep the route and public fingerprints out of published logs.
3. After the Mac finishes, enter `STOP` on the provider. Check that both tests pass. The temporary builds can then be removed. The installed apps and their trust lists stay unchanged.

## Read the comparison

The first requests collect solo, paired and peer timings. Each `RESULT` contains the trial name, elapsed seconds for the whole batch, remote task count and per-task measurements in input order. The client checks repeated replies for equality before removing their text from the log. A `GRANT` on Linux records whether the same Vulkan process served another authenticated session. A cluster trial with zero remote tasks measures a placement decision. It does not measure a hardware speedup.

Use `RAMO_TEST_BATCHES` on the Mac to override the default sequence. A number from 1 to 8 sets the batch size. Append `l` for the Mac alone or `c` to let Ramo choose from the cluster. An optional `m` selects mixed prompts. The default `1l,2l,2c,3c,7cm,7lm,7cm,7lm,3l,2l,2c,7c,7l` compares repeated short questions and two trials per placement of a greeting plus six arithmetic questions. Every task has a four-token reply cap. Allow the same history and warmup on each run. Compare only matching prompt sets and record the actual worker assignments. The test requires at least one remote task during the run.

## Compare real OpenCode sessions

Use the same hardware setup and temporary identities as above. Install OpenCode 1.18.35 and Python 3.9 or later on the Mac. Start the provider normally. In the Mac shell, set `RAMO_TEST_LAN_OPENCODE=1` with `export` **before** starting the requester. The requester prints `BRIDGE` and a temporary loopback address after both model checks. Only the DeepSeek worker profile can run inference here. Programs on the Mac can use this test listener while it is open.

In the requester terminal, enter `CLUSTER` to allow automatic scheduling or `LOCAL` to use the Mac alone. Wait for the mode confirmation and let every task finish before changing modes. In another terminal, run the following from the repository root. Replace the port with the number from the temporary loopback address.

```sh
python3 integrations/opencode/parallel.py --isolated --ramo-port 12345 --max-tokens 24 \
  "Python type of 1?" "Python type of 1.5?"
```

For the optional mixed profile, [prepare the routed experts](../../linux-vulkan/README.md#optional-q4-routed-experts) first. Export `RAMO_DEEPSEEK_Q4_DIR` on Linux before launching the temporary provider. Its startup log separates verification of the original and derived files. Set `mixed_q4 = True` below to select this profile for both Python calls. The Mac uses the original checkpoint in both modes. Keep these results separate from BF16-only runs and check for different outputs. `q4=true` on a remote `WORKER` record confirms the chosen precision.

For multiple comparisons in the same OpenCode process, start `python3` from `integrations/opencode` and run the following with the temporary port. The prompts in [workloads.json](workloads.json) are public. The script asks you to switch modes in the requester terminal between groups. Do not send private text to the test provider.

```python
import json
from pathlib import Path
import parallel

tasks = json.loads(Path("workloads.json").read_text())
sequence = [
    ("CLUSTER", "cold"), ("LOCAL", "single"), ("LOCAL", "cold"),
    ("CLUSTER", "review"), ("LOCAL", "review"),
    ("LOCAL", "tests"), ("CLUSTER", "tests"),
    ("CLUSTER", "sql"), ("LOCAL", "sql"),
]
answers = {}
mixed_q4 = False
with parallel.isolated(12345, max_tokens=24, mixed_q4=mixed_q4) as (port, password):
    for mode, name in sequence:
        input(f"Enter {mode} in the requester terminal, then press Return here. ")
        run = parallel.run(port, tasks[name], password=password, mixed_q4=mixed_q4)
        rows = run["results"]
        texts = [row["text"] for row in rows]
        print(mode, name, run["elapsed_ms"], [row["finish"] for row in rows])
        if answers.setdefault(name, texts) != texts:
            print("Different answers. Inspect both results before comparing speed.")
```

To test slot replacement independently, set `RAMO_TEST_LAN_REFILL=1` on the Mac before launching the requester with the Q4 provider. Leave at least two minutes after the last group. When you enter `STOP` on the requester, it runs one long greeting and two short greetings on the PC. The two short tasks must predict the same first token and all three must share one grant. This explicit placement check is outside the automatic timing trials.

End the requester and then the provider with `STOP`. The test has a time limit. If it expires, start a fresh test on **both** machines. Each `WORKER` record indicates actual placement and handler time. The Python client's `elapsed_ms` is the wall time to the last answer, including session creation. Use this duration for comparisons. Never sum child times. The initial pair and single task measure startup and supply timing samples. A warm local repeat does not control for a cold server. For a cold-to-cold comparison, also run the same pair first on the Mac in a fresh test.

Compare matching tasks and output budgets, vary the order and inspect every answer for truncation and accuracy. Record where work actually ran. A lower total time does not imply a higher single-stream token rate. Calculate the reduction for each pair as `100 * (local_ms - cluster_ms) / local_ms`. A stable target requires repeated gains across workloads, including runs where there is no remote placement.

## Compare longer Q4 replies

Prepare [the same Q4 experts](AGENT_TASKS.md#longer-answers-with-q4) on the Mac and PC. Before launching **either** test agent above, export `RAMO_DEEPSEEK_Q4_DIR="$HOME/.ramo-deepseek-q4"` in each computer's terminal. Export `RAMO_TEST_LAN_OPENCODE=1` on the Mac. Start the agents and complete the temporary pairing. The Mac baseline and the cluster then use the same precision, instruction and answer budget.

In a separate Mac terminal, run the following from the repository root. Replace the port with the one from the requester's `BRIDGE` line.

```sh
python3 integrations/opencode/long_trials.py --ramo-port 12345 --max-tokens 128
```

1. Follow the prompts in the comparison terminal. Enter the requested `LOCAL` or `CLUSTER` command in the requester terminal, then paste its `MODE` line into the comparison terminal.
2. After each group finishes, paste just its `WORKER` lines. The client checks the reported input lengths, Q4 use and local placement. The provider's `GRANT` lines stay in its terminal.
3. Repeat with `--max-tokens 256` and `--max-tokens 512`. Each command uses a new isolated OpenCode process. Finish by entering `STOP` on the requester and then the provider.

The [public programming prompts](long_workloads.json) include four tasks per limit. Use `--children 2` to run only the first two. By default the command runs two matched comparisons, reversing order for the second. Use `--cluster-first` to reverse the starting order or `--rounds 1` for one comparison. Initial verification and manual control time are outside each group's wall time. Human delays may let a warm worker expire. Start a fresh pair of test agents if the requester's 89-minute or provider's 95-minute time limit is near.

Each comparison prints one JSON record with timings, worker counts, token counts, finish reasons and the number of identical answers. It omits text and session identifiers. A result with zero remote jobs is a local scheduling decision. `over_40_percent` compares the raw elapsed times before rounding. It measures latency alone. Inspect `completion_tokens` and `finish` for each child. A 512-token budget can yield fewer than 128 tokens or cut off a longer answer. Use [the parallel client](AGENT_TASKS.md#longer-answers-with-q4) to inspect generated code separately.

The final message on standard error checks the time target for this one budget. Both orders must run, every comparison must save strictly more than 40%, and every cluster group must use both machines. The check also requires the same initial local slot count and matching per-task output lengths of at least 128 tokens. A passing timing check says nothing about completeness or correctness.

## Long Q4 replies on an M5 and a Radeon RX 580

These measurements used OpenCode 1.18.35, four text-only children per parent, and the same public Python tasks on each side. Both computers had the identical Q4 conversion of the pinned DeepSeek V2 Lite Chat checkpoint. The requester ran Metal and the Debian provider ran Vulkan. The hosts communicated directly over the LAN using temporary Ramo identities. No other node participated. Times include child session creation, queueing, any worker startup and all four replies. They exclude one-time conversion, file verification and starting OpenCode. We kept normal memory protections, without forcing a fixed slot count or flushing caches.

### First measurements

This series preceded the final scheduling and Vulkan changes. The first 128-token group went to the cluster, the first 256-token group ran locally and the first 512-token group went to the cluster. Each row represents one pair.

| Token limit | M5 | Cluster | Time saved | Initial M5 slots, local / cluster | Jobs on PC | Identical texts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 102.456 s | 126.270 s | −23.24% | 2 / 1 | 1/4 | 3/4 |
| 256 | 188.843 s | 402.875 s | −113.34% | 2 / 1 | 2/4 | 2/4 |
| 512 | 317.023 s | 528.759 s | −66.79% | 2 / 2 | 1/4 | 3/4 |

All 24 replies hit the selected limit. Identical replies can still contain incomplete code. Slot counts reflect eligibility when selecting the mode and can change before or during a request. In a separate initial 128-token run with one eligible local slot on both sides, an even split took 229.823 s versus 168.049 s on the M5 alone. Giving the unmeasured peer one task reduced the cluster time in the next run. Local capacity also changed, so the two cluster timings cannot establish a controlled speedup.

At 256 tokens, the Mac finished both tasks within 94.1 s while the last remote task took 402.8 s including queueing. The two remote tasks together requested about 245 GiB of logical reads. They reported at most 1.1 s of foreground read wait each. That counter excludes GPU uploads, computation and networking. At 512 tokens, the peer joined after the local work had already started. This motivated retaining local placements when capacity improves, using measured solo costs until the peer has concurrent timings, and rechecking the remaining placements when a timing expires.

### Grouped projections on the RX 580

A separate hardware test compared the original Q4 worker (A) to grouped projections (B) in A-B-B-A order. Each run started a fresh helper after verification, advanced one slot and then reused the worker with two slots. Each slot received eight input tokens and generated 16 greedy predictions. The sequence of predictions matched across all runs. Times cover all 23 steps per request, excluding process initialization.

| Active slots | A, two runs | B, two runs | Total time saved |
| --- | ---: | ---: | ---: |
| One | 9.958 + 10.383 s | 9.920 + 9.383 s | 5.10% |
| Two | 14.482 + 17.934 s | 14.466 + 15.836 s | 6.52% |

These small samples measure the worker alone. Both configurations were close on the first two-slot comparison. An end-to-end gain also requires a suitable mix of tasks and workers.

### Repeat with grouped Vulkan projections

The second series reversed the order within each pair. The M5 was eligible for two slots when selecting each mode. The PC reused its previous helper at 256 tokens. The other two cluster groups started new helpers.

| Token limit | M5 | Cluster | Time saved | Jobs on PC | Identical texts |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 | 116.026 s | 189.712 s | −63.51% | 2/4 | 2/4 |
| 256 | 160.747 s | 191.583 s | −19.18% | 1/4 | 3/4 |
| 512 | 315.966 s | 694.003 s | −119.64% | 2/4 | 2/4 |

All 24 replies again reached the limit. The faster isolated Vulkan path did not produce faster OpenCode sessions than the Mac alone. Placement and memory headroom varied between runs. The 512-token pair illustrates the cost of a late second assignment. Both local replies finished in under 159 seconds. The two remote replies finished together at nearly 694 seconds, including queueing.

After this series, the scheduler was changed to probe an unmeasured continuous peer with a single task even when local pair throughput is known, and to retain assignments that fit either local slot count. The tests in [serial_local_test.go](../../agent/dispatch/serial_local_test.go) cover these decisions with a virtual clock. A scheduling test does not measure inference performance.

### Final placement check

The final build ran the 128-token comparison in a fresh session. Another session ran 256 and 512 tokens, in that order. The Mac went first at 128 and 256 tokens. The cluster went first at 512 tokens, reusing the PC worker from the 256-token group. Each cluster group assigned three tasks to Metal and one to Vulkan.

| Token limit | M5 | Cluster | Time saved | Initial M5 slots, local / cluster | Identical texts |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 | 119.966 s | 112.907 s | 5.88% | 2 / 2 | 3/4 |
| 256 | 309.690 s | 191.575 s | 38.14% | 1 / 2 | 3/4 |
| 512 | 434.767 s | 422.422 s | 2.84% | 1 / 2 | 3/4 |

The 40% target remains unproven. At 256 tokens the last two cluster times differ by just 8 ms while the controls differ by almost 149 seconds. The final control started with a single eligible slot. The 512-token control also started with a different slot count from the cluster. These pairs do not isolate the effect of the Radeon. The 128-token result has matching initial capacity and is a single comparison.

Every child reached the token cap. Equal token counts do not guarantee usable answers. The benchmark checked transport and compared outputs without executing generated code. Increasing throughput alone cannot establish that the programming tasks were solved.

## Resident Q4 experts and quality checks

The [coding comparison](QUALITY.md) adds seven functional checks per task, counts truncated outputs and tests both orders at every budget. Use `RAMO_TEST_LAN_METRICS=1` on the Mac before launching the requester. Each `PLACEMENT` line records the assigned slot count, actual overlap, calibration, queue time, execution time, local worker reuse and whether a speculative copy ran or returned the answer. The matching `WORKER` record names the initial placement. Check the provider's `GRANT` for remote reuse. Omit the extra lines when using the earlier timing-only client.

### Radeon worker in isolation

The [resident Q4 path](../../linux-vulkan/README.md#optional-q4-routed-experts) keeps the six routed experts' intermediate results on the RX 580. One hardware sequence used the same eight input tokens and sixteen greedy predictions per slot as the earlier projection test. Each helper ran one slot first and then two slots together. The table shows wall time for the final fifteen decode steps in each run, excluding prompt processing and the first prediction.

| Build in execution order | One slot | Two slots |
| --- | ---: | ---: |
| Previous grouped path | 6.589 s | 12.462 s |
| Grouped with profiling | 5.602 s | 12.345 s |
| Resident intermediates | 4.805 s | 9.756 s |
| Resident with direct input writes and batched uploads | 4.476 s | 8.614 s |
| Resident intermediates | 6.470 s | 16.174 s |
| Previous grouped path | 6.043 s | 12.221 s |

All 48 token IDs matched the reference in each run. In the profiled run, 11,558 weight and table transfers took 8.159 s of 26.125 s including prompt processing. Timers overlap with GPU waits. In the second resident-only run, the two-slot worker requested 21.55 GiB of logical weight reads compared with 11.13 GiB in its first run. File cache hits count as logical reads. This spread and the single sample of the combined change preclude a stable speed claim. The device probe separately compares two complete 2,048-element outputs byte for byte with the host activation path.

### First coding trial, before the queue correction

The M5 with 24 GiB and the RX 580 with 8 GiB on a 16 GiB Linux PC ran the same verified DeepSeek V2 Lite Chat Q4 profile through OpenCode 1.18.35. Each row represents two groups of four independent children with the same prompts. The second pass reversed the order within each pair. The Mac had two eligible slots and used both in every group. The two higher budgets included a docstring request. These are different tasks from the previous long-response benchmark.

| Limit | First | M5 | Cluster | Time saved | PC replies | Same text | Solved M5 / cluster |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | M5 | 84.830 s | 68.245 s | 19.55% | 1/4 | 4/4 | 3 / 3 |
| 256 | Cluster | 224.373 s | 240.435 s | -7.16% | 0/4 | 4/4 | 0 / 0 |
| 512 | M5 | 358.641 s | 555.866 s | -54.99% | 2/4 | 2/4 | 0 / 0 |
| 128 | Cluster | 67.376 s | 51.370 s | 23.76% | 1/4 | 4/4 | 3 / 3 |
| 256 | M5 | 168.111 s | 146.425 s | 12.90% | 1/4 | 3/4 | 0 / 0 |
| 512 | Cluster | 320.778 s | 289.190 s | 9.85% | 1/4 | 3/4 | 0 / 0 |

Including the 256-token group that placed every job locally, total time rose from 1,224.109 s to 1,351.531 s, **10.41% longer**. Each side solved 6 of 24 tasks and truncated 14. The short responses were 39–65 tokens. One used a forbidden import. Each longer group at 256 had one complete response that passed only four of seven checks. Every 512-token answer reached the cap. Even identical output can be unusable.

In the slower 512-token cluster group, both Mac tasks finished within 162 s. Two pending jobs joined the PC seven seconds into the run and finished after about 549 and 556 s. Both local copies started, but neither met the acceptance conditions. The remote texts for those two tasks differed from the local controls. In the opposite order, a single PC job and three Mac jobs finished within 12 s of one another.

A [virtual-clock regression](../../agent/dispatch/long_overflow_test.go) reproduced the queue decision when a solo timing expired seven seconds into a batch. For requests of 128 tokens or more, the live queue now limits an unmeasured continuous peer to one stream when a local alternative exists. Measured pairs, short calibration jobs and peer-only choices remain eligible for two streams. A local copy now stops at the first discrepancy with its initial prefix. A completed answer still needs an exact match against the updated peer prefix and a natural stop. A losing copy's teardown time stays in the client measurement and is excluded from the peer's cost estimate.

### Follow-up with the revised scheduler

A new session ran the same four tasks per budget with the [concise instruction](QUALITY.md) at 256 and 512. The 128-token group used the original prompts. Each row used one order. The PC completed one task at each higher limit. No local recovery was needed. Both sides had two eligible local slots. The elapsed times below include automatic local-only decisions.

| Limit | First | M5 | Cluster | Time saved | Actual output range, M5 / cluster | Same text | Solved M5 / cluster |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| 256 | M5 | 123.020 s | 105.773 s | 14.02% | 46–123 / 46–132 | 3/4 | 0 / 0 |
| 512 | Cluster | 141.744 s | 128.631 s | 9.25% | 61–172 / 84–172 | 3/4 | 0 / 0 |
| 128 | M5 | 55.996 s | 55.261 s | 1.31% | 39–65 / 39–65 | 4/4 | 3 / 3 |

Total elapsed time was 320.760 s locally and 289.665 s with clustering enabled, a 9.69% reduction. The last row used the Mac for all eight replies. Neither higher-budget comparison matched all output lengths. Only two answers per setup at 512 reached 128 tokens. None of the eight longer tasks passed all cases on either side. The cluster answer for `streak` passed two cases compared with three on the Mac. There were no truncations. This run cannot establish equivalent quality, stable acceleration or the effect of scheduling in isolation. The concise instruction remains an optional benchmark variation.

### Full responses to the original 256-token tasks

The revised build ran the four unmodified 256-token prompts with a 512-token ceiling in a new OpenCode session. To reproduce, add `--workload 256 --max-tokens 512 --cluster-first` to the [quality command](QUALITY.md). Each configuration produced eight complete answers without hitting the cap. This tests one set of tasks with a larger budget. It does not replace the standard three-budget trial.

| First | M5 | Cluster | Time saved | PC replies | Same text | Passed cases per side |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cluster | 276.416 s | 195.867 s | 29.14% | 1/4 | 3/4 | 13/28 |
| M5 | 239.355 s | 243.034 s | −1.54% | 0/4 | 4/4 | 13/28 |

The first cluster group returned 1,450 tokens instead of the local control's 1,525. The PC completed one answer in 195.234 s and the last of three Mac jobs finished in 186.630 s. The local control started with a solo calibration. In the reverse order, both groups ran entirely on the M5. Across the two orders the elapsed time fell by 14.90%. This includes automatic placement and does not isolate a hardware speedup.

All answers were 250–443 tokens long. In every group, `unite` passed 6/7 cases, `streak` 1/7, `leaderboard` 4/7 and `missing` 2/7. None of the four functions passed all cases. Giving the model more space eliminated truncation on these tasks. The results do not demonstrate stable savings above 40% or sufficient answer quality.

## Mixed precision on an M5 and a Radeon RX 580

One physical run of the OpenCode test above used an M5 with 24 GiB and a Linux PC with 16 GiB and an 8 GiB RX 580. Both had DeepSeek V2 Lite Chat BF16. The PC stored a separate 8.38 GiB file for the routed expert weights, which take 26.81 GiB in the original checkpoint. The PC expanded 4-bit values on the GPU. The Mac used BF16 throughout.

The test used OpenCode 1.18.35, seven independent child sessions per group, a limit of 24 output tokens per child and automatic placement. The Mac had room for two local slots at the start of every group. One Linux worker could run two sequences. Times include child creation, queueing and the last answer.

| Public group | M5 | Cluster | Time saved | Jobs on PC | Identical texts | Output tokens, M5 / cluster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| review | 106.893 s | 71.012 s | 33.57% | 3/7 | 7/7 | 98 / 98 |
| sql | 101.401 s | 66.318 s | 34.60% | 3/7 | 6/7 | 123 / 121 |
| tests | 114.772 s | 78.433 s | 31.66% | 4/7 | 4/7 | 127 / 127 |

The three groups took **323.066 s on the M5 and 215.763 s on the cluster** (33.2% less time). The run order was cluster review, cluster SQL, local SQL, local tests, cluster tests, local review. The PC started a new worker for review, reused it for SQL and started another for tests. The clock excludes conversion, initial disk verification on the PC (109.52 s for the checkpoint and 21.47 s for Q4) and an initial local pair (21.201 s). The first timed cluster group includes Linux worker startup.

This is one comparison per group. Independent tasks can overlap even when a single reply would be slower on the cluster. Output differences matter. 9 local answers and 9 cluster answers reached the token cap. Some answers contained incorrect code on both paths. Text matches alone cannot establish correctness or quantify the effect of compression. Repeat with fresh processes and longer budgets before generalizing these results.
