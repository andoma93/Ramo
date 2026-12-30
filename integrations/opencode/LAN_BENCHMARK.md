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
  -test.v -test.timeout 25m -test.run '^TestWarmLANProvider$'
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
  -test.v -test.timeout 22m -test.run '^TestWarmLANClient$'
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
