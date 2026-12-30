# Compare a Mac and a Vulkan PC

These developer tests use DeepSeek V2 Lite Chat BF16 on two physical computers. The Mac runs the same batch API as the [command-line client](AGENT_TASKS.md). The PC runs one Vulkan worker at a time. The tests use temporary identities, a private TCP port and direct Ramo TLS. SSH carries the public pairing information and test controls. The model stays on each computer.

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
with parallel.isolated(12345, max_tokens=24) as (port, password):
    for mode, name in sequence:
        input(f"Enter {mode} in the requester terminal, then press Return here. ")
        run = parallel.run(port, tasks[name], password=password)
        rows = run["results"]
        texts = [row["text"] for row in rows]
        print(mode, name, run["elapsed_ms"], [row["finish"] for row in rows])
        if answers.setdefault(name, texts) != texts:
            print("Different answers. Inspect both results before comparing speed.")
```

End the requester and then the provider with `STOP`. The test has a time limit. If it expires, start a fresh test on **both** machines. Each `WORKER` record indicates actual placement and handler time. The Python client's `elapsed_ms` is the wall time to the last answer, including session creation. Use this duration for comparisons. Never sum child times. The initial pair and single task measure startup and supply timing samples. A warm local repeat does not control for a cold server. For a cold-to-cold comparison, also run the same pair first on the Mac in a fresh test.

Compare matching tasks and output budgets, vary the order and inspect every answer for truncation and accuracy. Record where work actually ran. A lower total time does not imply a higher single-stream token rate. Calculate the reduction for each pair as `100 * (local_ms - cluster_ms) / local_ms`. A stable target requires repeated gains across workloads, including runs where there is no remote placement.
