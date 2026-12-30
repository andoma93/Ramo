# OpenCode quality benchmark

For a matched DeepSeek and Qwen Coder experiment, see [Compare correct OpenCode answers per minute](CODER.md). It uses the same tasks and grading rules with a separate throughput target.

Compare the time and number of usable replies from four text-only OpenCode children on the Mac and on the cluster. Each [workload](quality_workloads.json) asks for one Python function per child. A separate local evaluator checks seven [held-out cases](quality_cases.py) for each task. The cases are public and omitted from the prompts. The original [long-response benchmark](LAN_BENCHMARK.md#compare-longer-q4-replies) still uses its own unchanged prompts. Compare runs only within the same workload.

## Run a comparison

1. On the Mac, use Docker with a trusted local Linux Python 3.11+ image. The default is `python:3.13-slim`. Use `--image` for another local image, preferably pinned by digest. The runner never pulls an image. Avoid images with private data, credentials, or declared volumes.
2. Export `RAMO_TEST_LAN_METRICS=1` in the requester terminal before starting it. Follow [the temporary LAN setup](LAN_BENCHMARK.md#compare-longer-q4-replies) with verified Q4 experts on both computers. Copy the port number printed on the requester's `BRIDGE` line.
3. In a separate Mac terminal, run the following from the repository root, replacing the example port.

```sh
python3 integrations/opencode/quality_trials.py --ramo-port 12345 --max-tokens 128
```

4. Follow the prompts. Type each requested mode in the requester terminal, then paste its `MODE` line in the comparison terminal. After the group finishes, paste the four pairs of `PLACEMENT` and `WORKER` lines in the order printed. Each worker must report Q4.
5. The second round reverses the order. Repeat the command with limits of 256 and 512. Start fresh test agents before the session time limit if needed. Finish with `STOP` on both agents.

For a quick diagnostic use `--rounds 1`. To start with the cluster use `--cluster-first`. Initial model verification, OpenCode startup, manual input and grading are outside group time. A delay between modes can still let a warm worker expire. Each time covers parent and child session creation, queueing, worker startup and all four replies. The tool grades after all timed groups in the command have finished.

If the model spends its budget on documentation, repeat the comparison with `--concise`. This appends the same request for compact code and a one-line docstring on both machines at 256 and 512 tokens. It preserves the tasks, token limits and grading criteria. Save these results separately. The summary rejects mixed prompt styles.

To distinguish a short budget from a difficult task, try `--workload 256 --max-tokens 512`. Both sides receive the original 256-token tasks and seven checks each. Only the output ceiling changes. Such runs are diagnostic. They cannot qualify for the standard stability claim.

## Read the result

Each output line is a JSON comparison without prompts, generated code, session IDs, or test data. Save each command's standard output in a separate file for aggregation. Interactive instructions use standard error.

- `functional` counts answers that match all seven expected results. Each answer has a task name, status and case count. A runtime or invalid return type can end the check before all cases are evaluated.
- `solved` additionally requires code only and a nonempty function docstring at 256 and 512 tokens. A single Python code fence is allowed. A `length` finish is counted as `truncated` and never executed or marked solved. Unsupported Python constructs also score zero.
- `solved_per_minute` divides solved tasks by end-to-end inference minutes. `time_saved_percent` compares the wall times, using the local run as the denominator.
- `identical_texts` is exact per-task text parity. `quality_preserved` requires all four tasks to be solved on both sides. Functional tests cannot prove correctness for all inputs, documentation accuracy or complexity.
- `comparable` requires identical per-task output lengths, matching initial local slot eligibility and the same maximum local slot count actually assigned. Both machines must return answers. Check `local_parallel_jobs` for overlap and `remote_completions` for peer results after subtracting local recoveries. Capacity can change during generation. The tool rejects unequal prompt token counts or a remote task in the local control.

To combine the three JSON Lines files from one build, use the following from the repository root.

```sh
python3 -B - 128.jsonl 256.jsonl 512.jsonl <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, "integrations/opencode")
from quality_trials import summarize
pairs = [json.loads(line) for path in sys.argv[1:] for line in Path(path).read_text().splitlines()]
print(json.dumps(summarize(pairs), indent=2))
PY
```

`budget_stable_over_40_percent` requires both orders at every budget, strictly more than 40% less time in **every** comparison, comparable runs, complete quality and exact text parity. The stricter `stable_over_40_percent` also requires at least 128 generated tokens for each answer in the 256- and 512-token groups. A 128-token cap is a short control because a complete answer needs room to stop. A correct concise answer can still earn a task pass even when it does not demonstrate long-answer performance. Keep all slow and failed comparisons in the report. An interrupted or missing run leaves the experiment incomplete.

## Grading boundary

Only the explicit benchmark command invokes the [evaluator](quality_runner.py). It has no role in normal Ramo or OpenCode usage. Each completed candidate goes via standard input to a fresh, unprivileged Linux container. No host paths or model files are mounted. The container has no network, a read-only root filesystem, no Linux capabilities, and limits on CPU, memory, process count, output and wall time. It checks for seccomp filtering before grading. The host compares plain result data with expected values. The worker accepts one named function using a restricted subset of Python and common built-ins. Imports and access to private names are rejected. There is no host execution fallback.

The ordinary unit tests use simulated worker results. To run the optional container checks with a prepared local image, use the following.

```sh
RAMO_TEST_QUALITY_IMAGE=python:3.13-slim python3 -IB -m unittest discover -s integrations/opencode -p 'quality*_test.py'
```
