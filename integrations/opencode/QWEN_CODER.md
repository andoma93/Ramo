# Qwen Coder in Ramo for OpenCode

Run independent coding conversations on an Apple silicon Mac and a trusted Linux AMD computer. Select **ramo-coder** for one conversation or start several children together. Ramo places whole requests on available GPUs. Each computer needs the same weights. A single answer runs on one GPU.

This is a **source preview**. Use matching [Mac](../../macOS/build.sh) and [Linux](../../desktop/README.md#run-from-source) builds. The 0.39.0 downloads predate this feature. The default OpenCode agent and existing DeepSeek permissions stay unchanged.

## Prepare each computer

1. Use the account that runs Ramo. Create a private directory with `mkdir -m 700 ~/.ramo-coder` if needed. Save the [official Qwen2.5 Coder 7B Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/tree/13fb94bfda8c8cf22497dc57b78f391a9acb426a) there as `qwen2.5-coder-7b-instruct-q4_k_m.gguf` (4.36 GiB). Use a regular file writable only by its owner. Copy it here instead of using a symbolic or hard link.
2. From the Ramo repository root run `sh integrations/opencode/prepare-coder.sh`. This checks the model and installs the pinned [llama.cpp b13837](https://github.com/ggml-org/llama.cpp/releases/tag/b13837) runtime for macOS arm64 or Linux x86-64. To work offline, pass the absolute path to the matching release archive. The script verifies both SHA-256 digests and refuses to replace an existing runtime directory. The runtime runs as your account, so keep its folder private.
3. Restart Ramo. For local use, select an active network and enable **OpenCode** and **Qwen Coder 7B** in **Settings → Cluster models** on the Mac. The switch appears when the files are in place. The Mac checks for 5.5 GiB of headroom before a cold load. Both machines require full GPU offload.

On every cold worker start Ramo reads the whole model. Up to four readers check sixteen ordered ranges against SHA-256 digests embedded in Ramo. Installation still checks the original file digest. On Linux an ordinary user can reuse compiled Mesa shaders in `~/.ramo-cache/ramo-coder` with a 128 MiB cache setting. If the private directory is unavailable Ramo disables this cache. Closing a worker clears its temporary directory. Revoking model access leaves the files and shaders in place.

**Who sees the prompt?** While OpenCode is enabled, other local programs can send tasks through the Mac's loopback endpoint. Each selected provider receives the full assigned conversation over Ramo's authenticated connection. Keep sensitive content out of tasks unless every eligible computer is trusted with it. The model runs offline through a private local socket. OpenCode can keep its own local history.

## Add a Linux provider

[Pair both computers and enable mutual trust](../../desktop/README.md#start-a-cluster) on the intended network. [Select a cluster](../../RESOURCES.md#create-a-cluster) containing the Linux computer on the Mac. If Linux has an active cluster, include the Mac there too. The Linux account needs Vulkan access and at least 5.5 GiB of free AMD VRAM. A four-slot worker needs 6 GiB free at startup.

On Linux, explicitly allow one Mac for this model. Copy the full **public** fingerprint shown by Ramo on the Mac, verify it against the paired computer, and run the following as the Ramo user.

```sh
(
  set -eu
  umask 077
  cd "$HOME/.ramo-coder"
  printf 'Trusted Mac fingerprint > '
  read -r pin
  pin=$(printf '%s' "$pin" | tr -d ' ' | tr 'a-f' 'A-F')
  printf '%s\n' "$pin" | grep -Eq '^[0-9A-F]{64}$'
  file=$(mktemp ./access.XXXXXXXX)
  printf 'provide-v1 %s\n' "$pin" > "$file"
  mv -f "$file" access
)
```

This replaces the previous model permission. For a service, the directory must be visible under the service account's actual home. To revoke access, remove `~/.ramo-coder/access` on Linux or turn off **Qwen Coder 7B** on the Mac. The files remain installed. Loss of trust, membership or the selected network stops affected work.

## Run a conversation

Use OpenCode 1.18.35. From the repository root, try the [dedicated profile](opencode.json) for one command.

```sh
OPENCODE_CONFIG="$PWD/integrations/opencode/opencode.json" \
  opencode run --agent ramo-coder 'Write a Python function to validate a date range.'
```

Or start independent child sessions with Python 3.11+ and the local OpenCode CLI.

```sh
python3 integrations/opencode/parallel.py --isolated --qwen-coder \
  --ramo-port 19427 --max-tokens 512 \
  'Write a small Python ring buffer.' \
  'Give three edge cases for a bounded queue.' \
  'Explain how to test cancellation of an async task.' \
  'Write a Python iterator over overlapping windows.'
```

The agent accepts text only and has no tools or file access. Keep the formatted conversation within 8,192 bytes and 1,536 input tokens, with up to 512 output tokens. Ramo rejects excess input. Ramo adds implementation guidance for explicit Python code requests with at least 256 reply tokens available and other programming requests with at least 384. For Python sorting tasks that explicitly refer to original positions or input order, a budget of at least 384 also enables guidance on keeping indices. A sorted result alone does not trigger this suggestion. A short question can still ask for a precise answer without code. Responses arrive after generation completes. Review generated code before use.

## How scheduling works

The coordinator briefly groups new work (55 ms), prioritizes predicted work and promotes waiting requests after two seconds. It considers selected links, available GPU slots, model permissions, memory and active jobs. When all waiting jobs fit on the Mac it avoids starting a second GPU. When the Mac is full or short of memory, a compatible peer can pick up work. In a mixed queue it prefers the Mac for the longest replies when a wide peer can process the next group. Free slots take waiting work without a fixed split. The Mac has four slots. Each Linux provider can offer two or four. A failed reservation can fall back locally before any conversation is submitted. A submitted request is never silently replayed.

The coordinator estimates work from input size and the fraction of the output budget typically used in three bands (up to 128, up to 256 and above 256). It uses the running cost per token after three eligible completions on a device. Short probes, invalid replies and stale device rates do not count. A change of active cluster resets this history. The estimator stores aggregate costs in memory without prompts, prompt fingerprints or task names. Estimates never shorten a reply limit.

When both devices have recent measurements, a peer that is over 20% faster can take priority. For a final queued job, Ramo can wait for an occupied Mac slot if the peer is predicted to take over 25% longer than waiting and running locally. Completion or the first regular check after two seconds in the queue triggers reconsideration. Five-minute request deadlines still apply.

Each GPU can keep its model warm for up to three idle minutes. Requests start with fresh contexts. Memory pressure can release the worker earlier. Model files stay on their respective machines. SSH and the earlier Python placement adapter are unnecessary during inference.

## Measure correct answers per minute

Use the [isolated evaluator](QUALITY.md#grading-boundary) with a locally prepared Docker image. Run on idle machines on power. Use the same Ramo bridge twice to keep the runtime, GPU settings and model identical on the Mac.

```sh
python3 integrations/opencode/native_coder.py --local-port 19427 \
  --cluster-port 19427 --warmup --cycles 3 > native-results.json
```

The local control explicitly forbids peer work. A loopback observer matches each result to a real OpenCode child session and records placement and timing. Three parents launch four children each, with 128, 256 and 512 reply token budgets available concurrently. Time includes parent and child creation, queueing, network and the last answer. Model preparation, optional warm-up, starting OpenCode and offline grading are separate. The JSON omits prompts, generated code and device identifiers.

Each task must meet all seven [checks](quality_cases.py), finish within budget, and follow the requested format and documentation rules. Divide total solved tasks by total elapsed minutes for each configuration. The `stable_over_80_percent` check requires all three budgets, both orders in at least three cycles, a gain strictly above 80% in every pair and overall, four overlapping Mac control runs, overlapping local and remote work, complete timing receipts, matched input token counts and no task-level quality regression. The previous 60% check remains available. The twelve [public tasks](quality_workloads.json) repeat across cycles. A budget is a ceiling. The report counts correct answers actually reaching 128, 256 and 384 tokens. When enough history exists, `estimate_ms` is the predicted run time before dispatch, excluding queue time.

For separate quality checks, run two additional groups of four programming tasks. Each group runs alongside four unscored requests. The report distinguishes assignments for the two groups. Only use the main mixed run for the speed comparison.

```sh
python3 integrations/opencode/coder_holdout.py --local-port 19427 \
  --cluster-port 19427 --with-load > extra.json
python3 integrations/opencode/coder_holdout.py --local-port 19427 \
  --cluster-port 19427 --with-load --validation > validation.json
```

## Results on an M5 and a Radeon RX 580

The native bridge was tested with temporary identities and a direct LAN route on a 24 GiB M5 and an 8 GiB RX 580 running Linux. OpenCode 1.18.35 sent real requests through the app's HTTP handler and the Ramo TLS provider. The test supplied the peer route and trust in isolation. It did not exercise installation, discovery, or the user's saved permissions. Both sides used the same Q4_K_M weights, llama.cpp b13837, greedy generation and four Mac slots. The cluster could add four Vulkan slots.

| Cycle | First | Mac seconds | Cluster seconds | PC replies | Gain in correct answers/min |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Mac | 31.594 | 20.967 | 7 | +50.68% |
| 1 | Cluster | 33.900 | 20.728 | 7 | +63.55% |
| 2 | Mac | 31.605 | 18.886 | 7 | +67.35% |
| 2 | Cluster | 31.757 | 18.989 | 7 | +67.24% |
| 3 | Mac | 32.029 | 18.481 | 7 | +73.31% |
| 3 | Cluster | 31.736 | 18.714 | 7 | +69.58% |

Both configurations solved the same six of twelve tasks on each run. **11.21 correct answers per minute on the Mac became 18.50 with the Radeon (+64.96%).** None of the six pairs exceeded 80%. All six had four simultaneous local runs on the control and eight concurrent requests on the cluster. These measurements include transport and do not measure GPU utilization. Results agreed on every task grade and 66 of 72 answer texts.

| Reply limit | Solved on each side | Passed checks on each side | Truncated on each side | Replies from the PC |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 18/24 | 144/168 | 0 | 18 |
| 256 | 6/24 | 84/168 | 0 | 24 |
| 512 | 12/24 | 150/168 | 0 | 0 |

The two distinct long solves were `reconcile` (263 output tokens) and `timetable` (331). Neither side generated a reply of 384 tokens or more. The final completion in all six cluster batches was `summarize` on the Mac (353 tokens, five of seven checks). At equal accuracy the cluster would have to finish all six batches in at most 107.011 seconds, versus 116.765 observed, and also pass each pair individually. The last job on the Mac spent an average of 0.051 seconds in the queue and 18.704 seconds running. In five of six pairs this one run already exceeded the time available for the entire cluster batch to gain 80%. Of the 72 cluster assignments, 66 had run time estimates. The sum of absolute errors divided by total observed run time for those assignments was 13.9%.

In the [previous run](https://github.com/andoma93/Ramo/blob/13062be18acdbb52fc0060a09ce0649e3fa294f3/integrations/opencode/QWEN_CODER.md#results-on-an-m5-and-a-radeon-rx-580), the rates were 9.09 and 15.06 (+65.63%). Each configuration solved one of the four long tasks, passed 108/168 long checks and truncated six medium replies. Both configurations improved in absolute terms. The relative benefit of the second GPU decreased. The public exercises informed the instructions, so these results cannot establish general coding accuracy.

### Startup

Six warm-up requests took 1.873 seconds on the Mac and 7.756 seconds for the cluster with the Mac already warm. The earlier series took 3.204 and 18.567 seconds respectively. Warm-up is outside the rate above.

Separate Linux two-slot process launches, each ending with a short reply, took 17.29 and 17.29 seconds before the change. With the new checks and a populated shader cache, launches took 6.82, 6.72 and 6.69 seconds. Reading and verifying the 4.36 GiB model alone took 10.19 seconds sequentially and 2.67 seconds in parallel on this PC. These are fresh model processes with filesystem data cached by the OS. A cold boot or first-time shader compilation can take longer.

### Additional quality checks

The table shows one run per configuration with a 512-token limit on each set. Four additional jobs supplied load and are excluded from these scores. The checks are separate from the speed measurement.

| Set | Mac solved | Cluster solved | Mac checks | Cluster checks | Scored on PC |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Regression](coder_holdout.py) | 0/4 | 0/4 | 11/28 | 11/28 | 2/4 |
| [Validation](coder_validation.py) | 0/4 | 0/4 | 8/28 | 8/28 | 2/4 |

An initial variant applied index tracking guidance to all Python sorting tasks. It gained 62.80% on the main queue but passed only 7/28 checks on the regression set, down from 11/28 with the previous source version. The first correction recovered 10/28. The last adjustment excluded a mention of input order that referred to a different output field. A before-and-after comparison of all model messages confirmed that it changed one regression prompt and left all twelve timed prompts and four independent validation prompts unchanged. We reran the affected set.

Neither device configuration fully solved any of the eight additional tasks. The improvement on the public tasks did not establish a general improvement on unfamiliar programs.

## Experiments on longer answers

### Measure the whole queue

[The long-task test](coder_challenge.py) starts two OpenCode parents with four independent children each. It combines the regression and validation exercises above. Add `--transfer` for a third group of four problems developed separately from the instruction trials. Every task counts. Each has a 512-token ceiling, seven checks and the same output and documentation rules. A ceiling does not guarantee a long answer. The report counts correct answers that actually reached 128, 256 and 384 tokens.

```sh
python3 integrations/opencode/coder_challenge.py --local-port 19427 \
  --cluster-port 19427 --warmup --cycles 3 --transfer > long-results.json
```

The stability rule uses all selected tasks in every pair, with the same timing, overlap, quality and order requirements as the mixed test. Zero correct Mac answers give an undefined percentage. A single order is useful for diagnosis but cannot establish stability. Groups share a clock, so only the whole queue has a rate.

### Optional second pass

Add `--review` to the long-task command to request a second pass in the cluster. Clients can request this for an individual Qwen Coder chat by setting the HTTP header `X-Ramo-Review: 1`. Never combine it with `X-Ramo-Local-Only`. The usual model permission, active cluster, network and trust requirements still apply.

For an explicit Python implementation request with at least 384 reply tokens available, Ramo can send the conversation **and the local draft** to a trusted Linux GPU. A complete single function with a one-line signature must fit the normal input bounds together with the review request. A peer that generated the original answer does not review it. Neither Ramo worker runs generated code. Only the separate isolated evaluator runs tests.

Queued first attempts get slots first. Waiting takes at most 15 seconds and the extra generation at most 90 seconds, within the original request deadline. A running review can occupy a slot while later jobs arrive. A timeout, malformed reply, changed signature or missing documentation can leave the draft in place. The format checks cannot establish correctness. A replacement can introduce bugs. Check the returned code.

The response header `X-Ramo-Review` records `skipped`, `kept` or `revised`. The observer also records `X-Ramo-Review-Ms`, `X-Ramo-Draft-Tokens` and `X-Ramo-Review-Tokens`. Placement describes the first attempt. Review time includes waiting and can overlap other work. The rate uses elapsed time through the last answer, including reviews.

### Optional Mac decoding experiment

Launch the Apple silicon coordinator with `RAMO_CODER_SPECULATIVE=ngram` in its environment before starting the Qwen Coder worker. Restart without the variable to restore normal decoding. The pinned runtime looks for a matching sequence of four tokens in the current request and proposes at most four more tokens for the model to verify. Slots stay separate. This uses no second model and leaves prompt caching off.

### Compare an existing MLX model offline

Use a trusted local snapshot of `mlx-community/Qwen3-4B-Instruct-2507-4bit` and MLX-LM 0.32.2 on Apple silicon. The script verifies the weight file and reads the local configuration and tokenizer. Supply the same local grading image for both runs.

```sh
python3 integrations/opencode/coder_mlx.py --model "$SNAPSHOT" --image "$IMAGE" > standard.json
python3 integrations/opencode/coder_mlx.py --model "$SNAPSHOT" --image "$IMAGE" --concise > concise.json
```

This general-purpose model runs three batches of four. It uses the public long tasks and the original eight additional exercises. Append `--transfer` to evaluate the four independent exercises as a separate fourth group. The `new_tasks` summary always covers the same original eight. The `summary` field includes every selected group. Timing covers generation only. Native OpenCode uses a different runtime, tokenizer and instruction selection, including an extra hint for some sorting requests. Compare the number of correct answers and the effect of instructions within each configuration. Use the paired OpenCode runs for cluster speed.

## Results with speculative decoding and peer review

We kept the hardware, runtime and isolated LAN setup described above. The Mac used the optional n-gram setting for both sides of each pair. The Radeon used normal decoding. Peer review was off for the mixed queue. Neither experiment is enabled by default.

### Mixed OpenCode queue

| Cycle | First | Mac seconds | Cluster seconds | PC replies | Gain in correct answers/min |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Mac | 34.315 | 21.290 | 7 | +61.18% |
| 1 | Cluster | 35.197 | 21.433 | 7 | +64.22% |
| 2 | Mac | 34.376 | 22.174 | 7 | +55.03% |
| 2 | Cluster | 34.664 | 20.980 | 7 | +65.22% |
| 3 | Mac | 33.160 | 20.693 | 7 | +60.25% |
| 3 | Cluster | 33.410 | 21.860 | 7 | +52.84% |

The Mac solved 36 of 72 attempts in 205.122 seconds (10.53 per minute). The cluster solved 36 in 128.430 seconds (16.82 per minute). The gain was **59.72%**. No pair cleared 80%. Four control jobs and eight cluster jobs overlapped in each comparison. Both sides passed 378/504 checks without truncation. Of the 24 attempts with a 512-token limit, each side solved 12 and passed 150/168 checks. All 12 correct long-group replies reached 256 tokens. None reached 384. Across all budgets, 66/72 pairs had identical text.

Every cluster run ended with a 512-budget job on the Mac. The last Radeon reply arrived 2.70 seconds earlier on average. With unchanged correctness the cluster would have to average under 18.99 seconds to exceed 80% overall, down from 21.41 seconds. Stability would also require clearing the threshold in each pair.

A separate local pilot generated twelve drafts in four-way batches. Normal decoding took 61.07 seconds and speculative decoding took 60.87 seconds with identical text. A single comparison cannot distinguish a small improvement from run-to-run variation. The earlier series without speculation achieved higher absolute rates on both sides. Those series were separate runs, so they cannot isolate the cause of the difference.

### Choosing the long-answer configuration

The original eight additional exercises now form a development set. Six alternative instructions produced between zero and one fully correct answer on the four public long tasks and zero on the eight additional tasks. We kept the existing primary instructions. On the first eight-task OpenCode pair with review, a reviewer allowed to keep uncertain drafts returned three unchanged answers. The cluster solved 0/8 with 19/56 checks in 37.19 seconds. An unreviewed cluster run took 28.85 seconds with the same scores.

Four further rewrite instructions were evaluated separately on the Radeon using the same stored drafts. The selected instruction preserved both correct public solutions and increased the check count on the eight additional tasks from 19 to 20 out of 56. No rewrite solved a whole additional task. One alternative lost a correct public solution. These pilots review all drafts and exclude scheduling. Live review only applies to eligible local drafts.

### Independent exercises and the live reviewer

We fixed the settings before running the [four transfer exercises](coder_transfer.py). Each pair launched all twelve 512-budget tasks at once. The second pair reversed the order and enabled the selected review instruction only on the cluster.

| Pair | Hardware | Seconds | Solved | Original eight checks | Transfer checks | PC first attempts | Revised |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Mac | 58.824 | 0/12 | 19/56 | 11/28 | 0 | 0 |
| 1 | Both | 39.792 | 0/12 | 19/56 | 11/28 | 6 | 0 |
| 2 | Both with review | 58.184 | 0/12 | 19/56 | 11/28 | 5 | 4 |
| 2 | Mac | 62.796 | 0/12 | 19/56 | 11/28 | 0 | 0 |

Neither pair has a defined relative gain in correct answers. The first pair finished faster with the second GPU. Four replacements in the second pair cost 803 extra generated tokens and did not improve the score. Different placements and one pair per setting limit conclusions about the timing difference.

### Local alternative

The existing Qwen3 4B Instruct 2507 four-bit snapshot was tested with MLX-LM 0.32.2. Standard instructions solved 0/8, passed 4/56 checks and truncated six replies. Concise instructions solved 1/8, passed 17/56 checks and truncated two replies. The one correct answer used 384 tokens. Qwen2.5 Coder passed more individual checks on those eight tasks but did not solve a whole task.

On the four independent exercises, concise instructions solved 1/4 and passed 12/28 checks. The same 408-token solution to the ranking problem passed in the original, reversed and half-rotated batch orders. Standard instructions passed 0/28 in both original and reversed order. These are repeated measurements on four problems. In total the concise configuration solved 2/12 distinct additional tasks and passed 29/84 checks, compared with 0/12 and 30/84 in the native run. This warrants a larger comparison before changing the model or the default instructions.
