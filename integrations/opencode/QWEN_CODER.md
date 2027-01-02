# Qwen Coder in Ramo for OpenCode

Run independent coding conversations on an Apple silicon Mac and a trusted Linux AMD computer. Choose **ramo-coder** for 7B or **ramo-qwen35** for 9B and start one or several conversations. Ramo places whole requests on available GPUs. Each computer needs the same weights. A single answer runs on one GPU.

This is a **source preview**. Use matching [Mac](../../macOS/build.sh) and [Linux](../../desktop/README.md#run-from-source) builds. The 0.39.0 downloads predate this feature. The default OpenCode agent and existing DeepSeek permissions stay unchanged.

[See the M5 and Radeon RX 580 results](#qwen35-9b-on-the-m5-and-radeon-rx-580) for throughput, accuracy and limits.

## Use Qwen3.5 9B

This optional profile runs **one selected checkpoint per process**. Start both endpoints with the same profile. A 7B permission cannot enable the 9B model. Neither selection changes the default OpenCode agent.

1. On each computer create `~/.ramo-coder` with private permissions under the account running Ramo. Download the [pinned Unsloth Q4_K_M file](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5) there as `qwen3.5-9b-q4_k_m.gguf`. Allow 5.30 GiB per computer for the model. The exact length is 5,680,522,464 bytes and the SHA-256 digest is `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`. The runtime refuses incomplete or mismatched files.
2. If b13837 is already installed for 7B, keep it. Otherwise run `sh integrations/opencode/prepare-coder.sh --qwen35` from the repository root. The optional second argument is a local runtime archive.
3. Set `RAMO_CODER_MODEL=qwen3.5-9b` in the environment that starts each Ramo process. For a service use its service environment. For a Mac source build quit the running app and launch `RAMO_CODER_MODEL=qwen3.5-9b dist/Ramo.app/Contents/MacOS/Ramo` from the repository root. Unset the variable and restart for 7B. Unknown profiles disable the worker.
4. On the Mac enable OpenCode and **Qwen3.5 9B**. On Linux follow [Add a Linux provider](#add-a-linux-provider) using `access-qwen35` instead of `access` as the destination of the permission file. Remove that specific file to revoke. The Mac needs 5,760 MiB after reserve and applicable risk limits for a cold launch and a recommended Metal working set of at least 7 GiB. Reusing a live 9B worker with four preallocated slots requires at least 512 MiB above the host reserve. A replacement must pass the full cold-start check again. While the process is running the Mac checks memory every 200 ms. Pressure or less than 385 MiB of headroom above the host reserve stops this worker. Linux requires 6.75 GiB of available VRAM for two slots or 7.25 GiB for four. The worker checks offload before sending the first conversation.
5. Choose **ramo-qwen35** in the [OpenCode profile](opencode.json) or use `parallel.py --isolated --qwen35`. The profile ID is `worker-qwen3.5-9b-q4-k-m`. The worker disables thinking in the model template, with the same 1,536 input and 512 reply token limits as the 7B profile. The optional n-gram setting has no effect on 9B.

A first-turn Python implementation request that explicitly requires code only and excludes imports gets concise guidance on the 9B profile at limits of 128 tokens or higher. For a single function, limits from 129 through 256 tokens favor compact loops and explicit handling of invalid input. Limits of at least 384 tokens add a reminder to verify the result against the specification. Other requests and follow-up turns use the existing guidance. Both computers apply the same instruction. The original conversation, grading rules and output ceiling stay unchanged.

### Experimental Linux parallelism

For the optional 9B profile, set `RAMO_CODER_PARALLEL=6` on the **Linux provider** before starting Ramo. Restart without it to restore the usual configuration. Keep the 7B settings unchanged. Six contexts need at least 7,936 MiB of free VRAM at startup. The provider chooses four if at least 7,424 MiB are available and otherwise selects two, which still require 6,912 MiB to start. Existing memory, model and access checks apply. The provider allocates the selected context count even when the coordinator sends fewer jobs.

A coordinator uses the extra slots only with one eligible provider, a ready Mac and more than ten simultaneous jobs. They must have equal reply limits of at least 384 tokens and similar input sizes. Mixed workloads, smaller batches and optional reviews keep the usual four-slot ceiling. These are independent conversations with full weights on each device. A single answer does not span both GPUs.

An unexpected Linux inference process exit makes that provider unavailable for five minutes. Its next cold start requires fresh capacity and GPU placement checks. It then uses at most two slots until the agent restarts. A planned eviction, idle timeout or user cancellation does not trigger the pause. The pause applies to this worker only. It cannot detect every GPU fault or prevent the driver from resetting a device. See the [pilot results](#9b-scheduling-and-quality-pilot) before enabling the experimental setting.

### Compare the two configurations

Run each comparison with both sides pointing to the **same** local coordinator. The first command measures the mixed workload. The second measures the separate twelve long tasks. Prepare the [local grading image](QUALITY.md#grading-boundary) first.

```sh
python3 integrations/opencode/native_coder.py --local-port 19427 --cluster-port 19427 \
  --warmup --cycles 3 --shared-server --qwen35 > mixed-9b.json
python3 integrations/opencode/coder_challenge.py --local-port 19427 --cluster-port 19427 \
  --warmup --cycles 3 --shared-server --qwen35 --transfer > long-9b.json
```

Use `--shared-server` to run a single isolated OpenCode process per measured side. Three parent sessions still launch four distinct children each. The process uses local aliases to preserve each output budget and sends the real model ID to Ramo. Both modes verify the full request, token counts, timing and returned text. The JSON records `shared_server`. Omit the option for a separate process per group. Compare like with like.

## Prepare Qwen2.5 Coder 7B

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

The coordinator briefly groups new work (55 ms), prioritizes predicted work and promotes waiting requests after two seconds. It considers selected links, available GPU slots, model permissions, memory and active jobs. When all waiting jobs fit on the Mac it avoids starting a second GPU. When the Mac is full or short of memory, a compatible peer can pick up work. In a mixed queue it prefers the Mac for the longest replies when a wide peer can process the next group. Free slots take waiting work without a fixed split. The Mac has four slots. Each Linux provider normally offers two or four. The [optional 9B mode](#experimental-linux-parallelism) can offer six. A failed reservation can fall back locally before any conversation is submitted. A submitted request is never silently replayed.

When a comparable long batch exceeds the combined slot count, the coordinator also measures how long each device took to return all its assignments. It remembers one completed batch for up to four minutes. It blends the time per completed job with the current estimate only when the group, provider session, slot count, batch size and limit still match. Cancelled or rerouted work cannot replace this sample. On a refill the coordinator can briefly wait for the other device to free a slot. The wait is capped at five seconds per batch. Shorter or mixed batches keep the ordinary scheduler.

The coordinator estimates work from input size and the fraction of the output budget typically used in three bands (up to 128, up to 256 and above 256). It uses the running cost per token after three eligible completions on a device. Short probes, invalid replies and stale device rates do not count. A change of active cluster resets this history. The estimator stores aggregate costs in memory without prompts, prompt fingerprints or task names. Estimates never shorten a reply limit.

When both devices have recent measurements, a peer that is over 20% faster can take priority. For a final queued job, Ramo can wait for an occupied Mac slot if the peer is predicted to take over 25% longer than waiting and running locally. Completion or the first regular check after two seconds in the queue triggers reconsideration. Five-minute request deadlines still apply.

Each GPU can keep its model warm for up to three idle minutes. Requests start with fresh contexts. Memory pressure can release the worker earlier. Model files stay on their respective machines. SSH and the earlier Python placement adapter are unnecessary during inference.

### Balancing a burst and avoiding incomplete answers

With recent speed samples, Ramo estimates a finish time for every slot at the start of a burst and after each completion. For busy slots it includes the estimated remaining time. It considers the largest requests first, assigning each to the slot that would finish earliest including work already planned there. This can leave a medium job for a second local wave while a slower GPU starts shorter work now. Only the first job per free slot is dispatched. A waiting job gains priority after two seconds. A late forecast or a wait of 30 seconds returns to the ordinary queue policy. When a job finishes, actual availability determines the next placement. New devices, local controls and aged requests keep the normal queue policy.

Ramo keeps recent counts of incomplete responses separately by device and reply budget. With at least eight results at the same limit on each device, similar average input lengths and a truncation gap of at least 40 percentage points, it raises the cost of the less reliable route by up to 50%. Stale samples, restarts and cluster changes invalidate this history. A complete answer may still be wrong. Ramo never runs model-generated tests in the inference process.

For optional correctness calibration, start the coordinator with `RAMO_CODER_QUALITY` set to the absolute path of a local paired JSON report and `RAMO_CODER_QUALITY_PEER` set to the **public fingerprint** of the single provider used for the entire report. Reports omit identity, so only use one for which you know that association. The file must be regular, at most 1 MiB and writable only by its owner. The coordinator reads it once at startup. No grades come from providers.

The report must match the selected model, have both orders in at least three cycles, valid concurrent timings and no review. A preference requires four distinct remote tasks in both orders at the same limit, at least three consistent wins and no opposite wins. Repeats cannot invent extra tasks. An accepted preference takes precedence over observed truncation for that budget while that provider is the only one available. Remove both environment variables and restart to clear it. Neither source of quality information changes the reply limit or the timings reported by the benchmark.

## Measure correct answers per minute

Use the [isolated evaluator](QUALITY.md#grading-boundary) with a locally prepared Docker image. Run on idle machines on power. Use the same Ramo bridge twice to keep the runtime, GPU settings and model identical on the Mac.

```sh
python3 integrations/opencode/native_coder.py --local-port 19427 \
  --cluster-port 19427 --warmup --cycles 3 > native-results.json
```

The local control explicitly forbids peer work. A loopback observer matches each result to a real OpenCode child session and records placement and timing. Three parents launch four children each, with 128, 256 and 512 reply token budgets available concurrently. Time includes parent and child creation, queueing, network and the last answer. Model preparation, optional warm-up, starting OpenCode and offline grading are separate. The JSON omits prompts, generated code and device identifiers.

Each task must meet all seven [checks](quality_cases.py), finish within budget, and follow the requested format and documentation rules. Divide total solved tasks by total elapsed minutes for each configuration. The `stable_over_80_percent` check requires all three budgets, both orders in at least three cycles, a gain strictly above 80% in every pair and overall, four overlapping Mac control runs, overlapping local and remote work, complete timing receipts, matched input token counts and no task-level quality regression. The previous 60% check remains available. The twelve [public tasks](quality_workloads.json) repeat across cycles. A budget is a ceiling. The report counts correct answers actually reaching 128, 256 and 384 tokens. When enough history exists, `estimate_ms` is the predicted run time before dispatch, excluding queue time.

In a verified, overlapping cluster run without review, `last_local_minus_remote_ms` is the difference between the last local and remote response arrival times at the coordinator. A positive value means the Mac finished later. The summary reports the median absolute difference in `median_finish_gap_ms` only when every pair has this measurement. This includes transport time and does not establish how long either GPU was idle.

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

## Qwen3.5 9B on the M5 and Radeon RX 580

These measurements used OpenCode 1.18.35, llama.cpp b13837, a 24 GiB Apple M5, an 8 GiB RX 580 and the same temporary Ramo coordinator on both sides. Each device held a full verified checkpoint. The 9B workers confirmed 33 of 33 layers on the GPU. Each comparison used separate temporary trust and model approvals, a selected LAN route and one isolated OpenCode process per measured side (`--shared-server`). No stored grades or peer review were used. All timings below are for warm workers.

### Twelve concurrent tasks with mixed output budgets

Each row aggregates six pairs, three cycles in both orders. Each side ran the same twelve Python tasks six times. The control explicitly restricted work to the M5. Ramo recorded four concurrent requests in the control and eight across the cluster in each pair.

| Profile | M5 correct/min | Cluster correct/min | Gain | Range by pair | Solved on each side | Median finish gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 Coder 7B | 10.58 | 17.02 | +60.90% | +56.94% to +64.18% | 36/72 | 2.14 s |
| Qwen3.5 9B | 11.89 | 19.95 | +67.84% | +62.32% to +75.53% | 48/72 | 0.54 s |

Neither profile met the strict 80% target. The Radeon handled 47 of 72 requests in the 9B cluster. All six 9B pairs preserved task quality relative to the same model on the Mac. The two sides passed 372 and 396 of 504 checks respectively. The 7B profile used the optional Mac n-gram setting. The 9B profile used its own chat template and concise guidance for eligible requests. The 7B repeat ran during the 9B download. Differences between profiles include all these factors. The previous 7B run used three separate OpenCode processes and an earlier scheduler, with a median finish gap of 2.74 seconds.

| Output ceiling | 7B cluster solved | 9B cluster solved | 7B cluster checks | 9B cluster checks |
| --- | ---: | ---: | ---: | ---: |
| 128 tokens | 18/24 | 24/24 | 144/168 | 168/168 |
| 256 tokens | 6/24 | 12/24 | 84/168 | 108/168 |
| 512 tokens | 12/24 | 12/24 | 150/168 | 120/168 |

The mixed-suite improvement came from the two shorter budgets. At 512 the 9B profile solved the same number of tasks but passed fewer checks. No correct mixed-suite answer reached 384 generated tokens on either profile.

### Separate long-task workload

The instruction trial compared ten variants locally before the paired tests. It used the four longest mixed tasks and the eight regression and validation tasks. The selected guidance passed 56 of 84 checks with one cut at the 512-token limit. The earlier guidance passed seven checks with eleven cuts. Only the four transfer problems were held back from this comparison. All tasks, limits and scoring criteria stayed fixed throughout the paired tests.

Each side attempted twelve tasks at 512 tokens in each of six runs. Both solved the same three exercises each time, including one of the four transfer tasks. An earlier 7B pair solved none. The 9B improvement applies to exercises with a high token ceiling. None of the 22 Mac or 24 cluster answers actually reaching 384 tokens passed all requirements.

| 9B placement | Correct/min | Solved | Checks | Cut short | Regression checks | Validation checks | Transfer checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M5 only | 1.98 | 18/72 | 276/504 | 16 | 78/168 | 156/168 | 42/168 |
| M5 + RX 580 | 2.68 | 18/72 | 262/504 | 14 | 64/168 | 156/168 | 42/168 |

Correct answers per minute rose by 35.90%. Five of six pairs lost checks on one or more exercises. The median finish gap was 17.47 seconds. The slower side was the Mac when the PC took four tasks and the PC when it took six. Placement, simultaneous decoding and backend can affect the output. Some losses occurred even on Mac-produced answers. A device preference based on raw count of completed responses would miss these differences.

An additional single pair used `--review` on the cluster. It replaced three drafts. Both sides solved 3/12 and passed 45/84 checks, taking 97.03 seconds on the Mac and 73.66 seconds on the cluster. This separate trial does not establish a quality benefit and is excluded from the six pairs.

In the mixed suite the remaining gap is much smaller. At equal solved counts, exceeding 80% in aggregate requires less than 22.44 seconds per batch on average, compared with 24.06 measured. Even subtracting the entire final response gap from each cluster run would imply only +73.16% for this sample. That calculation holds everything else constant and is not a measured speedup.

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

### 9B scheduling and quality pilot

These results come from local inference tests and one OpenCode fallback session. The last completed paired results remain **+67.84% mixed** and **+35.90% long** with the preceding code. The current pilot cannot establish a gain over the M5 alone.

The instruction tests used four simultaneous functions at a time. At 256 tokens both GPUs moved from 2/4 solved to 4/4. Both repeated 4/4 in reverse order. The 512-token set for this pilot combines four public exercises from the mixed suite with the regression and validation groups. It excludes the transfer group. The public exercises informed the instructions, so these results measure fit to that set.

| Native pilot | Solved | Checks | Cut short | Solved among replies ≥384 tokens |
| --- | ---: | ---: | ---: | ---: |
| M5, previous instructions | 4/12 | 56/84 | 1 | 0/2 |
| M5, new instructions | 5/12 | 62/84 | 0 | 1/2 |
| RX 580, new instructions | 4/12 | 56/84 | 0 | 0/1 |

The reverse-order long repeat on the M5 stopped before yielding a complete group. The ordinary runtime settings stayed in place. Across eight short and medium requests, changes to sampling, KV layout, attention, CPU threads and n-gram speculation produced the same answers as the reference on each device. None beat the fastest reference time on that device.

For six simultaneous long tasks, four Linux contexts took 51.55, 50.12 and 62.62 seconds. Six took 48.83, 51.70 and 50.28 seconds with identical answers. Four were faster in both eight-request mixed trials. Six contexts remain experimental. The real scheduler still needs a paired test of its refill choices.

When the Mac lacked cold-start headroom, all 24 OpenCode requests went to the RX 580. The provider had six contexts allocated and the coordinator dispatched at most four requests at a time. The mixed wave solved 5/12 in 72.79 seconds. The separate long wave including transfer solved 1/12 in 185.19 seconds. Both were warm. These waves used different task combinations and concurrency from the instruction pilot.

The repeat with the default provider configuration failed to establish a route during severe LAN delays. A subsequent standalone twelve-task stress test at four contexts triggered an AMD compute timeout during inference. The driver restored the GPU and discarded its VRAM. The six-context phase of that stress test was skipped. The cause remains unresolved. The new provider pause and reduced restart width were added after this incident and tested with simulated worker exits.

Use the JSON fields `at_least_384_tokens` and `by_cluster_placement` for future comparisons. The first includes cut replies in its denominator. The second matches each task to its own Mac control and pools all remote providers. It reports differences in solved tasks and checks, waiting time, prediction errors and which device finished last. Assignment alone cannot establish what caused a regression.

After five minutes a fresh Linux test process loaded all 33 layers on the GPU with two contexts and completed one 16-token smoke request. The test took 8.95 seconds including startup. The kernel recorded no further reset. This checks basic recovery only. Sustained parallel inference on the recovered device remains unverified.
