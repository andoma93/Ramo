# Ramo Agents · source preview

Give each worker an independent text task. A worker runs the entire model with its own conversation and attention cache. Ramo can use multiple computers at once and run two independent tasks on an Apple silicon Mac or a compatible Linux Vulkan provider. You do not need to choose a worker count.

**Check what you share.** A remote worker receives token IDs over authenticated TLS and can reconstruct the prompt. Team mode includes conversation history. The file option includes the selected file's contents. Use only material every eligible cluster member may read. Neither mode grants the model shell access, repository access or permission to edit files.

## Set up

1. Use [a Mac build](../../GUIDE.md#build-on-a-mac) from this source and follow the [OpenCode connection steps](README.md#connect). Ramo 0.39.0 lacks these agent features. While OpenCode access is enabled, other local programs can submit tasks.
2. Enable and prepare DeepSeek V2 Lite Chat BF16 or Qwen3 30B A3B Instruct 8-bit on the requesting Mac. Each worker needs its own verified copy of the model it runs. [Linux AMD workers](../../linux-vulkan/README.md#independent-agent-tasks) support DeepSeek only.
3. For remote work, select a [named cluster](../../RESOURCES.md#create-a-cluster) with mutually trusted members running agent-capable builds. Without an active group, work stays on the Mac.

## How Ramo chooses

When Ramo can immediately run two tasks locally, it fills those slots before trying an unfamiliar peer. With three or more tasks, the scheduler starts the longer tasks first and offers the shortest overflow tasks to the available slots on the unmeasured peer. This avoids using a short two-task request just to time a slower computer. The first overflow can still take longer than expected. A Mac can also run two tasks with the same model when memory pressure is normal, Metal reports enough capacity and the available memory budget covers both workers. The Mac keeps at least 2 GiB or one eighth of physical memory for the host, whichever is larger. It applies the selected risk level to the remaining headroom. Each helper has a 2 GiB limit. GPU and system memory on Apple silicon share that budget.

Two tasks sent to the same Mac must come from the same batch. They share one temporary 4 GiB reservation and return together. A peer that only supports individual agents uses one 2 GiB reservation at a time. If a pair cannot start, Ramo can retry with one worker before sending the prompts.

A compatible Linux Vulkan worker runs up to two independent DeepSeek sequences in a single process with a shared GPU weight cache and a 2 GiB host reservation. Each sequence keeps separate attention state. When one finishes, the next request can use that slot while the other continues. Only jobs from the same local bridge, cluster, trusted peer and model profile may share this grant. A disconnected child cannot cancel its sibling. No task is resubmitted after its first token has been sent.

The queue keeps separate timings for solo and overlapping tasks per computer and model. It counts a parallel sample only when the overlap covers at least half the run and lasts at least a millisecond. After two parallel samples, Ramo can use one queued task to measure solo performance if needed, at most once in 15 minutes. This uses the original request once. If a task in parallel is predicted to take at least 1.8 times as long as a solo task, Ramo chooses one slot. Measurements expire after 15 minutes. These are scheduling heuristics. Measure elapsed time for the whole batch to judge any speedup.

For a batch on a two-slot Mac and either a much slower single-slot peer or a two-slot Vulkan peer, Ramo estimates when the **last answer** will arrive. It uses recent measurements of setup, input processing and generation for each worker. With an empty queue, one model and enough samples, it checks up to 256 assignments for eight tasks. A split needs a predicted saving of at least 5% over running the batch on the Mac. A short job can go to the peer while the Mac works through longer ones. Live capacity and trust checks still apply. If the peer has no recent measurements, the order is a preference and does not reserve a device.

Ramo does not assume every local answer will use the whole output budget. For a measured split it can use the average of up to eight recent local reply lengths for that model and token limit. At least four successful observations within 15 minutes are required. The estimate includes a possible stop token. Ramo also estimates reply lengths separately on a two-slot Vulkan peer. The single-slot peer keeps the full estimate so a long reply is less likely to delay the whole group. This affects placement only. Ramo never cuts off a reply to meet a timing estimate.

The Vulkan provider measures requested bytes and time spent waiting for weights. Ramo estimates how many bytes the next prompt and reply will need and prices them at the latest observed rate. It adds the part of execution that did not involve waiting for reads. The estimate falls back to elapsed time when measurements are missing or inconsistent. Separate measurements cover prompt processing, generation, solo execution and parallel execution.

The regular queue can also wait for either of two occupied refillable slots if it predicts at least a 15% saving over using an idle worker. It allows up to two such waiters and includes a timing margin capped at one second. Missing measurements, expired samples and changes in eligibility return the decision to live scheduling.

## Keeping models ready

After a successful task, Ramo can keep weights in memory for up to 60 seconds. This works for individual workers, paired Mac workers and local generation stages. The remote part of a split generation still starts fresh. Ramo releases idle workers sooner when memory runs low, permissions change or another workload needs the space. The full model need not fit in RAM.

Ramo measures how much memory the matching local workers or generation stages already occupy. It reserves room for the rest and requires at least 2 GiB free above the host reserve. This adjustment never increases the memory offered to another computer.

See the [physical two-computer benchmark](LAN_BENCHMARK.md) to compare a Mac alone with a Mac and a Vulkan PC. The Mac tests below use one physical computer.

Each task starts with an empty attention cache. Each grant has its own reservation. Both computers check access throughout the grant, including when a new task joins. Another computer cannot inherit your worker. Ramo checks the model files again before reuse. The local batch API sets `reused: true` when a task actually reused a local worker. The command-line client shows **Warm model** for those results. Remote workers keep this information private.

## Run independent OpenCode subagents

For a single command, install OpenCode 1.18.35 and Python 3.9 or later, then follow the setup above. From the repository root, try the [parallel client](parallel.py).

```sh
python3 integrations/opencode/parallel.py --isolated \
  "Python: replace list(set(xs)) to preserve order. One expression only." \
  "Write one pytest assertion checking that abs(-3) is 3. Only code." \
  "Python: name the exception raised by int('abc')."
```

This starts a private OpenCode server on loopback with temporary settings and session storage. It only configures the Ramo provider. The client creates one parent session and sends each question to a separate `ramo-worker` child session concurrently. The parent groups the results without making an extra model call. The launcher stops the temporary server and removes its session storage on normal exit. Command arguments may appear in shell history. Keep private data out of the examples.

To keep the sessions, start your own local OpenCode server with the [dedicated profile](opencode.json) and use `--port` with that server's port instead of `--isolated`. The client checks the local profile, parent and child IDs, agent, model, permissions and token counts. It returns answers in argument order. The total time includes profile checks, creating the parent and children, generation and collecting the replies. It excludes starting the server. Check `finish` for `length` before using an answer. The default worker profile allows up to 64 output tokens per child. Use `--isolated --max-tokens 24` for a shorter budget or [the Q4 profile](#longer-answers-with-q4) for up to 512.

The client uses DeepSeek. The two `worker-` model aliases in the profile also accept text-only chat requests with a fixed first system message, `Answer briefly.`. These aliases omit OpenCode 1.18.35's automatically appended model, directory, platform and date block before tokenization. A different system format or extra system instructions fail closed. Ramo preserves all user and assistant messages, including any paths or code you type. The ordinary and team profiles keep their original system prompts.

Ramo groups at most eight requests for the same model and cluster arriving within 100 milliseconds for scheduling. Each keeps its own permission checks, conversation, cancellation and result. A reply is released as soon as its own worker finishes. Other children may still be running. This mode handles questions and code snippets without shell access, file edits or automatic tool calls.

See [the LAN test](LAN_BENCHMARK.md#compare-real-opencode-sessions) for a reproducible comparison.

### Try compressed DeepSeek experts

Keep the default BF16 profile for original-precision inference. The optional mixed profile lets a Linux provider read and upload compressed routed experts. The Mac still uses BF16. Results may differ, including answer length. The cluster can choose the Mac alone.

1. Prepare the [Q4 file on Linux](../../linux-vulkan/README.md#optional-q4-routed-experts) using the existing checkpoint. The original weights stay in place.
2. Start the matching Ramo build on each computer. Wait for the provider to verify the additional 8.38 GiB file.
3. On the Mac, run an isolated session from the repository root.

```sh
python3 integrations/opencode/parallel.py --isolated --mixed-q4 --max-tokens 24 \
  "What does len([]) return?" "Name a Python mapping type." \
  "SQL expression for the largest price?" "Name two Python numeric types."
```

This changes the model for those child sessions only. To inspect placement directly, use `agents.py --model deepseek-v2-lite-chat-mixed-q4 --json` with the same prompts. In the batch response, `routed_q4` is true only on an actual compressed run. `weight_read_bytes` is the task's share of logical weight requests, including OS cache hits. `weight_wait_ms` is elapsed time blocked on those reads. Two jobs may wait on the same read. Do not add their wait times. Optional counters can be absent or zero.

### Longer answers with Q4

Use `--isolated --q4` to run a task with the same compressed DeepSeek routed experts on each eligible worker. Each worker needs the verified base checkpoint and the [8.38 GiB Q4 file](../../linux-vulkan/README.md#optional-q4-routed-experts). Ramo can place all tasks on one machine. If no Q4 worker is eligible, the request fails. The temporary profile leaves your usual OpenCode settings unchanged.

On the Mac, set `RAMO_TEST_DEEPSEEK` to the directory containing the DeepSeek model shards. Use Python 3.13 and the build tools from [the Mac setup](../../GUIDE.md#build-on-a-mac). The following creates an additional private file while preserving the original checkpoint. Skip conversion if you already have the verified file.

```sh
export RAMO_DEEPSEEK_Q4_DIR="$HOME/.ramo-deepseek-q4"
sh macOS/pack-q4.sh dist
python3.13 -IB linux-vulkan/verify-agent.py --checkpoint "$RAMO_TEST_DEEPSEEK" \
  --pack-q4 dist/ramo-pack-q4
```

Set `RAMO_DEEPSEEK_Q4_DIR` in the environment of the Ramo process on each computer before startup. Ramo checks the approved local files in the background. The Vulkan worker uses idle time between requests to prepare weights for the first four layers. It does not predict the contents of a prompt or fetch a model. Each new task starts with empty attention history.

When the Mac has one slot or has already measured its two-slot throughput, Ramo sends one overflow job to a new two-slot Linux worker first. Once both machines have timings, it estimates how long the group will take. A slow peer can stay idle. If the Mac loses its second slot, Ramo keeps the jobs that would also have stayed local with a single slot. Timings expire after 15 minutes. When a long batch loses its initial plan and the Mac remains eligible, the live queue allows just one job on a peer whose two-stream throughput is unknown. A measured peer can still take two. Each job still needs live capacity and trust.

For OpenCode Q4 jobs with a budget of at least 128 tokens, an idle Mac can help finish a slow peer task. After at least eight peer tokens, Ramo compares the observed time remaining with the cost of starting the whole request locally. It needs recent Mac measurements and at least 20% predicted savings. Only one local copy can run. A new task or retry takes priority. The copy needs the same verified model, live permission and available memory. No extra peer receives the prompt.

Ramo accepts the local answer only if it ends naturally, extends the peer response and matches every token ID already received. The local copy stops at the first discrepancy with the prefix recorded at startup. Ramo checks the entire current prefix again before delivery. The unseen continuation can still differ. The peer wins ties. A connection error never triggers replay. On cancellation or loss of trust the copy stops too. For a timed check with executable examples, see the [quality benchmark](QUALITY.md).

The parallel client uses a temporary OpenCode profile. See [the long workload comparison](LAN_BENCHMARK.md#compare-longer-q4-replies) to use temporary Ramo agents as well.

| Parallel client option | Mac | Linux worker | Reply tokens per child |
| --- | --- | --- | --- |
| Default | BF16 | BF16 | 1–64, default 64 |
| `--mixed-q4` | BF16 | Q4 experts | 1–64, default 64 |
| `--q4` | Q4 experts | Q4 experts | 1–512, default 128 |

```sh
python3 integrations/opencode/parallel.py --isolated --q4 --max-tokens 256 \
  "Implement a Python function to merge closed intervals. Add three tests." \
  "Implement a Python function to find gaps in a sequence. Add three tests."
```

The `worker-deepseek-v2-lite-chat-q4` profile uses the fixed instruction `Complete the task in full.` and a 1,024-token context. The input limit stays at 448 formatted tokens. The reply limit is a ceiling. Check each child's `completion_tokens` and `finish`. A `length` finish can leave code incomplete. Review generated code before use. The provider timeout for this profile is 30 minutes.

The direct client accepts `agents.py --q4 --max-tokens 256 --json` with the same prompts. That command sends a batch directly to Ramo and checks `routed_q4` on every result. Use `parallel.py` to measure the full OpenCode session.

## Ask for one combined answer

Run this from the repository root with the [preview profile](opencode.json).

```sh
profile="$PWD/integrations/opencode/opencode.json"
(
  cd "$(mktemp -d)" || exit 1
  OPENCODE_CONFIG="$profile" opencode run --agent ramo-team \
    --model ramo/team-deepseek-v2-lite-chat-bf16 "When should a cache evict an entry?"
)
```

For Qwen use `ramo/team-qwen3-30b-a3b-instruct-2507-8bit`. One reviewer proposes an answer and another checks for pitfalls. Each gets up to 32 reply tokens. The requesting Mac combines the two suggestions locally, so it needs enough memory for local inference. Leave room in the 448-token input limit for role instructions, both suggestions and the original conversation. Ramo preserves the conversation and can shorten the suggestions to fit. OpenCode receives only the final answer, up to 64 tokens.

## Get separate answers

The optional [Python client](agents.py) talks directly to Ramo. Run from the repository root with Python 3 and the OpenCode connection enabled.

```sh
python3 integrations/opencode/agents.py --json --max-tokens 24 \
  "Describe cache eviction." "Suggest a test for an empty cache."
```

For separate risk and test reviews, use `--review`. To include a small file you have checked, use `--review --share-file src/cache.py` with your own relative path. The client appends the file to both prompts. It refuses hidden paths, links, unsupported file types and some sensitive patterns. It cannot detect every secret.

## Batch API

Send JSON to `POST http://127.0.0.1:19427/v1/agents` from a local non-browser client. Use base model IDs without `ramo/` or `team-`.

```json
{
  "tasks": [
    {"id": "test", "model": "deepseek-v2-lite-chat-bf16", "prompt": "Suggest one cache test.", "max_tokens": 24}
  ]
}
```

- Send 1–8 tasks with unique IDs matching `[A-Za-z0-9_-]{1,32}`. Each prompt must fit both 4096 UTF-8 bytes and 448 formatted tokens. Set `max_tokens` to 1–512 for `deepseek-v2-lite-chat-q4` or 1–64 for the other models. The request body limit is 64 KiB.
- The response contains `results` in input order. Each result includes `id`, `model`, `worker`, `text`, `prompt_tokens`, `completion_tokens`, `wait_ms`, `run_ms` and `attempts`. The `slots` field gives the selected limit on the final attempt. The `parallel` flag records actual overlap with another task on that same computer. Two different computers working at once can both report `false`. A solo measurement includes `calibration: true`.
- Up to 16 outstanding tasks share the queue. Ramo may join or wait for a busy computer when recent measurements predict at least a 15% saving over an idle alternative, including any wait. A setup failure can move a task to another eligible worker. Once the prompt starts, Ramo does not replay it. A failed task cancels the batch without returning partial results.
- For HTTP 400, check input sizes and IDs. For 429, let the queue drain. For 503, check model readiness, active sharing sessions and memory. For 422, check access and cluster membership before resubmitting.

## Reproduce the Mac comparison

Build the app from this checkout first. Set `RAMO_TEST_CLUSTER_ROOT` to the private parent directory of an already verified model. The following tests use temporary identities, a local TLS connection and the same weights on one Apple silicon Mac. They leave the installed app and its pairings alone.

```sh
export RAMO_TEST_EXPERT="$PWD/dist/Ramo.app/Contents/Helpers/RamoExpert.app/Contents/MacOS/ramo-expert"
export RAMO_TEST_LARGE_ID=deepseek-v2-lite-chat-bf16
(
  cd agent || exit 1
  RAMO_TEST_AGENT_WARM=1 go test -count=1 -timeout 15m -v -run '^Test(AgentsOfflineWarm(Provider|Pair)?|LargeOfflineWarm(Split)?)$' . || exit 1
  export RAMO_TEST_AGENT_ADAPTIVE=1
  for order in first 1
  do
    RAMO_TEST_AGENT_SERIAL="$order" go test -count=1 -timeout 12m -v -run '^TestAgentsOfflineAdaptive$' . || exit 1
  done
  go test -count=1 -timeout 12m -v -run '^TestAgentsOffline(Pair|DualProvider|PeerQueue|CapacityDrop)$' .
)
```

The two orders compare consecutive requests with one automatic batch on the same Mac. The benchmark waits up to 15 seconds for sufficient headroom before starting the automatic batch. Timing starts at HTTP dispatch after initial checkpoint verification. The test checks answer equality, overlap and which worker answered each task. The next tests cover separate identities, a single peer taking both tasks, a third queued task and a peer whose limit drops after discovery. Run with enough free memory for two workers. All workers share the same GPU and disk. These numbers cannot predict performance on a separate Linux GPU or the speed of a single response.

To test a combined answer with the real OpenCode CLI, use the same environment. OpenCode sends its system message to both reviewers, and the final synthesis processes the conversation again. Measure this separately from independent tasks.

```sh
(
  cd agent || exit 1
  RAMO_TEST_OPENCODE="$(command -v opencode)" RAMO_TEST_AGENT_REVIEW=1 \
    go test -count=1 -timeout 12m -v -run '^TestAgentsOfflineReview$' .
)
```
