# Compare correct OpenCode answers per minute

This page documents the earlier, fixed-placement adapter. For normal use or a dynamic comparison through the app, see [Qwen Coder in Ramo](QWEN_CODER.md).

Use the same [public Python tasks](quality_workloads.json), [seven cases per function](quality_cases.py) and [isolated evaluator](QUALITY.md#grading-boundary) for both models. Each measured group creates one parent and four independent text-only child sessions. Time includes queueing and ends at the last answer. Model downloads, verification, starting OpenCode and grading are outside the clock.

| Experiment | Mac only | Mac and PC |
| --- | --- | --- |
| DeepSeek V2 Lite Chat with Q4 experts | Ramo's local worker | Ramo's automatic placement on Metal and Vulkan |
| Qwen2.5 Coder 7B Instruct Q4_K_M | Two or four local llama.cpp slots | Same Mac capacity plus two PC slots, two tasks per machine |

The **experimental Qwen adapter** here uses a private worker process on each computer and an existing authenticated connection between them. It runs independently of the app's Qwen Coder permission. DeepSeek uses Ramo's native transport, scheduling and model cache. Compare the cluster against the **same model on the Mac** first. A difference between model totals also reflects the runtime, tokenizer, cache policy and placement.

## Prepare

Use Python 3.11+, OpenCode 1.18.35 on the Mac and a trusted local Linux Python image for grading. Follow [the evaluator setup](QUALITY.md#run-a-comparison). Use idle machines on power. Keep other inference jobs off both devices during timed groups.

### DeepSeek

Use [the Q4 LAN instructions](QUALITY.md#run-a-comparison). Supply the public build identifier used on both computers. From the repository root, record separate JSON Lines files for each budget. Replace the example port with the bridge port. Follow the prompts on standard error during each run.

```sh
cd integrations/opencode
build=$(git rev-parse --short HEAD)
python3 quality_trials.py --ramo-port 12345 --build "$build" --max-tokens 128 > short.jsonl
python3 quality_trials.py --ramo-port 12345 --build "$build" --max-tokens 256 --cluster-first > medium.jsonl
python3 quality_trials.py --ramo-port 12345 --build "$build" --max-tokens 512 > long.jsonl
python3 quality_trials.py --ramo-port 12345 --build "$build" --workload 256 --max-tokens 512 --cluster-first > extended.jsonl
python3 quality_rates.py short.jsonl medium.jsonl long.jsonl extended.jsonl > deepseek.json
```

The build label is operator supplied. Use the actual build revision if it differs from the checkout. The report checks workload digests, anonymous pair identifiers and consistent build labels. Keep all trials, including those for which the scheduler picked only the Mac.

### Qwen Coder

1. On both machines use matching [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases/tag/b13837) with Metal or Vulkan. Select a GPU capable of holding the full model. Prepare the [official single-file Q4_K_M checkpoint](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/tree/13fb94bfda8c8cf22497dc57b78f391a9acb426a) on each machine. The worker verifies SHA-256 `509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c` before launch.
2. On the PC put [coder_worker.py](coder_worker.py) beside the matching [quality_workloads.json](quality_workloads.json). Use an ordinary account with GPU access. Set up a trusted executable launcher on the Mac that starts this one worker over standard input and output. For example, with a previously verified SSH host alias named `bench-pc`, the following launcher expects the two files, the model and a directory containing llama-server under `~/benchmark` on the PC.

```sh
#!/bin/sh
exec ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes bench-pc \
  'cd benchmark && exec python3 -IBu coder_worker.py --server ./bin/llama-server --model qwen2.5-coder-7b-instruct-q4_k_m.gguf'
```

3. Save that script locally as `start-peer`, make it executable, and run from `integrations/opencode`. Adjust the two Mac file locations. A custom launcher is trusted local code. Review it before use.

```sh
chmod +x ./start-peer
python3 coder_trials.py --server ./bin/llama-server \
  --model ./qwen2.5-coder-7b-instruct-q4_k_m.gguf --peer-worker ./start-peer > qwen.json
```

Both workers bind only to loopback with temporary keys. They require full GPU layer offload, matching server builds and identical workloads. Each warms up on a separate short request. Generation uses greedy decoding, seed 42, prompt reuse disabled and a 1,024-token context per slot. The bridge sends a request ID, suite, output limit, task index and an optional flag for concise prompts. Prompts are reconstructed from the public file. Generated code returns to the Mac for grading. No chat history, tools or environment details are forwarded.

The cluster run pairs the shortest and longest inputs by UTF-8 length on one node and the middle two on the other. The reverse order swaps assignments. Each cluster group requires overlapping requests to both nodes. The measurement includes the worker connection. There is no remote fallback. A missing child or disconnected worker invalidates the run.

Run each variant to its own file. Keep the PC launcher unchanged.

- The default uses two slots on the Mac and queues the other two local requests. This matches the usual DeepSeek control when both local slots are available.
- Add `--local-slots 4` to check a stronger local control. The Mac uses four slots in both modes and the local control must demonstrate four overlapping requests. The cluster still splits the four tasks equally. Always report which control was used.
- Add `--concise` to repeat the optional [DeepSeek prompt variation](QUALITY.md). Both sides receive the same request for compact code and a one-line docstring in the 256 and 512 suites. The 128 suite remains unchanged. This diagnostic is separate from the original comparison.

Each Qwen placement reports milliseconds from group start to bridge arrival (`arrival_ms`), time in the local queue (`wait_ms`), the round trip after admission (`run_ms`) and time from group start to receipt (`end_ms`). The worker measures its own local HTTP request (`worker_ms`). Subtracting that duration from `run_ms` includes transport, serialization and process scheduling. The difference is not a direct measurement of network latency.

### Try a shared queue

For a separate throughput test, run the same command with `--local-slots 4 --queue`. This keeps all twelve original tasks and their token ceilings. Three isolated OpenCode servers each create a parent and four children. They start together, so all three budgets can use the same workers. The Mac gets four slots in both modes. The PC adds two slots in cluster mode.

The timer starts before session creation. The queue collects all twelve requests, starts the largest budgets first and assigns waiting jobs to the next slot that finishes. The four largest-budget tasks split equally across the two devices in cluster mode. Assignment reverses for the second order. The clock stops at the last OpenCode response. The report counts elapsed time once for the whole queue and checks that all requested slots were active at the same time.

The queue has a separate `both_orders_over_target` result. It requires more than 40% higher throughput in each order and overall, with no task-level regression. It describes a backlog of independent tasks. It cannot establish a speedup for a single four-child session or at every budget separately.

## Read the two reports

- `rows` contains one comparison per order and budget. `summary.standard` pools the 128, 256 and 512 budgets. `summary.extended` keeps the original 256 tasks under a 512-token ceiling separate. `overall` is an additional total for that build only.
- Divide the total number solved by total minutes. A solved answer finishes normally, passes all seven cases and meets the requested code and documentation format. Truncations score zero. Token budgets are ceilings. Check the actual output lengths before making claims about long answers.
- `gain_percent` is 100 × (cluster rate / Mac rate − 1). A zero Mac rate produces a null percentage and a signed absolute difference. At equal quality, a rate gain above 40% requires elapsed time below 5/7 of local time. The older [elapsed-time metric](QUALITY.md#read-the-result) measures something different.
- `qualifies` also requires verified inputs, matched local capacity, useful work on both machines and no loss of solved tasks, passed case count, completion or required formatting on **any** task. Answers can differ in wording and length. A case count alone cannot show whether exactly the same individual cases passed.
- `stable_over_40_percent` requires a strict win in every paired comparison in both orders and in the pooled rate. The top-level flag requires both standard and extended groups. Missing orders and zero denominators cannot qualify. Two orders test repeatability on this workload. They do not establish a general performance guarantee.

## Physical DeepSeek control

A new run on an M5 with 24 GiB and a Debian PC with a Radeon RX 580 (8 GiB) repeated the original short tasks using the revised Q4 scheduler. The same agents served both orders. The Mac had two eligible slots and used both in each group. All eight paired texts matched, with 424 output tokens per side and no truncations. Each group solved `compact`, `rotate` and `chunks`. The `tags` answer imported a module outside the evaluator's allowed subset.

| First | Mac seconds | Cluster seconds | Solved per side | PC replies | Rate gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mac | 70.495 | 51.376 | 3/4 | 1 | +37.21% |
| Cluster | 56.534 | 56.876 | 3/4 | 0 | −0.60% |

Pooling both orders gives **2.834 to 3.326 solved tasks per minute (+17.35%)**. The first control included a local calibration. In the reverse order the scheduler kept all tasks on the Mac. The rate gain includes these effects. Neither order cleared 40%. Each answer used 39–65 tokens, so this run measures short functions only.

For context, rescoring the [earlier three-budget experiment](LAN_BENCHMARK.md#resident-q4-experts-and-quality-checks) gives **0.294 to 0.266 solved tasks per minute (−9.43%)** with 6/24 tasks solved on each side. At 256 and 512 tokens both sides solved zero tasks, so neither budget has a defined relative gain. The [extended trial](LAN_BENCHMARK.md#full-responses-to-the-original-256-token-tasks) eliminated truncation but still solved zero. These builds and workloads remain separate. The Qwen adapter's simulated replies are excluded from all measured rates.

## Matched OpenCode results on an M5 and a Radeon RX 580

These physical runs used OpenCode 1.18.35, a 24 GiB Apple M5, and an 8 GiB RX 580 in a 16 GiB Debian PC. Each setup answered the twelve original tasks twice, reversing which mode ran first. All 24 timed answers per setup count toward throughput. The same seven cases per task apply to both models. Each cluster row compares against the same model on the Mac at the indicated capacity.

| Model and Mac capacity | M5 solved/min | Cluster solved/min | Rate change | Solved per side | Cases passed per side | Truncated per side | PC replies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen Coder, four slots | 5.266 | 5.940 | +12.79% | 8/24 | 96/168 | 4/24 | 12/24 |
| Qwen Coder, two slots | 3.425 | 6.491 | +89.51% | 8/24 | 96/168 | 4/24 | 12/24 |
| DeepSeek, automatic | 0.297 | 0.348 | +16.86% | 6/24 | 50/168 | 14/24 | 4/24 |

**The four-slot control matters.** A separate diagnostic first measured a complete round of four simultaneous local requests per budget in 43.84 seconds. The second round took 43.67 seconds. The matched four-slot trial above then took 91.148 seconds locally and 80.810 seconds distributed, versus 140.131 and 73.944 seconds with two slots. The large improvement relative to the two-slot control includes queueing on the Mac. The two cluster trials gave the Mac different slot capacities, each with two tasks assigned locally and two on the PC.

| Original output ceiling | Qwen, four slots | Qwen, two slots | DeepSeek |
| --- | ---: | ---: | ---: |
| 128 tokens | +13.89% | +31.85% | +24.60% |
| 256 tokens | −7.23% | +92.28% | Undefined |
| 512 tokens | Undefined | Undefined | Undefined |

At 256 tokens Qwen with two slots gained 97.71% and 87.36% in the two orders. With four slots the two gains were +33.89% and −29.87%. In the slower distributed group the last local request took 18.99 seconds. The PC completed its last job in 9.40 seconds plus about 11 ms of dispatch and communication overhead. The same local delay appeared in the extended trial. The measurement locates the delay in the local worker. Its underlying cause remains open.

No configuration met the target across all budgets. Neither model solved a 512-token task on either path. Qwen solved one 256-token task in each order and DeepSeek solved none. Both models solved three of the four short tasks in each order. The four-slot Qwen trial matched 20/24 answer texts across modes, the two-slot trial 24/24 and DeepSeek 22/24. Within each trial there were no task-level regressions under the grading rules.

DeepSeek ran over Ramo's native transport while the PC was downloading Qwen. The scheduler kept two of the six cluster groups entirely local, and the initial slot eligibility differed for the first short pair. The Mac later slept during the extra 256-task experiment at a 512-token ceiling. That interrupted group was discarded and all four extra groups ran again in a separate session. The standard results above exclude those extra groups. Qwen ran after the download on verified copies of the same checkpoint using llama.cpp b13837. The Mac's power source changed between experiments. Compare gains within each paired run. Hardware load, runtimes, tokenizers and scheduling differ between models.

### Concise prompts

The optional concise variation removed all four Qwen truncations per setup, but only 6/24 tasks were solved instead of 8/24. With four Mac slots throughput rose from 5.421 to 6.753 solved tasks per minute (+24.56%). With two Mac slots it rose from 4.466 to 7.239 (+62.10%). The variation passed 98/168 cases in each setup. These partial successes did not recover the two lost task completions. Keep the original prompts as the baseline.

### Shared queue across three sessions

The [shared queue](#try-a-shared-queue) was tested with Qwen Coder on the same twelve tasks. Each row repeats those tasks once per side, keeping the original prompts and output limits. All six pairs reached four simultaneous requests on the Mac alone and six on the cluster. The Mac used four slots in both modes. Model loading and warmup were excluded.

| Cycle | First | Mac seconds | Cluster seconds | PC replies | Matching texts | Rate gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Mac | 38.893 | 25.377 | 6 | 12/12 | +53.26% |
| 1 | Cluster | 40.619 | 28.206 | 5 | 12/12 | +44.01% |
| 2 | Mac | 39.695 | 24.060 | 6 | 12/12 | +64.98% |
| 2 | Cluster | 39.336 | 27.701 | 5 | 11/12 | +42.00% |
| 3 | Mac | 38.735 | 24.114 | 6 | 11/12 | +60.63% |
| 3 | Cluster | 38.780 | 26.396 | 5 | 12/12 | +46.92% |

**The cluster solved 9.239 tasks per minute versus 6.100 on the Mac (+51.46%).** Each side solved four tasks per row and 24/72 overall, passing 288/504 cases with 12 truncated replies. The pooled times were 236.058 seconds on the Mac and 155.854 on the cluster. The PC completed 33 of the 72 cluster replies. The two text differences produced no task-level regression under the evaluator.

All six pairs exceeded 40% for this backlog. Running the sessions together lets the next job start while a slower group is still finishing. The result covers twelve distinct tasks repeated in both orders over three cycles. It does not establish a gain for one interactive request or for each output limit. DeepSeek used the standard four-child protocol only. The queue is an experimental benchmark option and leaves the app's model selection and scheduling unchanged.
