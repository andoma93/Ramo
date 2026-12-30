# Compare correct OpenCode answers per minute

Use the same [public Python tasks](quality_workloads.json), [seven cases per function](quality_cases.py) and [isolated evaluator](QUALITY.md#grading-boundary) for both models. Each measured group creates one parent and four independent text-only child sessions. Time includes queueing and ends at the last answer. Model downloads, verification, starting OpenCode and grading are outside the clock.

| Experiment | Mac only | Mac and PC |
| --- | --- | --- |
| DeepSeek V2 Lite Chat with Q4 experts | Ramo's local worker | Ramo's automatic placement on Metal and Vulkan |
| Qwen2.5 Coder 7B Instruct Q4_K_M | Two local llama.cpp slots | Two slots per machine, two tasks per machine |

Qwen is an **experimental benchmark adapter**. It uses a private worker process on each computer and an existing authenticated connection between them. The app does not download this model or advertise it to peers. DeepSeek uses Ramo's native transport, scheduling and model cache. Compare the cluster against the **same model on the Mac** first. A difference between model totals also reflects the runtime, tokenizer, cache policy and placement.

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

Both workers bind only to loopback with temporary keys. They require full GPU layer offload, two slots, matching server builds and identical workloads. Each warms up on a separate short request. Generation uses greedy decoding, seed 42, prompt reuse disabled and a 1,024-token context per slot. The bridge sends only a request ID, suite, output limit and task index to the worker. Prompts are reconstructed from the public file. Generated code returns to the Mac for grading. No chat history, tools or environment details are forwarded.

The cluster run pairs the shortest and longest inputs by UTF-8 length on one node and the middle two on the other. The reverse order swaps assignments. The local run queues the same four requests across two slots. Each cluster group requires overlapping requests to both nodes. The measurement includes the worker connection. There is no remote fallback. A missing child or disconnected worker invalidates the run.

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
