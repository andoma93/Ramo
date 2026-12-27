# Local Qwen3 decode stability on an M5

**Start with a shared pool of 5,184 MiB if memory allows.** For the most consistent immediate repeats on this 24 GiB M5, 6,000 MiB worked best. Use ordinary synchronous loading initially. Keep one worker open to reuse weights. The Mac sheet runs each request in a new process. It cannot reproduce the warm numbers across separate clicks.

On two separate 21-request runs at 6,000 MiB, the aggregate decode rate reached **28.61 and 28.69 tokens/s**. The slowest reply was 18.09. Of 1,302 measured intervals, 394 took longer than 35.71 ms. Including prompt processing and final synchronization, the 1,344 output tokens took 67.83 seconds in total, or **19.82 tokens/s**. Model load and tokenization are excluded.

To try this on your own Mac, [install the MLX backend](MODELS.md#set-up-one-backend), set `MODEL_DIR` to the local checkpoint and run the following command. Enter `The capital of Italy is` when prompted. Watch memory pressure and reduce the budget if needed.

```sh
ramo-mlx/bin/python -m ramo generate --backend mlx --model "$MODEL_DIR" \
  --cpu --gpu --stream-experts --expert-cache-mib 6000 \
  --max-tokens 32 --repetitions 4
```

For different prompts, [serve one model on loopback](sdk/API.md#start-locally) with `--expert-cache-mib 6000` in place of `--resident-layers 10`. Stop the worker to release the pool. Reusing the worker saves expert reads. The attention cache is reset every time.

## What changed

The worker now groups file read hints for missing rows on supported Apple silicon Macs. It also binds the shared expert tables once, reduces routing conversions and skips a lookahead pass that would compute beyond the output limit. The regular mapped path remains available if the kernel declines the hints. The asynchronous option separately splits mixed batches into resident and missing rows.

At 3,240 MiB, changing the short prompt required a median 1,441 MiB of process reads during decode in 0.14.0 and 1,379 MiB in 0.15.0. Time gathering rows fell from 4,021 to 680 ms. Median generation time fell from 9.88 to 1.94 seconds, including the first token. The median of each reply's p95 token gap fell from 388 to 81 ms. Similar read volumes can have very different costs.

We also ran 0.15.0 with just the hints disabled (`plain-3240`). On the eight other short requests, median decode was 7.14 tokens/s without hints and 20.62 with them. Both runs had the same expert hit and miss counts. Median gather time fell from 3,149 to 680 ms even though the hinted run recorded more bytes read. On immediate repeats, the unhinted run was slightly faster at 32.21 versus 30.86. These single runs include variation from file residency and background activity.

With 6,000 MiB in 0.15.0, the aggregate cache hit rate was 95.0% on immediate repeats and 84.9% on other short requests. Those figures count unique expert requests per layer call and include prefill. During decode, median reads were zero on repeats and 1,428 MiB otherwise. The corresponding gather times were 43 and 521 ms. Even with zero disk reads, a missing expert still needs copying from file-backed memory. At 2,048 MiB, eight of 12 repeats recorded zero process reads but even the fastest reached only 27.90 tokens/s.

## Budget sweep

Each column gives the median decode rate in tokens/s. Counts in parentheses show replies at or above 28. The other short group includes the first request, switches, returns, code and prose. The last column uses a 512-token input. All replies in this table contain 32 output tokens.

| SDK | Pool (MiB) | Loading | Immediate repeat | Other short | 512 input |
| --- | ---: | --- | ---: | ---: | ---: |
| 0.14.0 | 3,240 | Sync | 30.70 (10/12) | 5.93 (0/8) | 5.05 |
| 0.15.0 | 3,240 | Sync without hints | 32.21 (11/12) | 7.14 (0/8) | 5.78 |
| 0.15.0 | 2,048 | Sync | 25.90 (0/12) | 18.86 (0/8) | 14.33 |
| 0.15.0 | 3,240 | Sync | 30.86 (10/12) | 20.62 (0/8) | 19.24 |
| 0.15.0 | 3,240 | Async | 31.24 (10/12) | 21.59 (0/8) | 18.64 |
| 0.15.0 | 5,184 | Sync | 35.53 (24/24) | 22.21 (1/16) | 20.10 |
| 0.15.0 | 6,000 | Sync | 37.25 (24/24) | 23.06 (2/16) | 20.06 |

At 5,184 MiB, the slowest repeat reached 28.55 tokens/s. At 6,000 MiB, it reached 34.01. The median p95 gap was 29.52 ms for repeats, 67.60 ms for other short requests and 87.22 ms after the longer prefill at 6,000 MiB. On that longer input, median time to first token was 4.38 seconds and total generation took 5.93 seconds.

At equal expert weight capacity, ten fixed banks in 0.14.0 reached 17.69 tokens/s on immediate repeats and 8.76 on the seven matching other short requests. The synchronous 3,240 MiB pool in 0.15.0 reached 30.86 and 20.13 on the same steps. One narrative output differed with fixed banks. The raw row is marked `comparable=0`. We omitted that step from both sides of this comparison.

We reproduced that difference with the same greedy loop for both paths and a fresh worker for each. The first different prefill layer output was at layer 18 (zero based), with maximum absolute difference 0.0078125. At output token seven the fixed path had two logits tied at 20.5. The pool had 20.875 and 20.5. Sorting the IDs before slot assignment preserved the pool's output. These observations locate the divergence but do not identify a specific Metal kernel as its cause.

## Longer replies

Two [separate runs](examples/results/expert-stability-128-m5.csv) used `--tokens 128 --repeats 1 --long-tokens 0` with `--policy sync-6000` and `--policy async-6000`. All 11 pairs reached 128 tokens and matched token for token. Asynchronous loading increased aggregate decode by 4% in this trial. Only five replies reached 28 tokens/s with it enabled.

| Loading | Aggregate decode | Median decode | Min–max | At least 28 | Gaps over 35.71 ms | Including first token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sync | 27.14 | 26.51 | 21.06–37.00 | 4/11 | 542/1,397 | 24.06 |
| Async | 28.23 | 27.72 | 22.58–37.27 | 5/11 | 454/1,397 | 25.07 |

The three synchronous immediate repeats recorded 48, 3,894 and 5,112 MiB of reads during decode. Generated continuations touch different expert sets. A repeated prompt can still require several GiB of reads when its continuation exceeds the available cache. The short-reply results do not establish a sustained floor.

## Reproduce the measurements

See the [benchmark commands](MODELS.md#measure-decode-stability) and [per-request data](examples/results/expert-stability-m5.csv). One Apple M5 with 24 GiB of unified memory ran macOS 27.0, MLX 0.33.0 and MLX-LM 0.32.2. The checkpoint was [Qwen3-30B-A3B 4-bit](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit/tree/d388dead1515f5e085ef7a0431dd8fadf0886c57). No peers participated.

Each policy starts a fresh worker. The three short prompts each run five times consecutively. All three return once after a change of topic. New code, prose and a longer observatory passage follow. Each call recomputes the prompt and uses greedy decoding. Aggregate decode divides total token intervals by total time between first and last tokens. Each interval includes a small amount of profiling overhead. In the older worker, lookahead shifts some work before the first timestamp. Check total time alongside decode rate.

The 32-token data contains 210 replies in execution order across ten runs. The 0.14.0 shared cache is the token ID reference. Every cached run matched all six prompts. Only the single fixed-bank row described above differed. The two higher budgets were rerun in reverse order. The 128-token synchronous trial ran before the unhinted control and the asynchronous trial after it. The single run per mode at this length is insufficient to establish a consistent 4% advantage.

Runs were sequential on a working Mac. The OS file cache was left intact. A fresh worker can still benefit from earlier reads. The device was monitored once a second during the trial. A separate 8,192 MiB pilot was halted after ten consecutive warning samples. We skipped a fully resident run on this machine. A pool budget covers expert weights alone. The maximum process footprint sampled after requests at 6,000 MiB was 7.03 GiB. System memory pressure, other apps and checkpoint layout affect the safe budget.

The [native layer experiment](backends/inferrax/README.md#compare-packed-gate-and-up-projections) runs separately. Packing the selected gate and up projections helped most when the entire expert set stayed the same. In a separate trace only 9 of 4,320 consecutive transitions preserved all eight experts. The throughput measurements above use the MLX worker.
