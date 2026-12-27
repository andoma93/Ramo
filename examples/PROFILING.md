# Profile a local Qwen3 expert cache

Use an Apple silicon Mac, the [local MLX setup](../MODELS.md), a matching Ramo SDK with single-step cached decoding, and a trusted immutable Qwen3-30B-A3B 4-bit checkpoint. Start at the repository root. Set `MLX_PYTHON` to the environment's Python interpreter and `MODEL_DIR` to the checkpoint directory. No peer, model download or extra profiling package is required. The script runs the local backend directly to sample counters in the process doing the work.

```bash
"$MLX_PYTHON" -I -B examples/profile_decode.py --model "$MODEL_DIR" --cpu --gpu \
  --expert-cache-mib 3240 --tokens 32 --prompt 0 --warmups 1 --repetitions 2 \
  --diagnostic > profile.csv
```

This runs three fresh child processes sequentially. Only one model is live at a time. Each process warms the cache with one uninstrumented generation, then measures two generations. All use the same [public prompt](expert_stability.py) and start a fresh KV cache per generation. The profiler checks each generated token sequence by SHA-256, including warm-ups. It stops on a mismatch, early EOS or a memory pressure sample outside the normal range. Nothing is written to standard output until the full schedule succeeds. The CSV omits text, token IDs, route IDs, local paths and captured Metal data.

For individual runs, replace `--diagnostic` with `--mode natural`, `--mode traced` or `--mode sync`. Without a mode, the default is natural. Add `--async-experts` for the optional background reader. Use `--warmups 0` to include first use. A fresh worker does not reset the OS file cache. Keep other GPU work idle. Repeat with the order reversed using separate commands before comparing performance.

## What the rows mean

| CSV field or row | Interpretation |
| --- | --- |
| `kind=phase` | `ttft` spans prompt processing through first emission. `decode` runs from the first to last token. `tail` includes final cleanup. `total` covers the entire generator, excluding model load and tokenization. |
| `kind=interval` | Interval 0 covers TTFT. Subsequent intervals pair by zero-based repetition and emitted-token index. In the combined run, `delta_wall_ns` subtracts the matching natural interval. Positive means slower. |
| `kind=layer` | One aggregate per expert layer and phase in the instrumented modes. `prefill` covers multi-position prompt processing, `first` the final prompt position producing the first token, and `decode` subsequent calls. |
| `wall_ns`, `thread_ns`, `process_ns` | Monotonic elapsed time, owner-thread CPU time and all process threads' CPU time. Process CPU can exceed wall time. Sampling overhead is included. |
| `disk_read_bytes`, `pageins` | Darwin counters attributed to this process over the sampled interval. Read-ahead and file-backed pages can shift activity between intervals. Blank means unavailable. `logical_bytes` instead counts selected records copied from the mappings, even on OS cache hits. |
| `route_ns` | From entry into the cached expert layer through route materialization, host ID handling and draining previous work, up to cache resolution. Waiting here may reflect earlier lazy operations. |
| `gather_ns` | Time inside the mapped weight reader, including any advice calls, copying and page faults. It also covers oversized batches bypassing the cache. Its thread counter follows the reader, including a background thread. |
| `submit_ns` | Time constructing the MLX expert operations via `_run`. MLX may defer their execution. An oversized bypass skips this wrapper. |
| `layer_ns` | Entire cached expert call including cache management, split dispatch and output reordering. These windows overlap with some subcounters. Each `*_thread_ns` gives the CPU consumed by the corresponding executing thread. |
| `indices_eval_ns`, `output_eval_ns` | In sync mode, wall time spent materializing the route and then the expert output. The former is part of `route_ns`. These barriers deliberately alter scheduling. |

Natural mode records process and interval counters without wrapping any layer. Traced mode adds host timers without explicit fences. Sync mode adds two `mx.eval` calls to each cached layer. Measure timer overhead with traced versus natural, and synchronization effects with sync versus traced. The per-layer metrics are nested, and asynchronous reads can overlap computation. Do not sum them into an end-to-end budget. Wall time minus CPU time can include scheduling, page faults and GPU waits. It cannot establish GPU execution time.

## Inspect GPU commands privately

Start with `--expert-cache-mib 32` for a capture. A three-token test with a 512 MiB pool produced a single-step trace with about 182 GiB of logical data. On-disk size varies with the file system and capture format. The profiler estimates eight snapshots of the pool per layer plus 8 GiB of free space before starting a capture. This estimate cannot bound actual disk usage. Use a private test volume with ample space, monitor it, and remove traces when finished. Timing-only mode does not create Metal trace files.

The pinned MLX 0.33.0 Metal interface declares `start_capture(path)` and `stop_capture()`. It does not expose a per-kernel GPU duration counter to this script. With a capture-capable installation, set `PRIVATE_CAPTURE` to a new absolute path ending in `.gputrace` in a private folder outside the repository. A capture can contain weights, activations and other process data. Never publish or attach it to benchmark CSVs.

```bash
"$MLX_PYTHON" -I -B examples/profile_decode.py --model "$MODEL_DIR" --cpu --gpu \
  --expert-cache-mib 32 --tokens 3 --warmups 0 --prompt 0 --capture "$PRIVATE_CAPTURE"
```

The dedicated run sets `MTL_CAPTURE_ENABLED=1` before importing MLX, synchronizes the generation stream, captures the second token only, stops the capture and checks the complete output digest. With `--diagnostic --capture` this runs in an additional child after the timing passes. Open the private trace in Xcode's GPU debugger to inspect command buffers and resources. Capture availability depends on the local MLX build and Apple tools.

For native GPU timing, use Instruments on the same Mac with the Metal System Trace template. Launch the environment's Python executable with the standalone `--mode natural` command arguments, or attach to that worker before the measured repetitions. Compare the GPU command-buffer intervals with the CPU thread timeline, then repeat separately in sync mode. Use Time Profiler or File Activity for CPU stacks and file traffic. Keep recordings private and measure the unrecorded baseline separately.
