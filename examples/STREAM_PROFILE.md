# Per-token streaming profile

Use the [local 4-bit checkpoint and matching MLX builds](../STREAMING.md#reproduce-the-comparison) and [build Native Metal](../STORAGE.md#build-native-metal) first. Run from the repository root, one process at a time. Set `MODEL_DIR` to the trusted checkpoint directory.

```sh
for mode in native probe; do
  ramo-mlx/bin/python -I -B examples/profile_streaming.py --cpu --gpu \
    --model "$MODEL_DIR" --mode "$mode" --tokens 32 > "profile-$mode.csv" || break
done
```

Each process uses three mapped layers, asynchronous reads and adaptive sizing under a 6,000 MiB ceiling. Change those limits with `--mapped-layers` and `--expert-cache-mib`. Each of the 12 different prompts runs once (`changed`, including first use), then immediately again (`warm`). Both passes start with fresh attention state. The same worker keeps the expert pool. The OS file cache is left alone. Check `active_mib` for resizes. This interleaved order differs from the [changing-prompt benchmark](../STREAMING.md#m5-measurements).

Use `--held-out` for the other 12 prompts, or `--tokens 128` on the original set. Add `--prompts 0 3 7 9` to select specific pairs. Output is written only after every reply matches its published 0.20.0 hybrid token digest and length, every streamed miss is accounted for and sampled memory pressure stays normal.

## Reading the CSV

Each row ends at an emitted token. Interval zero (`ttft`) includes prompt processing. For aggregate decode tokens/s, divide the number of `decode` rows by their total `wall_ns` in seconds. Use identical prompt sets and lengths, and keep the two modes separate.

- **Native** times the ordinary reader, including advisory reads, page faults and slot copies. Per-token sampling and reader timing introduce some overhead. Warm replay estimates how much faster a similar selection can be when both the expert pool and source pages have been used recently. It changes both kinds of reuse, so the difference cannot be attributed entirely to storage.
- **Probe** times advisory submission (`advice_ns`), touching one byte per selected source page plus the last byte of each field (`touch_ns`), then the native slot copy (`copy_ns`). Strided reads fault in source pages. They also cost CPU time and can delay hit dispatch. Compare touch wall time with `touch_thread_ns`, the CPU time of the thread doing the work. The difference includes blocking and scheduling. The copy can still fault on destination pages or displaced source pages.
- Probe also evaluates each layer's indices and expert output with explicit MLX barriers. `route_eval_ns` and `output_eval_ns` measure host waits including graph submission and GPU work up to those boundaries. They cover mapped and streamed layers. Other operations, such as final sampling, are outside those timers. Use a Metal trace for GPU kernel durations.
- `disk_read_bytes` and `pageins` cover the process, including mapped layers and other reads. `copied_bytes` measures streamed rows only. A copy can occur without a disk read. `reader_ns` includes the touch and copy timers in probe mode. Reading can overlap other work. Adding the columns or subtracting them from native wall time would count some work twice.

The probe changes execution order. Use it to locate stalls and use the native series for speed comparisons. Neither mode emits prompts, token IDs, model paths or raw weights.

## Optional Metal command buffer timing

Use the same MLX and MLX Metal 0.33.0 wheels and nanobind 3.1.0 environment as Native Metal. The following command builds the observer in a new private directory with the Apple command line tools. The profiler loads native code only when explicitly selected. Choose only the extension you compiled locally from trusted source.

```sh
py=ramo-mlx/bin/python
dest=$(mktemp -d)
lib=$("$py" -I -B -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
inc=$("$py" -I -B -c 'import sysconfig; print(sysconfig.get_path("include"))')
nb="$lib/nanobind"
mlx="$lib/mlx"
xcrun clang++ -std=c++20 -O2 -fvisibility=hidden -fno-strict-aliasing -fblocks \
  -DNDEBUG -DNB_DOMAIN=mlx -bundle -undefined dynamic_lookup \
  -I "$inc" -isystem "$mlx/include" -isystem "$mlx/include/metal_cpp" \
  -I "$nb/include" -I "$nb/ext/robin_map/include" \
  examples/stream_metal.cpp "$nb/src/nb_combined.cpp" -L "$mlx/lib" -lmlx \
  -framework Foundation -framework Metal -o "$dest/ramo_stream_metal.so"
"$py" -I -B examples/profile_streaming.py --cpu --gpu --model "$MODEL_DIR" \
  --mode metal --metal-module "$dest/ramo_stream_metal.so" > profile-metal.csv
```

This mode keeps ordinary native reads and the two evaluation barriers per layer. At each barrier an identity operation on the producer's stream samples a single Metal command buffer. Its completion callback records GPU start and end times. The profiler waits for each sample before continuing. Only interval aggregates are emitted.

- `gpu_route_ns` and `gpu_output_ns` sum durations of distinct timestamp pairs first seen at the indices and output barriers, respectively. Their buffer counts plus `gpu_missing` and `gpu_duplicates` should equal twice the number of layer visits. Already evaluated arrays and unavailable timestamps count as missing. If no timing is available in an interval the run stops.
- `gpu_covered_ns` counts overlapping intervals only once. The metric covers the sampled buffers only. A buffer can include other work and a single graph can span several buffers. Earlier submissions, asynchronous hit work and the final vocabulary projection can be outside the sampled buffers. Even complete marker counts do not establish total GPU utilization or isolated kernel times.
- The host barrier times include callback processing. Do not combine them with GPU times or use this diagnostic mode for production throughput.
