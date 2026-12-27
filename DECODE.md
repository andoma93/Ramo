# Expert cache experiments on Apple M5

Use the full local Qwen3-30B-A3B 4-bit checkpoint and the [matching MLX build](STREAMING.md#reproduce-the-comparison). Keep **Standard MLX** for the original path. These options require the version 0.21.0 SDK in the selected Python environment. The Mac app updates separately. No new peer permissions are required for local inference.

## Dynamic reserve

In **Streamlined Metal** set **Decode reserve** to **Dynamic**. Alternatively use `--dynamic-reserve` or `dynamic_reserve=True`. A fixed reservation remains available as **Fixed** or `--reserve-round`. Choose one policy. Prefill protection is independent.

A full round needs up to eight slots for each streamed layer. If the pool cannot fit a round or the ordinary eviction split already leaves enough room, the dynamic policy does nothing. Otherwise the worker remembers only the last single-position selection per layer. When a complete sweep reloads at least one immediately reselected row per streamed layer on average, older protected rows lose priority. The cache keeps room for a new round without allocating extra slots.

The ordinary split returns after three consecutive rounds averaging at most two misses per streamed layer, on a new prefill, at the end of a request or when the pool is rebuilt. Rows keep their current order. Restoring priority does not undo earlier evictions. The benchmark reports activations, releases, observed rounds, active rounds and immediately repeated loads per reply. The last prompt token counts as a single-position pass.

## Direct views of packed groups

Prepare a trusted [packed file](STREAMING.md#pack-the-original-rows) for this checkpoint. Select it in **Streamlined Metal** and set **Direct groups** to one. The CLI uses `--packed-experts experts.ramopack --direct-groups 1`. The Python options are `packed_experts` and `direct_groups`. Zero retains the copy path. Values from one to eight select that many eight-expert groups starting at expert zero of **each** streamed layer. Selection is fixed across all prompts.

Each group uses 20.25 MiB per streamed layer. Each expert spans 162 pages of 16 KiB, starting after the page-aligned pack header. The worker imports only the selected prefix of each streamed layer as a shared read-only buffer. Nine strided views address the fields of each row. MLX can still create internal temporaries and the OS can fault in file pages. Selected rows do not pass through the Ramo slot loader. Routes that cross the boundary run both parts, then return to the original order before weighting.

Three complete mapped layers plus one group in each of 45 streamed layers consume 972 + 911.25 MiB of the active cache. That leaves 4,116.75 MiB for ordinary slots under a 6,000 MiB ceiling. The minimum budget is 1,916 MiB including 32 MiB for streaming. A full decode reservation requires 2,795 MiB. On a smaller machine choose fewer groups or layers. The bounded views count against the budget even if the OS has reclaimed their pages. The original model and pack remain mapped for ordinary reads.

## Reproduce the comparison

Use one worker at a time. Set `MODEL_DIR` to the trusted checkpoint, [build Native Metal](STORAGE.md#build-native-metal) in the selected environment and follow the [profiling guide](examples/STREAM_PROFILE.md) for per-token measurements.

```sh
measure_policy() {
  ramo-mlx/bin/python -I -B examples/expert_stability.py \
    --cpu --gpu --model "$MODEL_DIR" --policy adaptive_async-6000 \
    --stream-counters --changes --tokens 32 --native-metal --mapped-layers 3 "$@"
}
measure_policy > hybrid.csv
measure_policy --dynamic-reserve > dynamic.csv
measure_policy --packed-experts experts.ramopack > pack.csv
measure_policy --packed-experts experts.ramopack --direct-groups 1 > group.csv
measure_policy --packed-experts experts.ramopack --direct-groups 1 --dynamic-reserve > combined.csv
python3 examples/compare_stability.py hybrid.csv dynamic.csv pack.csv group.csv combined.csv > checked.csv
```

Replace `--changes` with `--held-out` for the other 12 prompts. At `adaptive_async-5120` compare hybrid, dynamic and `--reserve-round` with the original checkpoint. The two sets have distinct inputs. Keep the 128-token runs separate. Stop on memory pressure, mismatched lengths or different token ID digests. The profiler measures immediate replays separately. A warm replay has different file and slot reuse from a change of topic.
