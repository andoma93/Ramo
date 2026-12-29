# Does a second computer help?

**A faster first token can still mean a longer wait for the full answer.** In a short DeepSeek experiment, a warm Radeon RX 580 helped with prompt processing. The M5 alone finished eight tokens sooner on average. This is why Ramo estimates the time for the whole answer and keeps a local option.

[24 individual runs](examples/results/deepseek-v2-lite-039.csv) · [Routing policy](CLUSTER_MODELS.md#automatic-routing) · [Physical validation](VALIDATION.md)

## DeepSeek V2 Lite Chat BF16

The two trials below used the same [three public inputs](macOS/Tests/VulkanReference.py), with 8, 29 and 24 input tokens. Each plan ran twice per input in opposite orders, with a fresh attention cache and eight greedy output tokens. Each plan matched all **48 of 48** reference token IDs. These short checks measure execution time. They say little about long replies or answer quality.

### Where to split on one Mac

Both workers ran on **one 24 GiB M5** with Metal. The two configurations used the same local weights and overlapped processing of known prompt positions. Moving the boundary changes which worker can start the next prompt position first.

| Local layers per worker | Mean first token | Mean time for 8 tokens | Decode |
| --- | ---: | ---: | ---: |
| 15 + 12 | 5.16 s | 7.18 s | 3.49 tokens/s |
| 23 + 4 | 6.56 s | 8.81 s | 3.14 tokens/s |

The [local policy](agent/placement.go) uses 15 + 12 for DeepSeek. The second row keeps the same layer boundary as the Linux path, **with both workers still on the Mac**. It measures no network or Radeon work.

### Experimental middle layers on a Radeon

A separate experiment moved layers 1–3 to a physical **RX 580 with 8 GB of VRAM**. The M5 processed layer 0, layers 4–26 and the output head. A temporary helper used an encrypted SSH connection and only the verified weight ranges required for those layers. The remote worker stayed warm. This setup is outside the desktop release.

| Plan | Mean first token | Mean time for 8 tokens | Decode |
| --- | ---: | ---: | ---: |
| M5 alone, 15 + 12 | 5.28 s | 7.34 s | 3.39 tokens/s |
| M5 with RX 580, experimental | 4.82 s | 7.93 s | 2.25 tokens/s |

The distributed run reached the first token sooner for both longer inputs, and later for the shortest. Each subsequent token had to wait for the previous one. The average remote call took about 161 ms, including about 40 ms of computation on the PC. That wait was enough to reverse the first-token advantage.

**The released Linux path uses a different split and transport.** The Mac processes the first 23 layers. The Linux worker runs the last four and selects the token through Ramo’s peer protocol. Both computers need the complete verified checkpoint. A matched comparison of this path against the local control on a physical RX 580 is still pending.

### Reading the numbers

- Each row summarizes six runs. Compare rows within a table. The M5 controls were measured separately.
- Timing starts at the first input row after initialization. The first-token interval is included in the eight-token duration. Both exclude checkpoint verification and process startup. The experimental peer also had a one-time 3.26 s connection and warm-up cost.
- Decode covers the seven intervals after the first token in each run. Each row represents 42 intervals. The CSV stores the average interval in milliseconds for each run. Because all runs are the same length, dividing 1,000 by the mean interval gives the pooled rate.
- In the app, **Details** can include preparation and setup in the time to first token. For a fair desktop comparison, record the actual placement, cold and warm starts, first token, full answer and output agreement. Keep prompt, quantization and reply length fixed.

<details>
<summary>Recalculate both tables from the CSV with Python 3</summary>

Run from the repository root. This checks the recorded counts and recomputes the aggregates without loading a model.

```python
import csv
from collections import defaultdict
from statistics import mean

groups = defaultdict(list)
with open("examples/results/deepseek-v2-lite-039.csv", newline="") as source:
    for row in csv.DictReader(source):
        assert int(row["output_tokens"]) == int(row["matching_tokens"]) == 8
        groups[row["trial"], row["plan"]].append(row)

assert len(groups) == 4
for plan, runs in groups.items():
    assert sorted(int(r["prompt_id"]) for r in runs) == [0, 0, 1, 1, 2, 2]
    first = mean(float(r["first_s"]) for r in runs)
    total = mean(float(r["generation_s"]) for r in runs)
    decode = 1000 / mean(float(r["mean_decode_ms"]) for r in runs)
    print(*plan, f"{first:.2f} s first, {total:.2f} s total, {decode:.2f} tokens/s")
```

</details>

## Other checks

| Question | Evidence | Scope |
| --- | --- | --- |
| Can a Mac borrow from a Linux PC? | A physical Mac and a Debian PC running 0.39.0 completed a verified memory transfer and a CPU request. | [Memory and CPU trials](GUIDE.md#desktop-demo), separate from GPU inference. |
| Does the Linux stage match Metal? | [82 of 82 position replies](linux-vulkan/README.md#test-and-reproduce) matched, including 24 generated token IDs. | Mesa software Vulkan with Metal reference inputs. Physical GPU parity remains open. |
| Does a faster cable matter? | [Median round trip](TRANSPORT.md#measurements-and-bounds) was 0.351 ms over USB networking and 7.704 ms over Wi-Fi, 21 samples each. | M5 and M2 Pro, Ramo 0.35. Neither test used Thunderbolt IP. |
| Can an older Mac reduce the memory footprint? | [One Qwen3 4-bit expert bank](MODELS.md#qwen3-computation-over-usb-networking) reduced peak MLX allocation on the requester by 324 MiB in the final check. Median decode in ten paired trials fell from 17.81 to 15.89 tokens/s. | Earlier SDK upload experiment with an M5 and an M2 Pro over USB. The built-in 8-bit model uses a different path. |

See the [offline Qwen benchmark](macOS/QWEN_BENCHMARK.md) for a repeatable single-Mac test, [network measurements](TRANSPORT.md) for transfer costs and [the benchmark plan](ROADMAP.md#benchmarks) for the next comparisons.
