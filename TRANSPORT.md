# Where a token spends time

## Decision for this hardware

Keep direct IP connections and persistent mutually authenticated TCP sessions for the current model pipeline. Use the best measured route for generation. A second verified connection is useful for independent work and for prompt rows when its predicted savings cover setup. Do not send the same model data over every link by default.

The target here is a 24 GiB M5, a 16 GiB M2 Pro and an x86-64 Linux PC with a Radeon RX 580. The [M5 MacBook Pro](https://support.apple.com/en-us/125405) and [M2 Pro MacBook Pro](https://support.apple.com/en-us/111340) have Thunderbolt 4. A Thunderbolt data cable can provide an IP path. [Apple TN3205](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt) requires Apple silicon, macOS 26.2 or newer and **Thunderbolt 5** for native Thunderbolt RDMA. No cable or OS upgrade adds that hardware. The [GA-H270-HD3](https://www.gigabyte.com/Motherboard/GA-H270-HD3-rev-10/sp) has Intel Gigabit Ethernet. Start with a wired LAN and DHCP. The PC can provide RAM, run the CPU trial and, on supported AMD GPUs, process a [DeepSeek suffix](linux-vulkan/README.md).

## Measurements and bounds

| Test | Result | What it measures |
| --- | --- | --- |
| M5 to M2, Ramo 0.35, USB network | 0.351 ms median, 1.335 ms p95, 37.02 MiB/s | 21 RTT samples plus link throughput measurement. A 4 KiB memory block round-tripped correctly. |
| Same two computers, Wi-Fi | 7.704 ms median, 12.700 ms p95, 3.71 MiB/s | Same test. An earlier Wi-Fi run during downloads measured 88.41 ms median. |
| M5, complete DeepSeek BF16, two isolated processes | 4.72 and 4.71 output tokens/s after first | Two correct 38-token counts. Another formulation produced code and reached 64 tokens at 3.23 tokens/s. |
| Same model, arithmetic question | 21 prompt tokens directly, 201 via OpenCode | Both returned 4. The CLI test took 56.78 s including verification. The system prompt and formatting also cost time. |

These are separate experiments. USB networking is not a measured Thunderbolt bridge. The model runs did not use a physical second computer. Compare the same model, quantization, prompt, output IDs, cache state and power conditions before claiming a speedup.

Run the new [framing benchmark](agent/activation_benchmark_test.go) from the agent directory.

```sh
go test -run '^$' -bench '^BenchmarkActivationRoundTrip$' -benchtime=2s -count=3 -timeout=90s .
```

The benchmark uses two local endpoints, 64 warmups and an existing connection. Each operation transfers a 4,096-byte activation, a 26-byte stage header, a 5-byte response and two 5-byte frame headers. It includes no disk reads, model computation, LAN or connection setup. The TCP control exists only inside this benchmark.

| M5, Go 1.27.5, µs per round trip | Three runs | Repeated series |
| --- | --- | --- |
| Plain TCP control | 22.325, 23.002, 21.215 | 18.618, 18.373, 18.347 |
| Ramo mutual TLS | 22.843, 21.404, 20.298 | 20.123, 20.446, 20.482 |

The difference between series is comparable to the gap between transports. The measurements do not support removing TLS. A 35 token/s target allows **28.57 ms per token**. At 4.72 token/s a local decode step takes about **212 ms**. Even the entire 0.351 ms USB round trip would be about 0.17% of that time if it occurred once per step. This is a scale comparison, not a prediction. A design that contacts a peer at every layer pays for many serial exchanges. Ramo's [contiguous partition](agent/large_generation.go) keeps KV state on each stage and needs only one boundary exchange per generated token.

## Alternatives to test

| Path | Applicability | Decision |
| --- | --- | --- |
| [TCP over IP](https://www.rfc-editor.org/rfc/rfc9293.html) with TLS | An ordered stream per channel, already supported on all three platforms | Keep. Measure under load and rank paths by RTT, jitter and transfer cost for this message size. |
| [QUIC](https://www.rfc-editor.org/rfc/rfc9000.html) | Uses UDP **over IP**. Independent streams and connection migration can help when Wi-Fi loses packets. Each token still depends on the preceding token. | Prototype only if packet loss causes sustained tail latency. Preserve certificate checks and link consent across migration. |
| [Multipath TCP](https://www.rfc-editor.org/rfc/rfc8684.html) | A single ordered stream over several IP paths. A slow subflow can hold up delivery. Platform support and policies differ. | Keep per-path measurement and [two-link prompt scheduling](agent/multipath.go). Test MPTCP only on compatible endpoints. |
| Raw Ethernet | Requires a shared link layer, platform-specific access and a new design for reliability, pacing and authenticated sessions | No measured case for replacing IP. |
| [MLX JACCL](https://github.com/ml-explore/mlx/blob/main/docs/src/usage/distributed.rst) | Direct Thunderbolt RDMA between supported Macs | Revisit with two Thunderbolt 5 endpoints. The current Radeon PC cannot join this backend. |

## Storage and compute before network changes

1. **Measure cache misses.** Track requested expert bytes, bytes served from retained tensors, actual disk reads, page faults and GPU wait separately. Reuse frequently selected experts across more than one position within a fixed byte budget. [MoE-Infinity](https://arxiv.org/abs/2401.14361) explores tracking expert activations and prefetching. Validate first on changed prompts and discard predictions under pressure.
2. **Reduce prefill work.** Compare short direct prompts with real OpenCode messages. Group prompt rows that select the same expert and overlap a bounded read with the previous computation. Keep output IDs and attention order identical. Never silently remove client instructions or share a prompt cache across users.
3. **Move work to the weights.** A DeepSeek V2 Lite BF16 routed expert has three 2,048 × 1,408 projections, **16.5 MiB** total. Six experts amount to **99 MiB per sparse layer** before cache hits. Transferring 99 MiB over ideal 1 Gbit/s Ethernet alone takes about 830 ms. Sending a 4 KiB activation to a node holding the weights is far cheaper. [Fiddler](https://arxiv.org/abs/2402.07033) motivates computing some misses on the CPU instead of moving entire experts to the GPU.
4. **Use SSD as a capacity tier.** A cold 99 MiB batch at a hypothetical 500 MiB/s takes 198 ms before compute. At 35 tokens/s that disk could supply only 14.3 MiB per step even at full utilization. Streaming all 26 routed layers from SSD for every token is not viable. Use the [optional local test](linux-live/README.md#check-storage-after-installing) to set a realistic read budget. For the AMD worker, check hardware Vulkan using [Mesa RADV](https://docs.mesa3d.org/drivers/radv.html), test kernels against a known CPU answer, measure VRAM separately, then schedule only work the PC can finish before the local fallback.
5. **Compare end to end.** On the same public prompts compare local, USB, Ethernet and verified Thunderbolt IP. Record cold and warm time to first token, p50/p95 decode, output equality, memory pressure and total throughput for independent requests. Keep a faster single node when a distributed job would slow it down.
