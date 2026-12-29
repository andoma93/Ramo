# Desktop validation

Run on a trusted network with synthetic data. Differentiate same-host socket tests from two-computer results. See [trained model measurements](MODELS.md#measurements) for the two-Mac Wi-Fi comparison and separate single-host measurements.

| Configuration | Evidence | Still required |
| --- | --- | --- |
| macOS, one Apple silicon Mac | Rust worker, two loopback TLS peers, Swift model and subprocess bridge. Two temporary identities also discovered each other on the Wi-Fi interface and verified a 1 MiB block on the same host. | Clean installation, local alert delivery, real lock, sleep and pressure |
| macOS to macOS | Two physical Macs on Wi-Fi with separate one-time storage and Qwen3 compute grants. [USB networking](MODELS.md#qwen3-computation-over-usb-networking) passed a single expert bank trial. | Full layer parity, Ethernet and a Thunderbolt IP bridge. Compare two live links and unplug one during a transfer. |
| Linux to Linux and Windows to Windows | [CI](https://github.com/andoma93/Ramo/actions/workflows/desktop.yml) defines per-OS loopback, build and synthetic UI tests. Check the specific run for results. | On-device discovery, local vaults, lock, pressure and firewall dialogs |
| Mac to Linux | Physical 0.39.0 memory and CPU checks. [DeepSeek test](RESULTS.md) with a separate experimental helper. | Full 23 + 4 GPU path, reverse direction, simultaneous leases and link loss |
| Mac to Windows, Linux to Windows | Same protocol and desktop controls | Both directions, simultaneous leases and link loss on each pair |
| IPv4 and IPv6 | Selected-link and scope checks in automated tests | Physical dual stack, IPv6-only, multiple subnets and manual entry with multicast filtered |
| Unsupported | No internet relay, routed networks, raw USB transport, iOS or general-purpose remote GPU access | USB and Thunderbolt require working IP networking. Non-Mac Thunderbolt combinations are unverified. |

## Version 0.39.0 checks

The [0.39.0 source workflow](https://github.com/andoma93/Ramo/actions/runs/52586665226) passed on all three platforms. The [release](https://github.com/andoma93/Ramo/releases/tag/v0.39.0) is a developer preview. CI covers builds and automated tests. The hardware evidence below comes from separate runs.

- The Mac and Debian PC used their existing trust to complete a synthetic memory round trip and a CPU request through Ramo. These requests exercise discovery, authorization and communication independently of GPU generation.
- The [DeepSeek measurements](RESULTS.md) distinguish the local M5 controls, the experimental RX 580 middle layers and the pending hardware comparison for the released final four layers.
- The [Linux software Vulkan check](linux-vulkan/README.md#test-and-reproduce) compared 82 replies against Metal. The software renderer is only used in tests.

## Version 0.26.0 release checks

The [source build](https://github.com/andoma93/Ramo/actions/runs/52252949515) passed on Apple silicon macOS, Linux x64 and Windows x64. The final SDK test runs reported 389 tests with 12 skips in the base environment and 427 with four skips under MLX. The 54 example tests passed under MLX and five were skipped in the base environment. The desktop suite reported 27 tests with one skip. All 33 SDK source files matched the installed test environment and the wheel.

The [developer preview](https://github.com/andoma93/Ramo/releases/tag/v0.26.0) is signed ad hoc and has not been notarized. The Mac disk image and application signature passed verification. All seven public release assets matched their local copies. The published Sparkle feed matched the signed release feed. An isolated update check using the 0.22.0 host and its Sparkle framework detected 0.26.0 (build 27). This check stopped before installation. The M5 was updated locally from 0.23.0, retained its paired identity and reconnected using the desktop SDK.

See the [paired controls](PAIRS.md) for the additional step 35.10 measurements, including checks of the physical IP route, release after each trial and timing limits with an older provider.

### Earlier 0.26.0 development results

The [read-hint comparison](PARALLEL.md) covers 144 full-model M5 answers at 5,120 MiB. The 96 short answers, 24 longer answers and 24 instrumented answers matched all 6,912 reference tokens by length and digest. An earlier 6,000 MiB trial changed capacity and was excluded. The optional filter remains off because longer replies and overall generation did not improve.

The [independent request pipeline](PARALLEL.md#independent-answers-with-one-reusable-bank) ran five controls on the M5 at 5,120 MiB. At 4,096 MiB the same M5 ran two local controls and three physical USB trials with the M2 Pro. All 240 answers matched the reference by length and digest, covering 7,680 generated tokens. Each of the three trusted grants served both prompt sets with one upload and returned to zero payload before closure. The installed agents were 0.23.0 and 0.22.0. Their standard exchange did not expose separate transport and provider timings.

The Swift model runner used a simulated discovery connection with the real MLX worker. Four 32-token requests at 5,120 MiB exercised the 4,096-row filter, a topic change and a return to the original input. The worker released its session. Separately, the desktop worker, CLI and loopback HTTP interface agreed on text with adaptive reads, the filter, cost preference and a split threshold of eight. HTTP resized the cache once. Replays and interface checks are excluded from the changing-prompt speed results.

Two 0.26.0 agents and a real native helper completed 32 timed loopback calls on a small synthetic layout. An isolated revocation test interrupted an active request and verified cleanup. The tests used temporary identities and left the paired computers' trust intact.

Swift, Go and 36 Rust tests passed. Python discovery reported 374 base SDK tests with 12 skips, 412 MLX SDK tests with four skips and 27 desktop tests with one skip. All 41 example tests and nine separate native tests passed. These counts precede the paired experiments and release checks above.

## Version 0.25.0 development results

The [read latency comparison](LATENCY.md) includes 312 full-model answers from SDK 0.25.0 and 24 control answers from 0.24.0. All 14,208 generated token IDs matched the corresponding reference by length and digest. The interactive summary covers 300 answers. The 36 extra replies with timers enabled are analyzed separately. All schedules kept the requested active cache size with normal pressure at both measurement boundaries.

The [two-Mac results](LATENCY.md#two-macs-over-usb-networking) include 72 of those answers. The requester used its existing 0.23.0 app identity with SDK 0.25.0 and the provider used 0.22.0. The requester required an exact fingerprint match and an existing trusted reconnect on one USB network link. All six sessions returned the provider payload to zero and closed. The prefill-only experiment sent 311 prompt positions across 24 calls and no decode positions. Complete-layer parity and a physical Thunderbolt comparison remain open.

Separate integration checks used four readers with the matching wheel and Metal extension. The Swift runner used a simulated discovery connection and real MLX inference with Projections. It handled four consecutive requests, reproduced the first reply after a change of topic and released the worker. The final immediate repeat reached 39.63 decode tokens/s. The different prompt reached 24.93. Repeated inputs are excluded from the changing-prompt benchmark. With Adaptive, the desktop worker, CLI and loopback HTTP API agreed on text with cost-aware retention and a split threshold of eight.

The Swift, Go and Rust suites passed. Python base SDK discovery reported 354 tests with 12 skips, MLX SDK discovery 391 with four skips and desktop discovery 27 with one skip. All 37 example tests and nine separate native tests passed. The 32 SDK source files matched the built wheel and installed test environment. The local arm64 app build 26 passed strict ad hoc signature and DMG checks. It is unnotarized. In-place installation and update delivery were not tested.

## Version 0.24.0 local results

The [M5 read comparison](READS.md) covers 264 completions on the full Qwen3-30B-A3B 4-bit checkpoint. All 10,752 output token IDs matched by length and digest. The main 24-prompt comparison, two repeated pairs and 128-token runs are reported separately. All runs used local weights. No provider participated.

The Swift model runner used a simulated discovery connection and the real SDK, native extension and Metal model. The M5 settings produced four consecutive 32-token replies in one worker, including a change of topic and a return to the original input. The original prompt reproduced its text and the runner released the session. Separately, the desktop worker, CLI and loopback HTTP API agreed on text with four readers, cost preference enabled and splitting disabled. The desktop and CLI reported zero overlapping batches in that mode.

Swift and Go tests passed. The Python base suite ran 340 tests with 12 skips and the MLX suite ran 376 with four skips. All 33 example tests and eight separate native extension tests passed. The SDK wheel, sources and installed test environment matched across 32 Python and C++ files. The local Apple silicon app passed strict ad hoc signature and DMG checks. The build is unnotarized. In-place installation, update delivery and a two-computer session with this build remain untested.

## Version 0.23.0 results

### One computer identity over USB networking

The M5 ran the locally installed 0.23.0 app (build 24) and SDK. The M2 Pro kept its 0.22.0 app open with the existing desktop trust decision. Both used protocol v3. No new provider approval or change to the M2 was needed. All requests selected only the USB network interface. Thunderbolt was inactive.

1. With the requester app closed, an integrated SDK client stopped with setup instructions. After the local upgrade, the desktop fingerprint, paired provider, selected links and browsing state matched 0.22.0. Offering remained off. **SDK & benchmarks** was off by default and was enabled on the requester through the foreground confirmation.
2. On the Mac desktop, the provider granted an open-ended 16 MiB Mini MoE session. The selector stayed at 10 across two consecutive runs. Both results reported **10 repetitions** and 24 verified prefixes. The local and best fixed split median times were 0.754 and 2.435 ms on the first run, then 0.893 and 2.446 ms.
3. Seven independent SDK clients received trusted, open-ended grants using the exact desktop fingerprints. The test stopped before sending a request if the provider had not confirmed current trust. No verification callback ran. The median time from sending confirmation to observing an active grant was 156 ms, including polling and excluding discovery and the initial identity check.
4. Quitting the M5 app disconnected an idle client. After reopening, the alias changed, the switch returned to **Active** and a fresh memory and CPU session succeeded. All measured grants were closed.

| Integrated SDK workload | Confirmed result |
| --- | --- |
| Four 1 MiB grants | Each wrote and read 1 MiB byte for byte and returned to zero allocated bytes. |
| Two 16 MiB Mini MoE grants | Before and after relaunch, all six CPU plans completed 10 timed trials each. |
| One 384 MiB Qwen3 grant | A 324 MiB bank for layer 0 uploaded in 21.49 s. All token IDs matched on the comparison prompt and one held-out prompt. The provider released its allocation. |

For the [Qwen3 paired trial](sdk/ramo/expert_trial.py), 10 alternating pairs with 10 resident layers and eight generated tokens produced median decode rates of **13.21 tokens/s locally** and **12.41 tokens/s delegated**. Delegation won 0 of 10 wall-time comparisons. Removing the local control bank reduced the measured MLX peak by 324 MiB. This short run measures one bank on this connection. The comparison does not isolate the cost of the new SDK bridge.

### Local coverage

The [bridge tests](agent/sdk_identity_test.go) cover consent, private endpoint checks, client isolation, disabled links, unpaired and blocked peers, pause, disconnect and disabling without erasing trust. The [loopback test](agent/reconnect_test.go) covers a desktop grant reused by the SDK, both agent restarts, live quota enforcement and revocation. Physical provider relaunch and revocation were left untested to preserve the existing grant.

Swift tests passed. Go passed 100 top-level tests under the race detector with six opt-in tests skipped. Rust passed 36 tests. The base Python SDK suite ran 332 tests with 11 skips, the MLX suite ran 367 with three skips and the example suite passed 31. The portable desktop passed 45 tests and three Tk smoke runs on macOS. Go tests cross-compiled for Linux and Windows x64. Native use on those platforms remains unverified. Local checks verified the ad hoc Mac signature, DMG, installed bundle and SDK wheel contents.

## Version 0.22.0 results

All three [source builds](https://github.com/andoma93/Ramo/actions/runs/52169859399) passed, including the packaged Linux and Windows UI checks. Both archives matched the CI digests. The seven public [release files](https://github.com/andoma93/Ramo/releases/tag/v0.22.0) matched their local copies. All five packages passed the published SHA-256 checks. Sparkle verified the public feed and update archive. The DMG passed local image verification. The Mac app is ad hoc signed and has no Apple notarization. An in-place app upgrade remains untested.

Local tests passed on Apple silicon across Swift, 96 top-level Go tests under the race detector (six more skipped), 36 Rust tests, 40 portable desktop tests and a Tk smoke test. With the bundled expert helper, the base Python suite completed 324 tests with nine skips and the MLX environment completed 359 with one skip. Six native MLX tests passed after installing the SDK wheel and rebuilding the optional extension.

### Discovery and trusted reconnects

- The [discovery tests](agent/discovery_test.go) cover version fields, malformed and legacy records, route expiry and ineligible peers. A live browse over USB networking saw one compatible v3 announcement without app or OS details. No grant was requested.
- The [loopback tests](agent/reconnect_test.go) used isolated requester and provider identities. Desktop and SDK runs each required a first trust decision. After both agents restarted, an over-budget request failed without another approval prompt, a request within the limit received an automatic open-ended grant and revocation ended it. After another restart the requester needed approval again. Temporary callers could obtain one-time grants only.
- Two separate runs of the packaged outbound agent on the M5 returned the same SDK fingerprint. A separate desktop launch with an isolated home waited for credential-store access, so the preference check used a test identity. Four independent desktop agent lifetimes used the M5's Wi-Fi interface and private test settings. Browsing, link selection and the 768 MiB limit survived relaunch. A safety reset preserved the choices. Explicitly disabling Wi-Fi and then closing the input pipe immediately left it disabled with a revised 512 MiB limit on restart. Offering stayed off throughout.
- [Settings tests](agent/preferences_test.go) used simulated links for saved roles, missing and changed networks, cancellation, stale pairings and invalid files.

### Two Macs over USB networking

The M5 requested three separate grants from the M2 Pro using the installed desktop apps and their existing trust decisions. Both ran Ramo 0.22.0 and reported protocol v3. Discovery listed Wi-Fi and USB networking. Each request selected only the USB network interface. Thunderbolt was inactive.

| Request | Result | Median RTT | p95 RTT |
| --- | --- | ---: | ---: |
| 1 MiB memory | Verified every byte in 0.06 s, 32.6 MiB/s combined | 0.37 ms | 0.46 ms |
| 64 MiB memory | Verified every byte in 4.28 s, 29.9 MiB/s combined | 0.52 ms | 0.60 ms |
| 16 MiB Mini MoE CPU after requester relaunch | Verified all 24 synthetic prefixes in each of three runs | 0.38 ms | 0.41 ms |

Each connection showed **The provider trusts this Mac** and **No time limit** without another approval on the M2 Pro. The M5 required the main window in the foreground to send a request. Each memory test returned to zero allocated bytes. The requester closed each grant before proceeding and released the last one after testing.

Quitting and reopening Ramo on the M5 changed its temporary alias. Both fingerprints stayed the same. Browsing, Wi-Fi and USB networking stayed enabled, offering stayed off and the saved trust entry remained visible. The M2 Pro app stayed open. Restoring an active offer after provider relaunch and restarting either OS remain untested on this pair.

For the [Mini MoE benchmark](agent/inference/benchmark.go), the three median times per 24-prefix trace were 0.736, 0.719 and 1.194 ms locally and 2.492, 2.364 and 3.129 ms with the best fixed expert split (`fixed-profiled`). The speed scheduler assigned all eight separate jobs to the M5. The repetition selector returned to 3 after selecting 10. The result reports the prefix count only, so the exact repetition count for those runs is unconfirmed.

The benchmark SDK uses a separate identity. Its initial 1 MiB request expired after 60 seconds without a grant. SDK reconnects and Qwen3 throughput remain unverified in this two-Mac test.

## Version 0.21.0 results

The seven public [release files](https://github.com/andoma93/Ramo/releases/tag/v0.21.0) matched their local copies. All five packages passed the published SHA-256 checks. Sparkle verified both the downloaded feed and the macOS update archive. The DMG passed local image verification. The Mac app is ad hoc signed and has no Apple notarization. This check did not install the update over a running app.

All three [release jobs](https://github.com/andoma93/Ramo/actions/runs/52166733843) passed. The Linux x64 and Windows x64 downloads matched the CI artifact digests. Local Apple silicon checks passed for Swift, 86 Go race tests, 36 Rust tests, 31 portable desktop tests, a Tk smoke test and 31 benchmark tests with NumPy. The base SDK run completed 321 tests with 11 skips. The MLX environment completed 356 SDK tests with one skip. All six installed-wheel native tests passed on each of the macOS 15 and 27 MLX builds on the same Mac. All 31 SDK Python modules and the C++ source in the wheel matched the checkout.

### Streaming and placement

The [M5 benchmark](DECODE.md#m5-measurements) checked 216 replies totaling 9,216 generated tokens plus a separate 12-reply pack repeat. All matched the 4-bit reference by length and token ID digest. Three profiler runs added 72 verified replies with 2,304 generated tokens. Memory pressure was normal at the logged request boundaries. The native and page probes used SDK 0.20.0. The optional command-buffer probe used SDK 0.21.0.

A SwiftUI preview checked the initial and dynamic reserve controls with and without a file. A headless test used the real `LocalModelRunner` under simulated idle discovery with the installed SDK, three mapped layers, Native Metal, one direct group per streamed layer and dynamic reservation. One worker answered four requests, changed topic, repeated the first reply twice and unloaded. A separate local SDK test with dynamic reservation and prefill protection produced identical text through a desktop worker, four CLI completions and four authenticated loopback HTTP calls.

The [physical USB network test](MODELS.md#qwen3-computation-over-usb-networking) passed with one bank using the previous requester version. One and two complete layers failed output validation. The [single-layer diagnostic](MODELS.md#checking-complete-layers) used SDK 0.21.0 with the 0.20.0 agent and recorded differing BF16 elements on two of ten calls. The standalone M5 control with the same native helper matched on each of the two eight-token inputs for both layer counts. No Thunderbolt bridge, installed-app interaction or physical cross-platform test was verified.

## Version 0.20.0 results

The seven public [release files](https://github.com/andoma93/Ramo/releases/tag/v0.20.0) matched their local copies. All five packages passed the published SHA-256 checks. Sparkle verified both the downloaded feed and the macOS update archive. The DMG passed local image verification. The Mac app is ad hoc signed and has no Apple notarization. This check did not install the update over a running app.

The Linux x64 and Windows x64 [release jobs](https://github.com/andoma93/Ramo/actions/runs/52163148514) passed, and both file digests matched their CI artifacts. The hosted macOS arm64 job was queued at publication. Local Apple silicon checks passed for Swift, 86 Go race tests, 36 Rust tests, 31 portable desktop tests, a Tk smoke test and 24 benchmark tests with NumPy. The base SDK run completed 303 tests with 11 skips. The MLX environment completed 337 SDK tests with one skip. All six installed-wheel native tests passed on each of the macOS 15 and 27 MLX builds on the same Mac. All 31 SDK Python modules and the C++ source in the wheel matched the checkout.

### Streamlined Metal

The [main benchmark](STREAMING.md#m5-measurements) checked 336 responses totaling 14,208 tokens on the full Qwen3-30B-A3B checkpoint. All matched the 0.19.0 token ID digests for the same inputs and lengths. A separate prototype with concurrent copies added 24 replies using the same inputs and also matched. Pressure was normal at the logged request boundaries. An early attempt to record reference routes stopped under memory pressure. The successful trace used a smaller pool. Traces were excluded from the timing tables.

An isolated SwiftUI preview checked the controls with and without a packed file. A headless test used the real `LocalModelRunner` with simulated idle discovery, both cache controls, three mapped layers, Native Metal and packed experts. One worker answered four requests, changed topic, repeated the first reply twice and unloaded. The active cache was 5,376 MiB under a 6,000 MiB ceiling.

Both cache controls also ran without mapped layers, a packed file or the extension. A desktop worker, four CLI completions and four authenticated loopback HTTP completions produced identical text. Repeating one prompt in the CLI reached 29.32 tokens/s on first use and 38.68, 38.91 and 39.28 on warm repeats. These results are separate from the changing-prompt benchmark.

No live peer, installed Mac app interaction or physical cross-platform test was involved.

## Version 0.19.0 results

The seven public [release files](https://github.com/andoma93/Ramo/releases/tag/v0.19.0) matched their local copies byte for byte. All five packages passed the published SHA-256 checks. Sparkle verified both the downloaded feed and the macOS update archive. The DMG passed local image verification. The Mac app is ad hoc signed and has no Apple notarization. This check did not install the update over a running app.

All three [release jobs](https://github.com/andoma93/Ramo/actions/runs/52160228818) passed. The Linux x64 and Windows x64 file digests matched their CI artifacts. Local Apple silicon checks passed for Swift, 86 Go race tests, 36 Rust tests, 31 portable desktop tests, a Tk smoke test and 23 benchmark tests with NumPy. The base SDK run completed 287 tests with 11 skips. The MLX environment completed 318 SDK tests with one skip. The separately built C++ extension passed all four installed-wheel tests on each of the macOS 15 and 27 MLX builds on the same Mac. All 30 SDK Python modules and the C++ source in the wheel matched the checkout.

### Local expert storage

The [changing-prompt benchmark](STORAGE.md#m5-measurements) ran 216 replies totaling 9,216 generated tokens. All 168 original 4-bit replies matched the earlier greedy digests by prompt and length. Of the 48 mixed replies, only two matched. A separate teacher-forced comparison scored 384 continuation and 96 corpus predictions per variant. Early trials stopped under memory pressure and trials with a different MLX wheel build were excluded. The initial calibration used 12 independent public inputs. The local checkpoint stayed unchanged.

A SwiftUI preview checked the three new control layouts. Separate headless tests used the real `LocalModelRunner`, its private pipes, a simulated idle discovery state and the full local model. The first test used three mapped layers and 6,000 MiB. The second used a 2-bit file with 32 original 4-bit experts per layer and 5,120 MiB. In each test the retained worker answered four requests, changed topic, reproduced its own first reply twice and unloaded.

Native Metal produced the same text across a desktop worker, four CLI completions and four authenticated loopback HTTP completions. The CLI reached 27.74 tokens/s on the first input and 38.63, 38.11 and 39.76 on immediate repeats. These checks are separate from the changing-prompt benchmark. No live peer, installed Mac app interaction or physical cross-platform test was involved.

## Version 0.18.0 results

The seven public [release files](https://github.com/andoma93/Ramo/releases/tag/v0.18.0) matched their local copies. The five packages passed the published SHA-256 checks. Sparkle verified the downloaded feed and the macOS update archive. The DMG passed local image verification. The Mac app is ad hoc signed and has no Apple notarization. This check did not install the update over a running app.

All three [release jobs](https://github.com/andoma93/Ramo/actions/runs/52157148361) passed. Windows x64 and Linux x64 package digests matched the workflow artifacts. Local Apple silicon checks passed for Swift, 86 Go race tests, 36 Rust tests, 299 SDK tests with Metal and the native helper, 14 benchmark tests, 31 portable desktop tests and a Tk smoke test. The base Python run completed 276 tests with eight skips. All 27 Python modules in the wheel matched the SDK source.

### Adaptive Metal decode

A headless Swift test used the real `LocalModelRunner`, its private pipes, the installed SDK and the full local model with simulated idle discovery state. The adaptive cache selected 5,376 MiB under a 6,000 MiB ceiling. The retained worker answered four requests, changed topic, reproduced the first text twice and unloaded. A separate desktop worker, four CLI generations and four authenticated loopback completions produced identical text for the same input. The server exited afterwards. No peer was used.

In the separate CLI smoke test, the first 32-token reply reached 27.88 decode tokens/s. The three immediate repeats reached 37.19, 35.96 and 37.41. These repeats are excluded from the [changing-prompt benchmark](ADAPTIVE.md#m5-measurements). All 168 benchmark responses used the full 6,000 MiB cache. Counts and token ID digests matched the published 0.17.0 reference per input and output length. None of the 48 adaptive responses reached 35. A separate SwiftUI preview checked the layout of all three choices. It did not exercise the installed app's picker.

## Version 0.17.0 results

The seven public [release files](https://github.com/andoma93/Ramo/releases/tag/v0.17.0) matched their local copies. All five packages passed the published SHA-256 checks. Sparkle verified both the downloaded feed and the macOS update archive. The DMG passed local image verification. The Mac app is ad hoc signed and has no Apple notarization. This check did not install the update over a running app.

The Windows x64 and Linux x64 [release jobs](https://github.com/andoma93/Ramo/actions/runs/52152803912) passed and their archives matched the workflow digests. The hosted macOS job was queued at publication. Local Apple silicon checks passed for Swift, 86 Go race tests, 36 Rust tests, 280 SDK tests with Metal and the native helper, 13 benchmark tests, 31 portable desktop tests and a Tk smoke test. The base Python run completed 259 tests with eight skips. The wheel matched all 26 Python modules in the SDK package.

### Experimental Metal decode

On one 24 GiB M5, a headless `LocalModelRunner` used the installed SDK, real model and private pipes with simulated idle discovery state. It answered four 32-token requests with all three options on, retained the worker through a change in topic, reproduced the first text twice and unloaded. A separate desktop worker, four CLI generations and four authenticated loopback HTTP completions returned identical text on the same input. The server released its session on exit. No peer was used.

The [changing-prompt benchmark](METAL.md#m5-results) covers 216 responses and 11,520 generated tokens across 24 public prompts, two output lengths and multiple configurations. Counts and token ID digests matched per input and length. None of the 48 responses with all three changes reached 35 decode tokens/s. The benchmark also isolates the fused kernel, which reached the threshold on one of 48 responses. See the [original](examples/results/metal-changes-m5.csv), [held-out](examples/results/metal-held-m5.csv) and [longer](examples/results/metal-long-m5.csv) runs for the individual readings.

## Version 0.16.0 results

The seven public [release files](https://github.com/andoma93/Ramo/releases/tag/v0.16.0) matched their local copies. All five packages passed the published SHA-256 checks. Sparkle verified the downloaded feed and the macOS update archive. The DMG passed local image verification. The Mac app is ad hoc signed and has no Apple notarization.

The Windows x64 and Linux x64 [release jobs](https://github.com/andoma93/Ramo/actions/runs/52149319889) passed. Their archives matched the workflow digests. The hosted macOS job was queued at publication. Local Apple silicon checks passed for Swift, 86 Go race tests, 36 Rust tests, 253 SDK tests with Metal and the native helper, 12 benchmark tests, 31 portable desktop tests and a Tk smoke test. The loopback server now returns its error before discarding a bounded amount of rejected input. The Windows job passed the oversized request tests after a connection abort in the initial build.

### Keeping a worker loaded

The [Swift bridge measurements](examples/results/desktop-switching-m5.csv) used the real `LocalModelRunner`, its private pipes and the installed MLX worker on one 24 GiB M5 with simulated idle discovery state. They exercised the same [12 different prompts](SWITCHING.md) and 32 output tokens each, with an adaptive 6,000 MiB ceiling and asynchronous reads in both modes. All 48 responses used a 6,000 MiB budget. Each pair returned identical text per input. The first pair used a retained process first and the second reversed that order. The Swift harness timed each call through receipt of its result, polling every 10 ms. These measurements include startup, generation and delivery. They exclude user interaction, UI drawing, idle time between requests and final session teardown.

| Worker lifetime | First 12 requests | Second 12 requests | Mean time for 12 | Decode tokens/s | Output tokens/s including startup |
| --- | ---: | ---: | ---: | ---: | ---: |
| New process per request | 54.30 s | 54.91 s | 54.60 s | 20.10 | 7.03 |
| One process per series | 24.64 s | 24.69 s | 24.67 s | 24.47 | 15.57 |

Retaining the worker saved 54.8% of the measured wall time. The [backend comparison](SWITCHING.md) isolates decode from startup. Token digests matched per input and output length across 120 short and 24 longer generations. The 35 tokens/s target remains open. No peer participated.

### Adaptive sizing and local API

A separate full-model check lowered the available-memory estimate for the second request while leaving real pressure checks active. The budget went from 1,536 to 768 MiB, stayed at 768 and returned to 1,536 MiB after sustained headroom and evictions. All four 12-token sequences matched. This simulated a change in headroom without deliberately putting the Mac under memory pressure.

The release SDK produced identical text through the desktop worker, four CLI completions and four authenticated local API requests. The CLI and loopback API finished with 51,243 hits, 2,341 misses, a 6,000 MiB active budget and zero resizes. The server reported zero remote layers and shut down after the test.

## Version 0.15.0 results

The seven public [release files](https://github.com/andoma93/Ramo/releases/tag/v0.15.0) matched their local copies. The five packages passed the published SHA-256 checks. Sparkle verified both the downloaded feed and the macOS update archive. The DMG passed local image verification. The Mac build has an ad hoc signature and no Apple notarization.

The Windows x64 and Linux x64 [release jobs](https://github.com/andoma93/Ramo/actions/runs/52144455078) passed and both portable archives matched their workflow digests. The hosted macOS job was still waiting for a runner at publication. The local Apple silicon build passed the Swift model and bridge tests, 86 Go race tests, 36 Rust tests, 233 SDK tests with Metal and the native helper, three benchmark tests, 31 portable desktop tests and a Tk smoke test. The [separate native experiment](backends/inferrax/README.md) passed seven Rust tests and matched the top-eight sets in eight independent layer checks.

The installed wheel generated the same 32 tokens through the desktop worker, four CLI completions and four authenticated loopback API requests. The CLI and API both reported 51,243 cumulative hits and 2,341 misses at 6,000 MiB. The desktop worker reported 4,777,152,512 bytes read during one generation and a 106.56 ms p95 gap. The API reported zero remote layers. The test stopped the server. These checks cover the worker and automated Swift tests. The new sheet was not tested interactively in the running desktop session.

See the [local M5 study](STABILITY.md) for all 285 responses. The following checks extended the initial 232-response study with the installed release wheel.

- A second asynchronous 128-token run returned identical tokens and the same cache hits and misses per request. Aggregate decode fell from 28.23 to 23.71 tokens/s.
- At an equal 5,184 MiB payload, the first synchronous shared pool run reached a median 36.04 tokens/s on 12 repeats. Sixteen fixed banks reached 16.80. On seven other short requests with matching outputs, the medians were 22.28 and 6.45. Both fixed-bank configurations diverged from the pool on the same narrative prompt. We excluded that input from these paired figures.
- The third 6,000 MiB synchronous trial fell to 24.79 decode tokens/s with identical IDs and cache counters. The three-run aggregate was 27.24 tokens/s. Four fully cached replies with zero measured reads also slowed down in the last trial.

## Version 0.14.0 results

The seven public [release files](https://github.com/andoma93/Ramo/releases/tag/v0.14.0) matched their local copies. The five packages passed the published SHA-256 checks. Sparkle verified both the downloaded feed and the macOS update archive. The DMG passed local image verification. The Mac build has an ad hoc signature and no Apple notarization.

The Windows x64 and Linux x64 [release jobs](https://github.com/andoma93/Ramo/actions/runs/52140378799) passed, and both portable archives matched their workflow digests. The macOS job was still waiting for a hosted runner at publication. The local Mac build passed the Swift model and bridge tests, 86 Go race tests, 36 Rust tests, 217 SDK tests with Metal and the native helper, 31 portable desktop tests and a Tk smoke test. The separate [Inferrax experiment](backends/inferrax/README.md) passed five Rust tests and both layer-zero MLX comparisons at 8 and 64 MiB. Its routing matched both eight-expert sets. The largest relative L2 output error was 0.003857.

The installed wheel completed a local Mac worker request and two CLI repetitions at 512 MiB. Two authenticated loopback API requests generated identical text and `/v1/cluster` returned the same final counters as the CLI. The runtime reported 1,310 hits, 7,818 misses, 588 mixed submissions and zero remote layers. The test stopped the server. The packaged app on the M5 also rejected a 31 MiB entry, then generated 32 tokens at 13.0 tokens/s with the 512 MiB pool and asynchronous reads. It displayed 2,685 hits, 11,095 misses, 536,150,016 peak payload bytes and 1,229 mixed submissions. Sharing stayed off and the dashboard showed zero grants.

### Repeating the expert cache trial

The [initial results](MODELS.md#results-on-one-24-gib-m5) used the same 3,240 MiB budget as this repeat. Between the two series, the SDK gained last-selection tracking for pools smaller than one decode pass. That branch stays off at 3,240 MiB on Qwen3-30B-A3B. We repeated both rotations with the release wheel on the same M5. Each series measured 24 completions per mode after excluding one warm-up per worker. The script checked the token IDs of all 180 completions including warm-ups against a per-prompt reference within each run.

| Series | Policy | Median decode tokens/s | Median generation ms | Median first token ms |
| --- | --- | ---: | ---: | ---: |
| Initial | Ten fixed banks | 16.17 | 972.69 | 533.52 |
| Initial | Shared pool | 27.23 | 511.02 | 226.86 |
| Initial | Asynchronous pool | 28.13 | 498.36 | 245.95 |
| Release | Ten fixed banks | 12.27 | 1,591.65 | 905.78 |
| Release | Shared pool | 9.49 | 1,854.44 | 1,080.92 |
| Release | Asynchronous pool | 12.33 | 1,692.84 | 1,066.14 |

On the release wheel, asynchronous reads gained only 0.5% in median decode rate over fixed banks. Median generation time increased by 6.4%. Synchronous reads lost 22.6% in median decode rate. Repeated prompts on the release wheel reached 13.83, 16.59 and 15.87 tokens/s for fixed, synchronous and asynchronous modes respectively. The cache's benefit on repeats did not carry over consistently to the full prompt mix.

The [raw observations](examples/results/expert-cache-m5.csv) include all warm-ups. Filter on `warmup=0` for the table. Prompt IDs index the public fixture list in [the trial script](examples/expert_cache.py). Trial numbers identify rotations and step numbers identify requests in each worker. Cache counters accumulate within one worker and reset on each new trial and policy.

Both series used the complete local model. The same pool counters recurred in each worker. The pressure monitor reported normal pressure throughout, with no change in observed swap usage. These short tests include file-backed reads, and the OS file cache and other activity were uncontrolled. The variation prevents a general performance claim. Keep the options off by default, then compare them on the target workload. No physical peer or network link contributed to generation.

## Version 0.13.0 results

All seven public [release files](https://github.com/andoma93/Ramo/releases/tag/v0.13.0) matched their local copies. The five packages passed the published SHA-256 checks. Sparkle verified both the downloaded feed and the macOS update archive. The DMG passed local image verification. This developer preview has no Apple notarization.

All three [source build jobs](https://github.com/andoma93/Ramo/actions/runs/52134966462) passed on macOS arm64, Linux x64 and Windows x64. Both portable archives matched their workflow digests. The development copy of the Mac release showed the M5, 24 GiB of RAM, ten logical CPU cores and Metal. A nearby Wi-Fi computer contributed zero grants until approval. Sharing stayed off.

The installed wheel and packaged agent also completed `TestPackagedSDK` against four disposable providers on the same host. Two reduced offers were accepted. Revoking one storage grant left the other data and both CPU providers available. The final session count was zero.

The local release build passed Swift controls and bridge checks, 86 Go tests with the race detector, 36 Rust tests, 192 Python SDK tests with Metal enabled, 31 portable desktop tests and the Tk smoke test. The [light](brand/Cluster-Light.png) and [dark](brand/Cluster-Dark.png) dashboard previews are synthetic snapshots. No real computer was granted trust for these tests.

The Python OpenAI client 3.76.1 connected directly to the installed SDK on loopback. With Qwen3-30B-A3B-4bit, MLX, 10 resident expert banks and a context of 512, the client listed the model and received an error for an oversized prompt. The next four requests succeeded. Chat and text each returned identical text and token counts with streaming on and off. The runtime counted 30 output tokens. A synthetic CPU GGUF checkpoint with llama.cpp also rejected a prompt longer than the entire context and completed the four subsequent requests within the same process. These tests cover the [documented subset](sdk/API.md).

### Automatic stage and local API on one M5

Two processes on a single Mac used the packaged agent, installed wheel and native Metal helper with the matching macOS 15 MLX build. Run `TestTrainedExpertStorage` with the [existing trained-model setup](MODELS.md#reproduce-the-storage-test), `RAMO_TEST_PLAN=stage`, `RAMO_TEST_RESIDENT_LAYERS=10`, `RAMO_TEST_STAGE_LAYERS=2`, `RAMO_TEST_TRUSTED=1` and `RAMO_TEST_AUTO=1`. The provider was an isolated test instance. The requester had enough RAM for local inference. An explicit 600 MiB target exercised delegation.

The planner measured 0.091 ms p95 on the same host and chose layers 0 and 1 within 768 MiB. It estimated 7.83 seconds to upload. Moving 701,023,232 bytes took 4.50 seconds. Ten alternating pairs generated eight identical token IDs per pair. A second prompt also matched. Median timings exclude model load and upload.

| Placement | First token | Decode | Wall time |
| --- | ---: | ---: | ---: |
| Local control | 380.10 ms | 17.31 tokens/s | 785.38 ms |
| Two delegated layers | 388.51 ms | 16.46 tokens/s | 817.46 ms |

Delegation took 4.08% longer and won zero pairs. After dropping the local control weights, one extra run lowered the requester's MLX peak by 669.55 MiB relative to the median control. This measurement excludes the provider and mapped files. Two chat requests with and without streaming then used the same remote stage and produced identical text. The provider released all measured bytes and revoked temporary trust. No physical Wi-Fi or Thunderbolt performance follows from this test.

The final SDK wheel repeated the same trial with a timed 600-second grant, `RAMO_TEST_STAGE_LAYERS=4` and `RAMO_TEST_TRUSTED=0`. The planner again chose two layers for 600 MiB, below the approved four-layer ceiling. Measured p95 was 0.090 ms and the upload took 4.97 seconds. Median decode was 14.28 tokens/s locally and 13.94 with delegation. Within this second trial, median wall time increased from 928.46 to 961.53 ms and delegation won three of ten pairs. All token IDs matched again, the isolated MLX peak reduction repeated, both API responses agreed and tracked provider bytes returned to zero. Compare each configuration to its own control because local performance varied between trials.

## Version 0.12.0 results

The Linux and Windows jobs in the [source build](https://github.com/andoma93/Ramo/actions/runs/52132055420) passed. Their archives matched the workflow digests and contained the platform icons and the in-app mark. The macOS CI job was still queued at publication. The local macOS app showed the trust confirmation and the default **Stay connected if trusted** option. The reviewer cancelled both screens without granting access to a real device.

All seven public [release files](https://github.com/andoma93/Ramo/releases/tag/v0.12.0) matched their local copies. Both Sparkle signatures verified against the downloaded files.

The local Apple silicon run passed the Swift model and bridge tests, 84 Go tests with the race detector, 36 Rust tests, 163 SDK tests including the native helper, and 26 desktop tests. The packaged SDK also exercised four temporary providers on the same host. The disk image was mounted read-only and checked against the build. Both the disk image and the extracted ZIP contained the new icon and in-app mark.

### Trusted computers

The [trust tests](agent/trust_test.go) cover promotion, fresh approval, matching across enabled interfaces, timed fallback, failed persistence, worker shutdown, connection loss and revocation. A real Rust worker retained a test block beyond the one-second fallback on a trusted session. An explicitly timed request from the same trusted identity still used the timed worker. The [desktop tests](macOS/Tests/ModelTests.swift) and [Tk tests](desktop/tests/) cover trust controls with synthetic identities.

The [trained-model test](agent/trained_test.go) used the installed SDK, the packaged requester and Metal helper and an isolated provider on a single M5. It paired only the temporary SDK identity, saved a trusted rule, reconstructed the provider and verified automatic approval with a two-second fallback. Uploading two complete Qwen3 layers took 4.62 seconds and transferred 701,023,232 bytes. The session continued through ten alternating pairs, a held-out prompt and a final run without the requester's original layers. Token IDs matched. The provider reported zero payload bytes after release and the test revoked the temporary rule.

These are same-host results. To validate on two devices, pair them and trust the requester, quit both apps, then reopen them. Check that sharing starts off. Enable the chosen link and offer, request another workload, verify **No time limit**, and revoke trust during work. The next request must require review. Repeat with **Stay connected if trusted** off to confirm timed expiry. Use a persistent SDK identity for tests that restart the SDK.

## Version 0.11.0 results

The Linux and Windows jobs in the [source build](https://github.com/andoma93/Ramo/actions/runs/52122926316) passed. Their archives matched the workflow digests. The following Apple silicon checks ran locally. The Swift tests, 79 Go tests under the race detector, 35 Rust tests, 161 SDK tests including the native stage checks and 23 Tk tests passed. The disk image passed verification. The update ZIP was extracted separately and its app signature was checked before the trials.

### Complete layers on one Mac

The [paired trial](MODELS.md#move-consecutive-layers-together) ran the full Qwen3-30B-A3B 4-bit checkpoint on one 24 GB M5 with 10 resident expert banks. The installed SDK and packaged native provider ran on the same host. Moving layers 0 and 1 transferred 701,023,232 bytes in 4.81 seconds. Each eight-token sample used ten calls, sending and receiving 53,248 bytes each way. Both prompts matched the local token IDs, including a separate repeat after the requester released the original layers. The provider reported zero bytes in use on release.

Across ten alternating pairs, median decode was 16.66 tokens/s locally and 16.10 with the helper. Median wall time rose from 818 to 836 ms. The helper won zero pairs. The requester's reported MLX peak fell by 669.55 MiB on the single post-release run. The two processes still shared one physical memory pool. These measurements do not predict performance on a second Mac.

In an additional test with the range changed to layers 2 through 5, the first delegated generation failed the token check with the macOS 27 arm64 requester build of MLX 0.33.0 and the provider's macOS 15 arm64 build. We discarded those timings. With both sides using the macOS 15 builds of MLX and MLX Metal 0.33.0, all ten pairs and the held-out prompt matched. That run transferred 1,402,046,464 bytes and released them all. The original single-bank mode also passed its paired regression test.

## Version 0.10.0 results

The Windows and Linux jobs in the [source build](https://github.com/andoma93/Ramo/actions/runs/52117094437) passed. Their archives matched the workflow digests. The source branch's macOS job was cancelled before it acquired a runner. The [tag workflow](https://github.com/andoma93/Ramo/actions/runs/52117447009) passed on all three platforms at the same commit, including the sandbox helper build. Both macOS packages, both portable archives, the SDK wheel, the checksum list and the signed feed were downloaded from the [release](https://github.com/andoma93/Ramo/releases/tag/v0.10.0) and compared with the originals. All five checksums and both Sparkle signatures verified. The Apple silicon build and automated tests also ran locally. A 0.9.0 development copy updated through the live feed on the M5. Installation paused during file replacement, then relaunched build 11. The installed app, agent, storage worker and expert executable matched the update archive byte for byte.

The [memory regression tests](agent/hardware/native_darwin_test.go) cover Mach statistics records shorter than the build SDK's current structure. A complete prefix through the file-backed page count is sufficient. An incomplete prefix still stops sharing. The [budget tests](agent/budget_test.go) check an unavailable reading, a 2 GiB reserve, a one-MiB margin, and elevated pressure on a simulated 16 GiB Mac. With 6 GiB available and normal pressure the ceiling is 4 GiB. The [Swift tests](macOS/Tests/ModelTests.swift) check the corresponding controls and a small approval.

The Apple silicon build passed the native Swift tests, 75 Go tests with the race detector, 35 Rust tests, 151 SDK tests including the native helper, and 23 Tk tests. The packaged Rust worker passed the two-provider revocation test. The Mac disk image was mounted read-only and compared with the build. The update ZIP was extracted separately for the tests below.

The nested helper had only the App Sandbox entitlement. A local runtime check on the running process reported an active sandbox and denied network access in both directions. The [native helper tests](sdk/tests/test_native_expert.py) used empty process environments, verified byte-for-byte output against the Python reference on a generated bank, repeated release and reload, and exercised invalid frames, tensors and routes. Set `RAMO_TEST_EXPERT` to the absolute path of `Contents/Helpers/RamoExpert.app/Contents/MacOS/ramo-expert` inside the built app to enable the tests on an Apple silicon Mac with Metal and the reference MLX environment.

The full Qwen3 trial used the installed SDK, the packaged agent and the sandboxed helper on **one M5**. All 48 layers participated with 10 resident expert banks. Layer zero uploaded 324 MiB once in 2.20 seconds. Median decode was 16.18 tokens/s locally and 16.26 tokens/s with the helper. Five of ten alternating pairs favored the helper. Output IDs matched on both prompts and the provider released all logical bytes. Removing the requester's copy reduced peak MLX allocation by 324 MiB. This result measures functional equivalence on those inputs and no consistent latency advantage. See the [reproduction steps](MODELS.md#reproduce-the-storage-test).

### Two Macs over Wi-Fi

On a 16 GiB Apple silicon provider, version 0.9.0 had refused even 1 MiB despite normal memory pressure. A separate local replay gave both agents the same plausible memory counters and a shorter Mach reply. Version 0.9.0 reproduced the zero limit. Version 0.10.0 retained the 2 GiB reserve and verified 1, 4 and 384 MiB in separate loopback sessions. The replay simulates an older kernel response. It does not record the word count returned on the second Mac.

After the update the owner confirmed at least 384 MiB available to share. A 24 GB M5 requester checked the provider's full fingerprint before requesting temporary storage from the 16 GB M2 Pro. The owner granted one session. Three 4 MiB blocks were written and read back sequentially, verified byte for byte and released individually. Median write throughput was 4.51 MiB/s and median read throughput was 4.46 MiB/s. The selected Wi-Fi route reported 11.21 ms median round-trip time and 20.81 ms p95 over 21 samples. The requester closed with no outstanding grant. This run covers one-time memory access. Saved access, restart and mid-transfer revocation still need a separate physical test.

A separate [paired Qwen3 run](MODELS.md#qwen3-computation-over-wi-fi) verified the same provider fingerprint and received a one-time 384 MiB compute grant. The requester used the release SDK's comparison routine with a temporary identity and a preverified provider. The bundled helper evaluated layer-zero experts on the M2 Pro. All ten local controls made zero peer calls. Each corresponding delegated generation made ten calls. Both prompts matched the local token IDs, including the final repeat after releasing the local bank. The requester checked the selected route, verified the 324 MiB allocation and its release, and closed with zero active grant bytes. Sampled memory pressure on the M5 stayed normal.

## Version 0.9.0 results

The Linux x64 and Windows x64 jobs in the [source workflow](https://github.com/andoma93/Ramo/actions/runs/52114928778) passed. Both portable archives matched their workflow digests. All seven [release files](https://github.com/andoma93/Ramo/releases/tag/v0.9.0) were downloaded again and compared byte for byte. All five package checksums and both Sparkle signatures passed. All 17 SDK modules matched the source files. The packaged Rust worker passed the two-provider test and both model trials were repeated with the installed wheel and the agent from the Mac update archive.

Local Apple silicon checks passed the Swift suite, 71 Go tests with the race detector, 35 Rust tests, 148 SDK tests with MLX and 23 Tk desktop tests. A second SDK run without MLX ran 142 tests with the optional Metal class skipped.

The [two-provider integration test](agent/trial_test.go) uses temporary identities, a temporary decision file, TLS over loopback and separate Rust processes. It verifies one-time access, saves a rule, starts a new provider from the same identity and reloads that rule. A 64 MiB block was fully verified with an independent 8 MiB block on a second provider. In one run the first worker reported 66.38 MiB resident. After release the empty worker was replaced. The test then revoked a transfer with 1 MiB acknowledged and a further 128 KiB of a frame written. It observed shutdown in 4.54 ms in that run. The next request needed manual approval, the other provider's 8 MiB still matched, and all grants ended. This timing is a single software observation on one computer.

To repeat, build the release worker, export `RAMO_WORKER` pointing to it and run `go test -count=1 -run '^TestTrialSavedAccessAndRevocation$' -v .` from `agent`. For an actual link use the [guided trial](sdk/PEER_TRIAL.md). A Wi-Fi provider was discovered and a temporary request ended before approval. No data was transferred on that link in this trial. The physical restart and revocation sequence remains open.

The [paired MLX test](MODELS.md#paired-placements-on-one-mac) passed with both the generated fixture and all 48 layers of Qwen3-30B-A3B on one Mac. The [GGUF hardware trial](RESOURCES.md#cpu-and-metal-trial) passed with 0, 18 and 37 GPU layers. Separate MLX devices, Thunderbolt, a physical RX 580 and its sensors remain unverified.

## Version 0.8.0 results

The [source workflow](https://github.com/andoma93/Ramo/actions/runs/52105285479) passed on Apple silicon, Linux x64 and Windows x64. Both portable archives matched their workflow digests. All seven [release files](https://github.com/andoma93/Ramo/releases/tag/v0.8.0) were downloaded again and compared byte for byte. All five package checksums and both Sparkle signatures passed. The 14 Python modules in the public wheel matched the source files.

A temporary copy of 0.7.0 found the public update and installed it using **Install and Relaunch**. It reopened as 0.8.0 build 9 with browsing and offering off. All three executables matched the public ZIP. The updated Mac app accepted a 4 GiB limit and returned to 1 GiB without enabling the network. The Mac app is ad hoc signed and has no Apple notarization. This exercise used the manual update action. Unattended installation on a second Mac remains untested.

The Apple silicon build passed the native Swift tests, 69 Go tests with the race detector, 35 Rust tests, 118 SDK tests with MLX installed and 23 Tk desktop tests. A separate SDK run without MLX ran 112 tests and skipped the optional Metal class. The Swift suite round-tripped every whole MiB value from 1 through 65,536 in both units. The Mac app showed all three risk levels with sharing off. Tests used temporary identities for persistent approval, restart, a second grant, revocation and write failure recovery.

On a single M5 the [resource tests](RESOURCES.md#measurements) include complete 1,280 MiB and 4,096 MiB transfers and a ten-pair comparison of CPU and Metal work. The installed wheel repeated the comparison for three pairs with matching tokens. All three favored concurrent requests. One of eight varied prompts produced different CPU and Metal token IDs. Ramo stopped without ranking that batch. The packaged agent and storage worker also passed a same-host MLX run with a small generated expert bank, a second prompt and a zero-byte release check.

To repeat the large loopback test, build the release worker, set `RAMO_WORKER` to the executable and run `RAMO_TEST_LARGE=1 go test -count=1 -run '^TestLargeGrantRoundTrip$' -v -timeout 3m .` from `agent` on a Mac with sufficient free memory. For the 4 GiB run, the same test used 4096 in place of 1280 in a temporary copy of the test file. This test writes real data. Skip it on a busy machine. Pressure interruptions in the automated suite use controlled inputs. Physical pressure, persistent permissions between separate computers, discrete GPU memory and a second Mac running MLX are still unverified.

## Version 0.7.0 results

The [source workflow](https://github.com/andoma93/Ramo/actions/runs/52102225336) passed on Apple silicon, Linux x64 and Windows x64. Both portable archives matched their workflow digests. All seven [release files](https://github.com/andoma93/Ramo/releases/tag/v0.7.0) were downloaded again and compared byte for byte. The five packages passed the published checksum checks and Sparkle verified both the feed and the update ZIP. A temporary copy of 0.6.0 found the public update, installed it and relaunched into 0.7.0 build 8 with browsing and offering off. The three installed executables matched the public ZIP. The Mac app is ad hoc signed and has no Apple notarization.

The Apple silicon build passed the native Swift tests, 56 Go tests under the race detector, 33 Rust tests, 95 SDK tests with MLX installed and 15 Tk desktop tests. Without the optional MLX dependencies, 88 SDK tests passed and the Metal test class was skipped. The tiny generated bank matched the reference MLX expert output byte for byte with both one and 32 input rows. The installed wheel passed [all four same-host plans](MODELS.md#four-plans-on-one-mac-070) with the full Qwen3 checkpoint including a second prompt and a zero-byte release check.

The [physical Wi-Fi comparison](MODELS.md#two-macs-over-wi-fi) used a real Qwen3 checkpoint on an M5 and application storage on an M2 Pro. The request used a temporary SDK identity and the provider granted one session. The requester selected the single owner-identified advertisement without an independent comparison of the full provider fingerprint. Only public model weights and test inputs were used. This run measures the storage path. It does not validate the full pairing procedure, physical MLX execution on the lender, or throughput over Thunderbolt.

## Version 0.6.0 results

The [0.6.0 release](https://github.com/andoma93/Ramo/releases/tag/v0.6.0) includes a DMG, signed Sparkle update, Linux and Windows archives, an SDK wheel and checksums. The [source build](https://github.com/andoma93/Ramo/actions/runs/52098506170) passed Linux and Windows x64 CI, including packaged UI smoke tests. Both archives matched the checksums reported by the workflow.

The local Apple silicon build passed the native Swift tests, 47 Go tests under the race detector, 33 Rust tests, 51 Python SDK tests and 15 Tk desktop tests. The new SDK tests include missing permissions, invalid model options, a failed quota check, truncated uploads, a changed expert record, revocation, timeout and worker cleanup. For the [trained model comparison](MODELS.md#measurements) the installed wheel and the agent and storage worker from the Mac update archive ran with a temporary provider on one M5. This covers the v3 data path on one host.

The native Mac window generated 32 tokens each with Qwen3-4B 4-bit and streamed Qwen3-30B-A3B 4-bit MLX checkpoints. [First-generation timings](MODELS.md#first-generation-and-repeated-use) varied considerably. The same desktop entry point produced matching 12-token text on Metal and on CPU with a temporary F16 GGUF expanded from those weights. This is a functional check. Performance comparisons between different model formats require separate trials. The initial test environment referenced dependencies outside its selected folder and stalled. Stopping it and choosing a self-contained virtual environment worked.

Two additional local 128-token runs with the streamed Qwen3-30B-A3B checkpoint matched all 256 recorded greedy MLX-LM reference IDs. The input lengths were 126 and 265 tokens. Shortening the prefill chunks in development changed the first response at token 54. The released adapter uses the standard MLX-LM prefill size and limits the allocator cache in streaming mode. Neither these local checks nor the short peer comparison establish equivalence for arbitrary inputs.

## Version 0.5.0 results

The [release workflow](https://github.com/andoma93/Ramo/actions/runs/52095706467) passed on Linux and Windows x64, including a real local prediction and scheduled batch with the built agent, plus smoke tests of the packaged desktop UI. The Mac build passed local Swift controls and bridge tests, 47 Go tests with the race detector, 33 Rust tests, 25 SDK tests and 15 Tk desktop tests. A separate multicast test verified mutual discovery, a 1 MiB round trip and withdrawal on the same host.

A 0.5.0 client with 0.4.0 providers and a 0.4.0 client with 0.5.0 providers each completed two 1 MiB block round trips, seven CPU benchmark modes and a revocation test on a single Mac. The newer client recognized three-sample legacy route measurements and correctly reported no provider hardware summary from 0.4.0.

The [package exercise](SCHEDULING.md#same-host-results) used the installed SDK wheel, the Mac update archive and four test providers on one M5. It verified three blocks and 480 independent jobs. After revocation, the two surviving blocks and both compute leases still worked. Separate tests cover consent, hardware field filtering, legacy echoes, expired routes, permissions, quotas, timing expiry, queue selection, job order and local-only operation. Route comparisons between distinct computers remain open.

## Version 0.4.0 results

The [0.4.0 release](https://github.com/andoma93/Ramo/releases/tag/v0.4.0) includes the Mac DMG and Sparkle update, Linux and Windows packages and a Python wheel. On the [release commit](https://github.com/andoma93/Ramo/actions/runs/52093353560), Linux and Windows passed the Rust, Go and SDK suites, a CPU prediction with the built agent, packaging and desktop smoke checks. The Mac results below come from a local Apple silicon build.

For a separate package check, an isolated Python environment ran the installed wheel and the agent from the Mac update ZIP. Three temporary providers ran on the **same Mac** with the Wi-Fi interface selected. The client discovered all three, accepted two storage grants totaling 384 MiB and a separate 16 MiB CPU grant, checked 1 MiB per storage provider and verified all seven model plans. After one storage revocation, the other provider was still readable and CPU predictions still matched. Every lease closed. This exercise used in-process test providers with disposable identities and a real private SDK command channel.

The [capacity and placement measurements](BENCHMARKS.md) used local processes. The Go suite includes the actual Python client talking over private pipes to a test agent, two real TLS connections and two Rust workers. Discovery and the interface inventory are synthetic in that test. It checks a reduced offer, writes a multi-chunk block to each provider and verifies the surviving grant after one revocation. Another test simulates interface removal while the remaining TLS session continues. The opt-in Wi-Fi test on a single Mac confirmed mutual discovery, a 1 MiB round trip and withdrawal with protocol v3.

Local checks also covered the SDK, Swift consent and session controls, Tk UI smoke test, separate CPU subprocesses, revocation during compute, exact model comparisons and the [optional local backends](backends/README.md). See the [physical run sheet](#physical-run-sheet) before claiming cross-device support.

## Version 0.3.0 results

The [release build checks](https://github.com/andoma93/Ramo/actions/runs/52090039584) passed for Apple silicon macOS, Ubuntu x64 and Windows x64. All three ran the Rust tests and Go peer suite using a real local worker. The Linux and Windows archives passed the synthetic desktop smoke tests. The native Mac client also ran on a development Mac with its protected identity and a separate temporary local provider.

| Same-host run | Written | Read and compared | Elapsed | Live allocation afterward |
| --- | ---: | ---: | ---: | ---: |
| Desktop test 1 | 256 MiB | 256 MiB | 0.65 s | 0 bytes |
| Desktop test 2, same permission | 256 MiB | 256 MiB | 0.66 s | 0 bytes |

Both endpoints used the Wi-Fi interface on **one computer**. These measurements include generation, transfer, comparison, release and worker replacement. They cannot predict over-the-air throughput. Forgetting the temporary provider ended the session. A separate race-detector run covered bidirectional discovery and withdrawal.

## Run the checks

From the repository root, use stable Rust and Go 1.26 or later. Download Go modules once before going offline. The desktop integration tests require the release worker. Omitting `RAMO_WORKER` skips those tests. See [the workflow](.github/workflows/desktop.yml) for Windows paths.

```sh
python3 -B -m unittest discover -s sdk/tests -v
python3 -B -m unittest discover -s desktop/tests -v
cargo test --locked --offline
cargo build --release --locked --offline --bin ramo-worker
export RAMO_WORKER="$PWD/target/release/ramo-worker"
(cd agent && go mod download && go mod verify && go vet ./... && go test -count=1 -v ./...)
```

On macOS run `sh macOS/test.sh` too. On a trusted link only, set `RAMO_TEST_LINK` to its local interface name and repeat the Go tests. The opt-in test offers two temporary peers for a short time and accepts only its own verified test identities. Use `go test -race -count=1 ./...` in `agent` for race detection with a supported native compiler.

The integration suite transfers 256 MiB over TLS and compares every byte. It checks read-before-commit, one byte over quota, closing twice, interrupted writes, worker loss, reduced offers, changed certificates, stale consent, forgetting, blocking and independent revocation. When the live payload falls to zero the test also checks that the original large worker exited. Observe the worker separately in the operating system's process monitor. A process allocator may keep freed pages resident until exit.

## Physical run sheet

1. Install the same build on both machines. Disconnect internet access while preserving the local link. Start with discovery and offering off.
2. Follow the [demo](README.md#desktop-demo). Decline once. Ignore a second request for 60 seconds. Check that the old notification cannot approve a new one. Check blocked and forgotten identities. Repeat with notifications disabled.
3. Try a reduced offer, then 256 MiB for 600 seconds. Compare the full fingerprints both ways. Record the selected link, probe results, elapsed time, verified bytes and resident memory before, during and after release. Repeat with each link forced and with two links enabled.
4. Grant access in both directions. Stop one transfer partway through and verify the other direction still works. Reconnect and confirm that a fresh request is required.
5. Test cancellation, unplug, lock, sleep, wake and pressure separately. Confirm release within 15 seconds of detected loss. A reset may stop both directions. No setting should silently restore a grant.
6. Repeat in reverse and with manual IPv4 and scoped IPv6 entry. Record OS, app version, link type, requested and final limits, success or failure, and time to release. Exclude machine names, user paths, addresses, fingerprints and payloads from shared reports.
