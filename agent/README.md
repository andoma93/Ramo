# Ramo protocol v3

**Developer preview 0.39.0.** Upgrade both peers and use a matching local agent and SDK. Protocol v2 peers from 0.3.x cannot join a v3 session. Open-ended sessions, the optional `qwen` and `stage` workloads and grants above 1 GiB require support on both v3 peers. Use trusted links, non-sensitive inputs and weights you have permission to share.

## Local callers

The SwiftUI and Tk apps each launch a desktop agent. [models.go](models.go) defines the newline-delimited JSON commands and snapshots exchanged over inherited standard streams. A persistent desktop runs discovery and sharing together on selected local networks. Each host can coordinate its own requests and lend resources to another coordinator. The desktop agent supports one incoming request or grant and up to eight outgoing providers. The provider can approve one request, save a limited permission or trust a computer for all current workloads.

The desktop tags each local `configure` or `reset` command with an increasing positive `configID`. Snapshots echo the last processed ID so the UI can ignore earlier network settings. An acknowledgement indicates that the agent processed the command. The new snapshot supplies the actual enabled links, sharing state and limit.

The [Python SDK and CLI](../sdk/) start a fresh outbound-only child for each caller. The default `ramo-agent --sdk` generates a temporary identity in memory. Closing the pipe ends all of that caller's sessions. There is no local HTTP service or operation to attach to another caller's grant.

`Client(persistent=True)` launches `ramo-agent --sdk-computer`. This relay uses an account-private Unix-domain socket to the open [desktop agent](sdk_identity.go). It never loads a key or falls back to another identity. Only the desktop can send `setSDK` with its own `fingerprint` and an explicit `sdkEnabled` boolean. Local consent is off initially. Enabling it lets programs under the same OS account request resources as this computer. The saved choice is bound to the local fingerprint.

The desktop reports `sdkEnabled` and `sdkActive` separately. The bridge accepts up to eight connections while browsing on selected networks with current pairing decisions. Each connection gets a fresh outbound engine inside the desktop agent. Only paired, unblocked certificates can complete TLS on permitted network adapters. An active named cluster further restricts the integrated SDK to trusted members. The SDK sees its own sessions and `callerPersistent=true`, `sdkComputer=true` and `supportsReconnect=true`. The desktop `persistent` flag stays false, `known` is empty and no private key crosses the socket. Only the desktop retains control of network defaults, incoming offers and pairing decisions. Any change to the set of paired or blocked devices refreshes the bridge and disconnects its clients. Disabling the SDK, changing the network selection, stopping browsing or quitting closes integrated sessions. No SDK TCP port is opened.

[SDK commands](sdk.go) use strictly increasing positive sequence numbers. Each command receives a matching reply with the current screen, an error string and any result fields. The SDK polls with `snapshot` for revocation, expiry and link loss. It retires stale handles using the current outgoing sessions and the agent's recorded end reasons. The agent bounds input lines at 384 KiB. The Python client bounds replies at 1 MiB. Binary block payloads and expert packet bodies are base64 on these local JSON pipes only.

| Workload | Permitted operation | Consent |
| --- | --- | --- |
| Empty string | Desktop synthetic memory test | Memory and duration |
| `blocks` | SDK allocation, sequential write, read and release | Application data, memory and duration |
| `moe` | Fixed CPU predictions, independent jobs or pairwise benchmark | Model, CPU, quota, duration and any requested adaptive placement |
| `qwen` | Evaluate one uploaded 4-bit MLX expert bank at a time | Model, CPU, Metal GPU, at least 384 MiB and duration. Adaptive placement disabled |
| `catalog` | Load pinned experts or run a supported generation stage from local files | Trusted open-ended grant, separate provider permission for the revision, supported GPU and the operation’s minimum memory |
| `stage` | Run one to four consecutive Qwen3 decoder layers with attention, routing and a KV cache | Separate model, CPU and Metal GPU approval, at least 448 MiB and duration. Adaptive placement disabled |

Each grant has one workload. GPU workloads include `qwen`, `stage` and `catalog`. A one-time or limited approval for `qwen` cannot authorize `stage` or vice versa. Trusting a computer allows separate requests for both. The SDK also exposes a local prediction with separate model and CPU consent and no peer connection.

The [trained model client](../MODELS.md) supports three ways to share Qwen3 weights.

- `LocalModel.experts` uses `blocks`. The provider stores opaque bytes. The requester verifies the records, optionally caches or prefetches them and runs the layer locally. These policies use the existing read operation and require no provider-side Python process.
- `LocalModel.remote_experts` uses `qwen`. The requester must explicitly enable sharing both weights and activations. It uploads the bank once, keeps routing local and sends the selected IDs, routing scores and activations for each evaluation. The provider returns the weighted layer output. The SDK keeps prompt text local, but the derived inputs can reveal private information.
- `LocalModel.remote_stage` uses `stage`. The requester shares complete layers and their input activations. The provider can inspect these weights, activations and the resulting attention cache. It performs routing inside the uploaded layers and returns the final hidden states. Treat the derived data as sensitive.

## Discovery

On each selected link a provider publishes `_ramo._tcp` with a temporary alias, a service port and these DNS-SD TXT fields. They are visible to other computers on the link before pairing. The agent sends no fingerprint, account name, trust decision, memory amount or model list.

| TXT field | Local peer JSON | Example | Meaning |
| --- | --- | --- | --- |
| `run` | `id` | 32 uppercase hexadecimal characters | Temporary ID used to group routes |
| `v` | `protocolVersion` | `3` | Wire revision, also checked by TLS |
| `app` | `appVersion` | `0.39.0` | Ramo release bundled with the provider agent |
| `os` | `os` | `macOS` | macOS, Linux or Windows |
| `osv` | `osVersion` | `27.0` | Coarse macOS product, Linux kernel or Windows release when available |

These are unverified display hints. Missing or invalid optional fields stay absent in the snapshot. Earlier providers advertising only `run` and `v=3` remain eligible. The agent drops records with a missing, invalid or ambiguous run ID or protocol number. A different valid protocol number remains visible with `compatible=false`. The app version has no bearing on protocol compatibility. Support for a particular workload is negotiated separately.

`available` means the agent still has a route. Each announcement expires locally after 13 seconds with another 20 seconds of offline visibility. A discovered request requires both `available` and `compatible`. Manual entry on a selected private or link-local subnet skips DNS-SD. TLS always verifies the protocol and identity before access.

## Network settings on relaunch

A persistent desktop sends `restore` once before any configuration or reset. A first launch can select eligible local interfaces. Matching saved links with either role enabled now run both roles. Deselecting a link or explicitly resetting with `saveSettings=true` persists the change. A safety reset preserves saved choices.

The private [network settings](preferences.go) bind selected network digests to the local identity. The digest includes the adapter name, hardware address and masked private subnets. Link-local host addresses can change. Two LANs can share a subnet. During a five-second startup window only matching links can resume. New settings and safety resets cancel pending restoration. Quitting ends all leases.

When startup prevents restoration, a desktop `configure` command with `saveSettings=true` and a valid `risk` also enters managed mode. Only `setRisk` changes the stored level. A standalone provider that directly configures a fixed budget keeps that limit. The `serveCluster` command starts a managed provider on one selected interface without desktop browsing. The SDK cannot restore or change desktop choices.

## Named clusters and node status

The desktop saves its own label, risk, active group and up to 16 [named groups](clusters.go) with one to eight trusted fingerprints each. `setNodeName` accepts 1–32 printable characters. `saveCluster` selects the saved group. `selectCluster` changes the active group. Removing the active group with `deleteCluster` restores automatic routing across all trusted computers. Membership controls outbound cluster selection. The provider separately controls incoming access through its own approvals and trust decisions.

On a fresh authenticated TLS connection, `nodeStatus` carries the provider’s current run ID. A provider with an active offer replies to trusted requesters with `nodeStatusReply`. The [status](cluster_routes.go) includes the chosen label, OS family, available capacity in MiB, supported GPU capability and model availability flags. Busy providers report zero capacity. DNS-SD still exposes the OS family and version but omits labels, capacity and model support. Detailed memory diagnostics still require separate permission. Older peers can confirm trust through `identify` without reporting capacity.

`borrowCluster` plans a synthetic memory request across eligible online members before opening any grants. Each provider must accept the requested size and an open-ended trusted session. Failed setup closes the rest of the pending batch. After activation each grant can end independently. Cluster model generation uses one compatible provider per request. A named cluster also scopes OpenCode and the integrated SDK.

## Identity and approval

The desktop agent creates a local Ed25519 key and a self-issued certificate. [go-keyring](https://github.com/zalando/go-keyring) uses Keychain, Secret Service or Windows Credential Manager. If protected storage fails, the desktop identity is temporary and pairing decisions apply only until exit. A new key requires another comparison. Blocking cannot stop a device from generating a new identity.

1. Review the selected interfaces on both computers. Choose a compatible [discovered peer](#discovery) or enter an address manually.
2. Both peers present certificates in [Go TLS](https://pkg.go.dev/crypto/tls#Config) with TLS 1.3, ALPN `ramo/3` and resumption disabled. An explicit verifier checks the self-signature, lifetime, key type and protocol. A certificate proves control of a key. The owners establish who holds it by comparing the full SHA-256 certificate fingerprints on the two screens. The UI never grants permission through an alert.
3. Identify each candidate route. Refuse mixed certificates. Confirm the provider before opening a fresh pinned control connection. The provider has one incoming slot, prompts at most once every three seconds, checks the request ID again at decision time and may lower either limit. The requester must accept changed limits. Each review has a 60-second deadline. A stale local action cannot accept another request.
4. The provider checks the final terms, starts the matching worker and checks readiness before acknowledging. Memory workers start empty. A timed lease lasts at most 600 seconds including worker startup. The requester starts counting when it sends `accept` and the provider when it receives `accept`. Each side enforces its own monotonic deadline. Only trusted computers can negotiate an open-ended session. Each lease needs a fresh request and either manual approval or a matching saved rule. The workload and adaptive flag must match the request. Compute peers must agree on the built-in model revision for `moe` or the corresponding layout revision for `qwen` or `stage`.
5. After the final grant the requester may use one fresh, pinned `profile` connection for a [limited profile](profile.go). The provider verifies the live grant, its wire ID and the requester's identity. An older peer can close this optional channel. The requester treats a missing profile as unknown. The local [hardware inventory](hardware/) never enters DNS-SD.
6. With one eligible interface, the [route selector](probes.go) uses the short v3 `probe` for cluster RAM, trusted SDK block and CPU jobs, and large-model generation. It also chooses the short exchange on individual links with slow connection setup. Both `probe` and `probe4` use pinned TLS and verify every echo. For a peer that lacks `probe4`, only an early close or reset before readiness allows a fresh `probe`. The provider caps recognized probes at 16 per grant. If a data TCP dial fails, the requester can select another link measured on the same grant before sending an attachment request. TLS failure or a missing attachment acknowledgement ends the attempt. See [scheduling](../SCHEDULING.md) for sampling and timing details.

### Limited access until revoked

Pairing alone never grants access. On a desktop with a persistent identity the owner can set `remember=true` on a local `allow` decision. The [rule](policy.go) takes effect after both owners accept the final terms and the worker starts successfully. There is one rule per requester certificate for the local identity. Saving another replaces it. A one-time approval leaves an existing rule unchanged.

- A new request must match the requester certificate, workload, revision, adaptive flag, model, CPU and GPU permissions and the provider's selected interface. Memory and seconds must each fit the saved per-session limits. A mismatch requires manual review.
- The provider must still have that interface selected. Profile, probe and data connections for the saved approval and its later automatic grants must use that same provider interface. The interface name alone cannot identify a trusted Wi-Fi network. Check the network before enabling it.
- The provider sees `automatic=true` on a session approved by a saved rule. The local `known[].access` view exposes only workload, adaptive flag, MiB, seconds and link. Closing the current session retains the rule. A peer can request another bounded session while sharing remains enabled. There is no cumulative time or byte allowance.
- `revokeAccess` with the certificate fingerprint removes the rule, ends that peer's incoming session and removes it from local groups. Pairing remains in place. Forgetting or blocking removes the rule and ends sessions in both directions. These actions, the saved rule and the SDK identity choice stay local.

### Trusted computers

Trust allows the verified certificate to request **all current workloads on any enabled link**, including adaptive Mini MoE, uploaded models, CPU and Metal GPU work where supported. The [fixed catalog](trust.go) binds this decision to the current revisions. The agent still checks workload permissions, platform support, the sharing limit and live memory on each request. The provider must have a selected link. Pinned models, remote updates and detailed memory diagnostics retain separate provider permissions. No session or memory contents resume automatically.

The owner can choose `remember=true` and `trust=true` on a local `allow` decision. The first grant still needs every permission for that workload. The agent saves trust after accepting the final terms and starting the worker. The desktop can also send `op=trust` with a paired, unblocked certificate fingerprint. Promotion applies to future requests and leaves the current session unchanged. Both actions require a persistent provider identity. The SDK cannot grant trust. A new trust decision replaces a limited rule for that certificate.

For broad trust, `known[].access.trusted=true`. The remaining access fields are compatibility placeholders with workload `blocks`, empty link, adaptive false and both numeric limits zero. The active session shows its actual workload and MiB. A trusted approval shows `trusted=true` even for a timed grant. Use `revokeAccess`, forget or block to withdraw trust. Closing the active lease alone leaves the permission in place.

### Open-ended sessions

Set `unlimited=true` on a local `request` or `manual` command to prefer an open-ended lease. Always supply `seconds` from 1 to 600 as the timed fallback. The review shows `requestedUnlimited`. A one-time or limited approval always uses a time limit. A trusted approval can omit clock expiry only when the requester opted in.

New agents additionally negotiate `caller-v1` in the existing `revision` field on `identify` and `identity`. Only a successful echo enables the optional `request.caller` hint. A `temporary` identity is restricted to one-time approval. The `desktop` and `sdk` labels describe the requester and confer no authority. The provider can report existing trust inside this authenticated exchange. A local desktop reconnect also requires the same paired certificate and a fresh user request with matching local request ID and terms. A trusted request over budget returns `capacity` to a supporting client without opening a new approval prompt. Older clients receive `busy`.

Ramo peer commands use the computer identity unless the operator chooses `--temporary`. An integrated SDK caller can opt in to `reconnect`. Skipping verification requires the paired fingerprint and current provider trust reported over the authenticated connection. The provider rechecks access for every request. Prior SDK-only credentials and pins are unused. Old provider grants remain bound to their previous fingerprints until revoked. No grant migrates by name, address or discovery record.

The requester probes support by sending `trust-v1` in the existing `identify.id` field. A supporting provider echoes it in `identity.id`. Without the echo the requester sends the ordinary timed v3 request. With the echo it sets `trustV1=true` on the request and includes `unlimited=true` only when requested. The provider chooses the `trusted` and `unlimited` flags in the offer. The requester echoes them on acceptance and the provider confirms them on readiness. A change to either flag after the offer ends negotiation. Older callers receive timed packets without extension fields.

When the provider reduces the requested limits, the requester sees an `offer`. Here `unlimited` describes the proposed grant and `remaining` counts down the review window. On an active open-ended grant both sides report `unlimited=true`, `remaining=0` and the original or reduced fallback seconds. The provider starts the Rust storage worker with duration `session`. Its lifetime and that of the CPU and MLX workers remain tied to the grant. Reviews, startup, operations and control heartbeats retain finite timeouts. Revocation, stop, desktop safety resets, loss of a required link, memory pressure and worker failures still end access.

### Persistence and recovery

The [private peer file](policy_store.go) in the user's configuration directory stores fingerprints, block decisions and saved permissions. The 0.10.0 provider ignores existing Qwen approvals for the Python worker and drops their old paths on the next save. The bundled helper requires fresh consent under a separate local revision. Pairings, blocked devices and unrelated permissions remain in effect.

Legacy pairing files grant no automatic access. Older agents reject the versioned format while permissions exist. Revoke saved permissions before downgrading. A separate commit marker prevents restoring an old peer file alone from restoring grants. A full backup can restore both files. Anyone controlling the local account can change them.

If saving fails, `accessError` stays visible and automatic approval pauses. The desktop still shows the previous decisions. A revocation stops the incoming session immediately. When `retryAccess` is true, use **Retry saving** before quitting. This retries outstanding removals and blocks only. Pending changes are held in memory, so a restart can bring back earlier permissions if saving never succeeds.

### Provider memory budget

From 0.31.0, [a trusted requester can ask a Mac to check for a signed update](../macOS/REMOTE_UPDATES.md). The provider must separately enable this in Settings. The integrated SDK uses a fresh authenticated connection on one paired route. The provider issues a single-use challenge before queueing a check. The desktop rechecks local permissions and reserves the restart window only while idle. There is no remote URL, version, installer or arbitrary command. Acknowledgment means queued only.

From 0.30.0 a provider can opt in to [trusted memory diagnostics](../macOS/PAIRED_BENCHMARK.md#check-a-trusted-providers-memory). The separate `capacitySnapshot` request is scoped to the current discovery run and selected link over mutually authenticated TLS. It requires the provider's saved opt-in, an active offer and existing trust in that requester. The desktop SDK checks the paired provider certificate. It never uses a manual endpoint or falls back to asking for a grant. Older or unavailable providers yield no reading. The only fields in the snapshot are `availableMiB`, `reserveMiB`, `maximumMiB`, `limitMiB` and `pressure`. They are absent from discovery and normal profile replies.

The [local budget](budget.go) reserves the larger of 512 MiB and one eighth of physical memory. The remaining headroom is capped at 65,536 MiB (64 GiB) per grant. The [managed offer](risk.go) uses 40% for `low`, 65% for `medium`, 85% for `medium-high` (default) or 100% for `high`, rounded down to whole MiB. Risk changes affect future grants. An active worker remains bounded by its original grant and memory safety checks.

Use `cluster.capacityMiB` for current desktop availability. Legacy settings and diagnostics require a positive `limit`, even when no new grant fits. A value of 1 MiB cannot override zero live capacity.

When the maximum is zero, the local snapshot reports `budget.pauseReason`. A value of `unavailable` means the agent has no positive availability estimate. A value of `reserve` means the estimate is at or below the host reserve. A value of `pressure` means the agent has paused grants following a pressure signal despite apparent headroom. New grants require a fresh positive budget.

Only the provider sees `workerRSSBytes` in the local desktop snapshot. It samples the current resident set of the supervised worker at most once per second. It omits missing readings and clears them on worker replacement. The number can include shared pages and runtime overhead. It is independent of the grant size. No PID or RSS value enters discovery or the peer protocol.

The desktop receives refreshed estimates about once per second. The provider checks current availability on each manual or automatic approval, at acceptance and after worker startup. Low memory or a pressure signal stops new grants. Three consecutive low readings, or a single reading below half the reserve, end an active incoming grant. The memory worker also checks headroom before allocations and periodically during uploads. These checks reduce risk. A quota measures payload bytes and cannot cap total process or accelerator memory.

## Frames and lifecycle

A two-byte big-endian size precedes each control JSON object, capped at 1,024 bytes. Operations are `identify`, `identity`, `request`, `offer`, `accept`, `ready`, `busy`, `ping` and `closed`. After approval, `profile`, `probe4`, `probe` and `data` start separate TLS connections. The provider checks the approved peer certificate, current request ID, deadline and allowed link. Only one data connection may attach. A lost control connection ends access even if a different link carries the data. Two-second heartbeats have a nine-second read timeout. The affected lease closes on detected loss, with no silent failover or renewal.

### Memory frames

For storage grants the data channel uses the same fixed-size binary headers as the local [Rust worker](../src/worker.rs). A request is one opcode and three big-endian unsigned 64-bit fields for block ID, offset and size. Unused fields are zero. Positive block IDs increase within the lease. A response is one status byte and a big-endian 64-bit allocated-byte count. A failed operation never returns payload bytes.

| Opcode | Action | Payload |
| --- | --- | --- |
| 1 | Allocate up to the approved quota | None |
| 2 | Append at the exact next offset | 1–262,144 request bytes |
| 3 | Read a published range | 1–262,144 response bytes on success |
| 4 | Release or cancel the block | None |
| 5 | Inspect usage | None |
| 6 | Close the worker | Private local pipe only |

Status values are 0 for success, 1 for invalid or disallowed requests, 2 for capacity, 3 for incomplete data and 4 for expiry. Each operation waits for its reply. A block is immutable once fully written. Incomplete writes count against the budget. A grant permits up to 256 live blocks within its approved payload quota. Transfers use bounded staging buffers.

When the last block of a store that reached 64 MiB is released, the supervisor retires that process and checks a fresh empty worker before responding. The deadline and used block IDs carry over. A worker crash ends permission. There is no crash recovery of private data.

### CPU frames

[compute.go](compute.go) launches the agent executable in a separate `--inference-worker` process with fixed or adaptive permission. Its private worker pipe and the compute data channel use a distinct frame marker (`0xa3`), a two-byte big-endian size and at most 8,192 bytes of typed JSON. Unknown fields and invalid numerical inputs are rejected. The worker accepts only the operations in [machine.go](inference/machine.go). There is no command, script, arbitrary model path or relay operation.

The model requires at least 16 MiB. The child uses a Go runtime memory target of 16 MiB and sets `GOMAXPROCS` to one. The target is a soft runtime limit. It does not bound process RSS. Closing the session cancels the supervised worker.

- **Prediction** takes 1–64 integer IDs in the range 0–63 and returns one next-ID prediction for every supplied prefix. Independent full evaluations can expose the token IDs to the provider.
- **Whole-layer and expert splits** send 32-element activation vectors to the provider. They return layer output or expert contributions plus routing information. The coordinator combines the expert results in router order. Activations can carry information about the input.
- **Adaptive placement** permits one reassignment of a four-plus-four expert split per trial. After eight prompt prefixes, the planner uses prior expert selections and measured waiting time to estimate savings. Both workers regenerate assigned experts locally from deterministic seeds. No trained weight transfer is measured.

The [benchmark](inference/benchmark.go) checks router outputs and scores against the unsplit local reference. See [measurements and limitations](../BENCHMARKS.md). The optional [backend checks](../backends/README.md) run separately from protocol v3.

### Qwen3 helper and shared transport

Only the SDK or its CLI can request `qwen` or `stage`. The provider requires the complete Ramo app on an Apple silicon Mac with Metal and macOS 15 or later. All `request`, `offer`, `accept` and `ready` packets must carry the selected workload and its exact revision, with `model=true`, `cpu=true`, `gpu=true` and `adaptive=false`. A revision identifies a binary layout. It cannot establish the provenance of uploaded weights. Like `moe`, both workloads favor the lowest sum of median and p95 round-trip times among verified links.

The requester uses the Python SDK, MLX and a local checkpoint. The provider needs only the desktop app. The owner reviews the requested computation and authorizes the uploaded weights, CPU and Metal GPU. The [agent](expert.go) starts the nested helper at `Ramo.app/Contents/Helpers/RamoExpert.app/Contents/MacOS/ramo-expert` with no arguments, an empty environment and private pipes. Neither the requester nor a local approval command can supply a path. The [provider](expert_darwin_arm64.go) checks for a local executable and rejects symlinks. A missing helper prevents Qwen3 grants. Storage remains available.

The [native MLX worker](../macOS/ExpertWorker/main.cpp) has 30 seconds to send a single unframed `0x01` on its private pipe before the agent acknowledges readiness. Startup counts against the lease. Subsequent requests and replies on both the worker pipe and TLS data channel have a one-byte marker `0xa7`, a four-byte big-endian unsigned body length and a body of 1–262,145 bytes. The local SDK operation `expert` carries only the body in `data`. Each request waits for its reply.

The provider rechecks access and memory before initialization, at the first and last chunks and during uploads after 32 MiB or one second, whichever comes first. The check accounts for remaining weight bytes and the reserved margin. A malformed frame, unexpected transition, bad reply or worker failure ends the grant. Each worker exchange has a 25-second timeout. The provider allows idle time up to expiry and bounds each incoming frame to nine seconds after its first byte. Revocation, expiry or connection loss cancels the supervised process, including during startup.

### Qwen3 expert frames

The `qwen` grant requires revision `qwen3-mlx-q4-v1` and at least 384 MiB. Its wire layout remains compatible with requests from SDK 0.9.0. A larger grant still permits only one fixed bank at a time.

| [Layout](../sdk/ramo/_expert_wire.py) | Experts | Width W | Inner width | Top K | Bank bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 · Test fixture | 8 | 128 | 128 | 2 | 221,184 |
| 2 · Qwen3 MoE | 128 | 2,048 | 768 | 8 | 339,738,624 |

| First body byte | Remaining request body | Successful reply body |
| --- | --- | --- |
| `0x01` Initialize | One layout byte, only when empty | `0x01` |
| `0x02` Append | Exactly the next `min(262144, remaining)` bank bytes | `0x01` |
| `0x03` Evaluate | One row-count byte R from 1 to 32, then `R × (2W + 3K)` bytes | `0x01` followed by `R × W` BF16 values |
| `0x07` Timed evaluation | Same input as `0x03`, only for an explicitly profiled Qwen bank | `0x01`, provider duration in nanoseconds, then the ordinary BF16 output |
| `0x04` Release | Empty | `0x01` |

Timed evaluation requires support on both agents (0.26.0). The provider sends the unmodified `0x03` operation to the native helper and measures its full request and reply, including local IPC. The requester measures the enclosing socket write and read and inserts that duration after the provider duration in its local SDK reply only. Durations are unsigned 64-bit big-endian integers from independent monotonic clocks. A provider duration must be positive, no greater than the helper deadline and no greater than the socket duration. The SDK removes both fields before validating the BF16 output. Subtracting these durations estimates transport and agent overhead, including TLS and scheduling. An older agent rejects the new operation. Ordinary inference keeps using `0x03`. Neither operation can change the bank layout, policy or grant.

The bank contains `gate_proj`, `up_proj` and `down_proj` in order. Each projection contains packed 4-bit weights in 32-bit words, then BF16 scales and biases for groups of 64. Each tensor spans all experts. Evaluation sends three contiguous arrays in order, first the R × W BF16 activations, then the R × K one-byte expert IDs, then the R × K BF16 routing scores. All multibyte tensor values are little-endian. The worker checks finite BF16 values, distinct in-range IDs per row and normalized scores. It reduces contributions in the supplied slot order.

Initialization reserves the full bank in `used`, including during upload. Evaluation and release require a complete bank. Release returns `used` to zero and allows another initialization. Runtime memory, Metal allocations and staging buffers can raise process memory above the payload quota. The [SDK counters](../sdk/ramo/_remote.py) measure tensor payload bytes and evaluation round trips. The latter include the agent and transport time.

### Qwen3 decoder stage frames

The `stage` grant requires revision `qwen3-stage-q4-v1`. Its approved limit determines how many complete layers the requester may initialize together. The count is chosen at initialization. Approval covers any smaller count within the same grant. The provider’s current capacity must cover the selected depth.

| Layers | Minimum grant (MiB) | Weight bytes charged to `used` |
| ---: | ---: | ---: |
| 1 | 448 | 350,511,616 |
| 2 | 768 | 701,023,232 |
| 3 | 1,120 | 1,051,534,848 |
| 4 | 1,440 | 1,402,046,464 |

| First body byte | Remaining request body | Successful reply body |
| --- | --- | --- |
| `0x05` Initialize | One byte with the layer count, only when empty | `0x01` |
| `0x02` Append | Exactly the next `min(262144, remaining)` bytes | `0x01` |
| `0x06` Evaluate | One row-count byte R from 1 to 32, a two-byte big-endian position, then R × 4,096 bytes | `0x01` followed by R × 4,096 bytes |
| `0x04` Release | Empty | `0x01` |

The [layer layout](../sdk/ramo/_expert_wire.py) starts with four BF16 normalization tensors, followed by the quantized query, key, value, output and router projections, then the 128-expert bank. Send all layers in decoder order as one byte stream. Chunks can cross tensor and layer boundaries. The full weight reservation appears at initialization. The minimum grant also allows room for the KV cache. Runtime and Metal overhead can raise process memory above the grant.

Evaluation and release require a complete upload. Each row holds 2,048 little-endian BF16 values in both directions. Position zero starts a new sequence and resets the attention history. Any nonzero position must equal the end of the last successful evaluation. Position plus row count cannot exceed 4,096. A release discards all layers and KV state, resets `used` to zero and permits another stage initialization. Both agents reject expert-only initialization and evaluation on this grant, and reject stage operations on an expert-only grant.

## Scheduling

### Measuring an approved stage before upload

The local SDK command `probeStage` accepts the ID of an active, empty `stage` lease. It opens the normal authenticated data connection on the selected route. `Lease.probe()` returns the selected metric from the session snapshot. This exchanges fixed test buffers without sending model data or reserving any layer bytes. The existing grant and provider worker remain active. Later calls on that connection reuse the original measurements. A failed connection attempt ends the affected grant.

The [SDK planner](../sdk/ramo/placement.py) recommends a single contiguous stage or zero remote layers. It checks the current local memory budget and the approved grant before and after route setup. It requires the 21-sample probe, applies a p95 latency ceiling and estimates upload time using the measured two-way payload rate, one reply per frame and a safety margin. These estimates exclude inference time. The weight target describes tensor bytes. Actual memory savings depend on the caller releasing its local copies.

`choose_stage` compares up to eight existing grants from one client. It favors target coverage, then lower p95 latency, shorter estimated upload time and input order. For partial fits it favors the smallest shortfall. It rechecks the winner before returning. The caller retains responsibility for all leases and for explicitly authorizing weight and activation sharing. Planning alone never asks for new permissions or starts a model upload.

For the opt-in same-host MLX trial, combine `RAMO_TEST_PLAN=stage` and `RAMO_TEST_AUTO=1` to treat `RAMO_TEST_STAGE_LAYERS` as an upper bound and target 600 MiB. The test requires a remote placement to run its paired comparison. `RAMO_TEST_TRUSTED=1` also exercises an open-ended grant with isolated test identities. Use the [model test prerequisites](../MODELS.md) and a trusted link.

### Storage and built-in CPU model

The SDK operations `place` and `schedule` are local coordinator commands. They never add a remote command to send executable code or arbitrary files. Each carries an ordered list of distinct lease IDs belonging to the caller. The agent checks purpose, permissions, liveness and state before any work. The scheduler uses the existing block and fixed-model operations. The caller selects a single provider separately for each `qwen` or `stage` lease. A caller can explicitly exclude the local worker from scheduled jobs. See [schedule.go](schedule.go) for dispatch and [scheduler/planner.go](scheduler/planner.go) for policy.

## Session loss

Losing a control or data connection ends that lease. A detected local interface loss or change of interface index or prefixes deselects the link, removes its discovery routes and cancels any in-progress connection check. Grants using that link for control or data end. Existing grants on unaffected links continue. The app does not silently select a replacement route.

Explicit network changes, **Disconnect all** or **Stop all**, and desktop safety resets on detected sleep, lock or memory pressure end all sessions in that app. Stopping sessions leaves saved rules in place. Use **Revoke access** to withdraw a saved permission.

## Scope

This prototype trusts both owners with the data their machines receive. Process separation cannot prevent OS swapping or crash dumps. Anyone controlling an endpoint may inspect data there. First-use pairing and platform protections require independent review. Use trusted links only. See [validation](../VALIDATION.md) for limitations.

## Prepared model protocol

The [cluster preview](../CLUSTER_MODELS.md) adds an optional workload on protocol v3 with revision `pinned-experts-v1`. Legacy peers cannot approve it. A trusted computer needs the provider's additional local opt-in. The desktop stores the model permission against the owner's public identity, model ID and revision. Desktop-only commands enable or disable a model, prepare it now, import a selected local folder, cancel an operation or remove the disabled model. The SDK cannot issue those commands. Only its local `prepareLocalModel` reply can include the requester's verified path.

The existing authenticated expert transport uses the following body formats. Code 1 selects Qwen3 and code 2 selects DeepSeek V2 Lite. A model header consists of an operation byte, one model byte and 20 revision bytes. The [manifest](modelstore/manifest.json) independently fixes SHA-256 for each complete asset. Normal successful replies start with byte 1.

| Operation | Request after the operation byte | Reply after success byte |
| --- | --- | --- |
| 8 | Model and revision | One status byte, 0 for unavailable, 1 for preparing or 2 for ready |
| 9 | Model and revision, then distinct pairs of one layer byte and one expert byte | Empty after reserving the selected rows |
| 10 | Count, distinct slot bytes in assignment order as requested by the router, one little-endian 2,048-element activation | One raw 4,096-byte vector per selected slot in request order |
| 3 or 7 | Existing Qwen batch format on a complete 128-slot bank | Reduced answer, with timing for operation 7 |
| 4 | Empty | Empty after releasing the selection |

The SDK requires canonical layer order for the full-bank path. For sparse evaluation it resolves coordinates to slots from one layer per call, up to eight BF16 rows on Qwen or six FP16 rows on DeepSeek. The provider reads the approved rows through verified file descriptors and streams local chunks to its bundled helper. A grant holds at most 128 Qwen or 64 DeepSeek rows. The SDK can release and reload without closing the grant. Operations for uploading weights, storage and decoder stages are rejected on this workload.

### Catalog timing and replacement

These source extensions require compatible agents and a matching sandboxed helper. Use the existing trusted catalog lease and a locally enabled revision. Operation 11 takes the same arguments as operation 10. The provider includes a big-endian unsigned 64-bit duration in nanoseconds after the success marker. The requester adds its socket duration for the SDK. Neither duration changes the row contents.

Operation 12 takes the model and revision header used by operation 9 followed by one or more byte triples in slot, layer, expert order. The request names only new coordinates and distinct occupied slots. Both agents validate against the current mapping. The provider streams the nine selected planes from verified files directly into the reserved allocation. The worker accepts only upload chunks until that operation finishes. A failed transfer ends the session. A successful response commits the new mapping on each side. See the [catalog implementation](catalog_bank.go) for slot validation and weight loading.

### Paired public benchmark

Since 0.31.0 an authorized provider can report why an active public group was rejected. The authenticated `closed` packet carries the grant ID and a fixed `qwenFailure` code. Each group has six codes, one for each of the four mismatched public lanes, one for worker failure and one for the memory guard. The requester checks the grant, order and outstanding group and renders its own message. No error strings or rejected answers cross the network. A lost control connection can still leave the reason unknown.

Starting with 0.33.0, a rejected lane may include a one-based `qwenMismatchAt` in the range 1–32. The provider compares hashes of successive prefixes only after the original full-answer check has failed. Prefix hashes are local to the agent. They never enter the worker. A missing position leaves the original failure intact. Worker and memory failures cannot include a position. Use matching agents for this diagnostic.

Operation 13 runs the [paired public benchmark](../macOS/PAIRED_BENCHMARK.md) for a single verified Qwen revision. From 0.32.0 the provider authorizes each order using its existing computer trust, including after relaunch. It requires a trusted, open-ended 4,096 MiB catalog grant from the integrated SDK, an active offer on the selected link and the enabled local model. The provider rechecks access and memory on each run. After an interruption or completion the requester can start either order in a fresh grant without a new approval.

The fixed 24-byte body contains operation 13, model 1, the 20-byte revision, one byte for the order (0 or 1) and one for the phase. Each order needs a fresh grant. Phase 0 opens an empty bank, reserves the budget and verifies the local files. Phases 1 through 3 each run the next four bundled prompts in the same process. Phase 4 releases the budget. The sequence accepts no additional data, retries, arbitrary input or changes of order. Both agents validate the sequence.

Each success begins with byte 1. Phase 0 has no payload. Each group returns four unsigned 64-bit values (first token and elapsed nanoseconds, logical KV bytes and peak bytes), followed by 128 unsigned 32-bit token IDs in lane order. Phase 4 returns seven unsigned 64-bit values (verification, setup and shutdown nanoseconds, reserve, initial and minimum headroom in MiB, peak observed bytes). All integers use big-endian encoding. Any missing reply, mismatched output, interrupted session or invalid frame invalidates the run.

### Streamed generation across two computers

Operation 14 uses a 2,048 MiB trusted catalog grant. The desktop creates an isolated outbound client with its current identity and a snapshot of eligible trusted providers in the active selection. This client has no SDK listener. Discovery provides candidate routes. TLS verifies that the peer is in the snapshot and trusts the requester. Each computer must separately enable the pinned model. No grant, model or trust settings carry over from another staged operation.

The request starts with opcode 14, model code (3 for Qwen3 Instruct 8-bit or 4 for DeepSeek V2 Lite Chat BF16), the 20-byte revision from the embedded manifest, one phase byte, one split byte and a big-endian unsigned 16-bit field. The response starts with byte 1.

| Phase | Split | Field | Request payload | Success payload |
| --- | --- | --- | --- | --- |
| 0, prepare | 0 | 0 | Empty | One status byte, 0 failed, 1 preparing, 2 Metal ready, 3 Linux Vulkan ready |
| 1, open | First remote layer, strictly inside the model | Number of initial rows that require no prediction, 0–447 | Empty | Empty |
| 2, advance | Same as open | Consecutive position from 0, below 512 | 2,048 finite BF16 values, little-endian | Little-endian uint32 token ID or all bits set for a skipped prediction |

On a Mac, the provider replaces the empty catalog worker with a supervised stage and passes read-only verified shard descriptors in manifest order. The requester runs layers before the split. Both hosts keep a separate KV cache. The requester pipelines one prompt row ahead, checks response shapes and rejects an unexpected prediction or out-of-vocabulary token. Either party can close the session. A new sequence needs a fresh grant. See [Cluster models](../CLUSTER_MODELS.md) for user-facing limits.

#### Qwen Coder conversations in the source preview

The [dedicated OpenCode profile](../integrations/opencode/QWEN_CODER.md) requires local model permission on both sides. A requester needs an explicitly selected cluster. Linux checks its own active group if one is selected. Trusted members on a selected network can receive the `qwen-coder-v1` or `qwen-coder-4-v1` capability in the authenticated status reply's `Caller` field. The separate 9B profile advertises `qwen35-9b-v1` or `qwen35-9b-4-v1` and uses its own approval file. These hints describe two or four GPU slots. Only matching profiles are eligible, and both endpoints check the model ID before the conversation is sent. Only the Mac named in the Linux permission can use this model. A missing capability leaves the local path available.

An experimental Linux 9B worker can also set `adaptive` on a `qwen35-9b-4-v1` status reply. Older coordinators still see four slots. A matching coordinator can use six for a burst of comparable long requests if the provider has allocated six contexts locally. Other profiles and platforms ignore this hint. See [Linux parallelism](../integrations/opencode/QWEN_CODER.md#experimental-linux-parallelism) for the opt-in and memory checks.

Each [conversation](coder_transport.go) uses a new mutually authenticated TLS connection. The requester sends `qwen-coder-v1` with the current provider run and exact model revision. The provider reserves a slot before replying with `coderReady` and a fresh request ID. The next frame carries that ID, a bounded text conversation and its reply limit. **The provider can read the entire assigned conversation.** No model path, runtime options or executables come from the network. The request and response each use a four-byte big-endian size followed by JSON, limited to 16 KiB and 100 KiB respectively. The provider returns a single result with usage counts. A zero-value result indicates invalid input. Cancellation closes the connection. The requester can reschedule a failed reservation locally only before submission.

#### Independent agent tasks in the source preview

[OpenCode and the local batch API](../integrations/opencode/AGENT_TASKS.md) share a queue on the requesting Mac. Independent tasks require the exact `agents-v1` capability in the authenticated `nodeStatusReply.id`, readiness for the selected revision, a named cluster and mutual trust. The discovery version alone never enables this path. An older client can ignore the capability and continue to use phases 0–2.

[Agent frames](agent_protocol.go) reuse the operation 14 header on a fresh 2,048 MiB catalog grant. No secondary prompt link is used. **Token IDs disclose the full task to the provider.** A prompt does not carry paths, weights or instructions for executing tools.

| Phase | Split byte | Field | Request payload | Success payload after byte 1 |
| --- | --- | --- | --- | --- |
| 3, open full model | 0 | Prompt length minus one, 0–447 | Empty | Empty |
| 4, submit once | Reply budget, 1–64 | Prompt length, 1–448 | One little-endian uint32 per prompt token | Empty |
| 5, collect | 0 | 0 | Empty | Count byte, two big-endian uint64 durations in ns and 64 little-endian uint32 token slots |

Opening verifies the approved files offline. The provider owns the full attention cache and runs until a stop token, the reply budget or cancellation. A zero count is a heartbeat after five seconds. A final response contains 1–64 valid token IDs, time to the first token and total inference time. The requester validates timing and token bounds, decodes locally and closes the grant. Once submission starts, a lost response ends the task without replay.

After a successful reply, the [idle model manager](model_idle.go) can keep up to two Metal helpers or one Vulkan helper alive for 60 seconds. Each remote request needs a new grant. Only automatically approved, trusted providers can retain a worker for the same requester. The supervisor checks the verified files, layer range, helper and requester identity again before reuse. An idle worker never owns the next grant.

The private helper pipe accepts a three-byte reset payload (`0x52` followed by the next prompt length minus one as a little-endian uint16, 0–447). After delivery, the supervisor sends a reset with offset zero to clear the old attention state. Checkout waits for acknowledgment and then resets with the next offset before submitting tokens. A failed reset or timeout retires the worker. This command never travels over the network. The remote suffix of a split generation still closes with its grant because the split protocol has no completion acknowledgment.

An eligible Mac can also advertise `metal-pair-v1` in the authenticated `nodeStatusReply.revision`. Only a ready, trusted Mac with both capabilities, live GPU support and at least 4,096 MiB of current capacity can receive a [pair](agent_pair.go). The requester matches two tasks from one batch on the same model revision. One 4,096 MiB grant covers two separate supervised processes. The provider rechecks access and headroom on admission. A failed admission before prompt submission can fall back to individual grants.

| Phase | Split byte | Field | Request payload | Success payload |
| --- | --- | --- | --- | --- |
| 6, open two workers | 0 | First prompt length, 1–448 | Zero byte and second length as a big-endian uint16 | Success byte |
| 7, submit both once | First reply budget, 1–64 | First prompt length | Second budget byte and big-endian uint16 length, then both arrays of little-endian uint32 token IDs in order | Success byte |
| 8, collect both | 0 | 0 | Empty | Two consecutive phase 5 replies, each including its own success byte |

Both counts must be zero for a heartbeat or positive for completed answers. The shorter task waits for the other. A disconnect, worker failure or revocation cancels the pair. The provider remains busy until both processes exit. The desktop's combined resident size can count shared pages twice and does not determine the grant.

#### Automatic link selection for split generation

The requester measures approved routes before sending model data. For a 4,096-byte activation it ranks links by the midpoint of median and p95 round-trip time plus the estimated transfer time of the request and reply (4,137 bytes including both frame headers). The primary link carries setup, the final prompt row and every generated token. Other workloads keep their existing selection rules.

A second link can overlap two different prompt rows. Both links need 21 timing samples, distinct local interfaces and the same authenticated peer and run. Let A and B be the estimated exchange costs of the primary and second links, and P the number of complete pairs of skipped predictions. Ramo tries the second link only if `P × (2A − B) > max(1 ms, 4B)`. This heuristic budgets extra connection setup. Actual performance also depends on model computation, storage and shared network bottlenecks.

1. The primary `data` request and reply both carry `prompt-pair-v1` in the existing `revision` field. An older peer can omit the echo and continue on the primary alone.
2. After phase 1 and before position zero, the requester can open one additional pinned TLS connection with operation `prompt-pair-v1`, the existing wire session ID and provider run ID. The provider rechecks the grant, model, identity and selected interface. It replies with the same operation on success. A `prompt-single-v1` reply means both routes reached the same provider interface. This or an unsuccessful dial before attachment keeps the primary alone.
3. For the first 2P positions the primary carries even rows and the second link carries odd rows. Each socket has at most one outstanding request. A row arriving one position early waits for its predecessor. One worker advances the KV cache exactly once per position. The requester validates the skipped-prediction sentinel and commits acknowledgements in order.
4. The extra socket closes after P successful replies. Any remaining rows use the primary. An ambiguous attachment, invalid frame, lost active connection or revocation stops the job. No sent activation is retried.

[Protocol tests](multipath_test.go) exercise two TLS listeners on loopback, an instrumented worker pipe, ordering, cancellation, legacy fallback and route selection. They do not measure throughput on physical interfaces.

### Linux Vulkan provider

A Linux x86-64 desktop with [AMD GPU support](../linux-vulkan/README.md) accepts operation 14 only on an unlimited, mutually trusted 2,048 MiB catalog grant. The local user must have granted the GPU-specific opt-in for the pinned DeepSeek BF16 revision. It starts without an empty Metal worker. Phase 0 returns status 3 for verified Vulkan readiness, preserving 0 for failure, 1 for preparation and 2 for Metal. Older requesters reject the new status. Phase 1 requires model 4, split 23 and fewer than 448 prompt-only positions. Phase 2 keeps the original monotonically increasing position, row and token bounds. For independent tasks, phases 3–5 use the same GPU permission and model 4 with the full 27-layer helper. Other catalog operations remain unavailable on this provider. The helper receives verified descriptors and no peer-supplied paths. Disabling the model ends the grant.
