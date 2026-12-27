# Ramo protocol v3

**Developer preview 0.6.0.** Upgrade both peers and use a matching local agent. Protocol v2 peers from 0.3.x cannot join a v3 session. Use generated test data on trusted networks.

## Local callers

The SwiftUI and Tk apps each launch a desktop agent. [models.go](models.go) defines the newline-delimited JSON commands and snapshots exchanged over inherited standard streams. No links are selected at startup. The desktop agent supports one incoming request or grant and up to eight outgoing providers. The owners make every approval decision in the desktop UI.

The [Python SDK and CLI](../sdk/) start a fresh outbound-only `ramo-agent --sdk` child for each caller. Its temporary identity stays in memory. There is no local HTTP service, shared credential or operation to attach to a different caller's grant. Closing the pipe stops the child and ends its sessions. The local user account remains a trust boundary.

[SDK commands](sdk.go) use strictly increasing positive sequence numbers. Each command receives a matching reply with the current screen, an error string and any result fields. The SDK polls with `snapshot` for revocation, expiry and link loss. It retires stale handles using the current outgoing sessions and the agent's recorded end reasons. The agent bounds input lines at 384 KiB. The Python client bounds replies at 1 MiB. Binary block payloads are base64 on these local pipes only.

| Workload | Permitted operation | Consent |
| --- | --- | --- |
| Empty string | Desktop synthetic memory test | Memory and duration |
| `blocks` | SDK allocation, sequential write, read and release | Application data, memory and duration |
| `moe` | Fixed CPU predictions, independent jobs or pairwise benchmark | Model, CPU, quota, duration and any requested adaptive placement |

The optional [trained model client](../MODELS.md) uses ordinary application blocks. Owners must trust the requester to supply permitted data. The agent treats expert records as opaque bytes. No network request can start the Python backend.

Each direct grant has a single workload. Memory requests cannot run the CPU model. Model requests cannot store application blocks. GPU requests are rejected. The SDK also exposes a local prediction with separate model and CPU consent and no peer connection.

## Identity and approval

The desktop agent creates a local Ed25519 key and a self-issued certificate. [go-keyring](https://github.com/zalando/go-keyring) uses Keychain, Secret Service or Windows Credential Manager. If protected storage fails, the identity is temporary and pairing decisions apply only until exit. A file in the user's configuration directory stores public certificate fingerprints and block decisions, keyed by local identity. Forgetting or blocking a device closes both directions for that fingerprint. A new key requires another comparison. Blocking cannot stop a device from generating a new identity.

1. Opt in to browse or offer on selected interfaces. DNS-SD advertises `_ramo._tcp` with a temporary alias, run ID and `v=3`. Candidate IDs group untrusted hints. Announcements expire locally after 13 seconds with another 20 seconds of offline visibility. Only v3 announcements are eligible. Numeric manual entry stays on a selected private or link-local subnet.
2. Both peers present certificates in [Go TLS](https://pkg.go.dev/crypto/tls#Config) with TLS 1.3, ALPN `ramo/3` and resumption disabled. An explicit verifier checks the self-signature, lifetime, key type and protocol. A certificate proves control of a key. The owners establish who holds it by comparing the full SHA-256 certificate fingerprints on the two screens. The UI never grants permission through an alert.
3. Identify each candidate route. Refuse mixed certificates. Confirm the provider before opening a fresh pinned control connection. The provider has one incoming slot, prompts at most once every three seconds, checks the request ID again at decision time and may lower either limit. The requester must accept changed limits. Each review has a 60-second deadline. A stale local action cannot accept another request.
4. The provider checks the final terms, starts the matching worker and checks readiness before acknowledging. Memory workers start empty. A lease lasts at most 600 seconds. The provider's monotonic clock is authoritative. A new lease always requires a new decision. The workload and adaptive flag must match the request. Compute peers must also agree on the exact built-in model revision.
5. After the final grant the requester may use one fresh, pinned `profile` connection for a [limited profile](profile.go). The provider verifies the live grant, its wire ID and the requester's identity. An older peer can close this optional channel. The requester treats a missing profile as unknown. The local [hardware inventory](hardware/) never enters DNS-SD.
6. Before attaching the data channel the [route selector](probes.go) tries `probe4` on each verified interface. A readiness byte precedes a 1 KiB warm-up, 21 small echoes and three 256 KiB echoes. Only an early close or reset before readiness allows a fresh legacy `probe` with its original warm-up, three one-byte echoes and one 256 KiB echo. The provider caps recognized probes at 16 per grant. See [scheduling](../SCHEDULING.md) for selection and timing details.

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

Status values are 0 for success, 1 for invalid or disallowed requests, 2 for capacity, 3 for incomplete data and 4 for expiry. Each operation waits for its reply. A block is immutable once fully written. Incomplete writes count against the budget. The maximum is 256 live blocks with a total payload of at most 1 GiB. Transfers use bounded staging buffers. The desktop checks available memory with a 256 MiB reserve when approving. Payload quota and resident memory are different measurements.

When the last block of a store that reached 64 MiB is released, the supervisor retires that process and checks a fresh empty worker before responding. The deadline and used block IDs carry over. A worker crash ends permission. There is no crash recovery of private data.

### CPU frames

[compute.go](compute.go) launches the agent executable in a separate `--inference-worker` process with fixed or adaptive permission. Its private worker pipe and the compute data channel use a distinct frame marker (`0xa3`), a two-byte big-endian size and at most 8,192 bytes of typed JSON. Unknown fields and invalid numerical inputs are rejected. The worker accepts only the operations in [machine.go](inference/machine.go). There is no command, script, arbitrary model path or relay operation.

The model requires at least 16 MiB. The child uses a Go runtime memory target of 16 MiB and sets `GOMAXPROCS` to one. The target is a soft runtime limit. It does not bound process RSS. Closing the session cancels the supervised worker.

- **Prediction** takes 1–64 integer IDs in the range 0–63 and returns one next-ID prediction for every supplied prefix. Independent full evaluations can expose the token IDs to the provider.
- **Whole-layer and expert splits** send 32-element activation vectors to the provider. They return layer output or expert contributions plus routing information. The coordinator combines the expert results in router order. Activations can carry information about the input.
- **Adaptive placement** permits one reassignment of a four-plus-four expert split per trial. After eight prompt prefixes, the planner uses prior expert selections and measured waiting time to estimate savings. Both workers regenerate assigned experts locally from deterministic seeds. No trained weight transfer is measured.

The [benchmark](inference/benchmark.go) checks router outputs and scores against the unsplit local reference. See [measurements and limitations](../BENCHMARKS.md). The optional [backend checks](../backends/README.md) run separately from protocol v3.

## Scheduling

The SDK operations `place` and `schedule` are local coordinator commands. They never add a remote command to send executable code or arbitrary files. Each carries an ordered list of distinct lease IDs belonging to the caller. The agent checks purpose, permissions, liveness and state before any work. The scheduler uses the existing block and fixed-model operations. A caller can explicitly exclude the local worker. See [schedule.go](schedule.go) for dispatch and [scheduler/planner.go](scheduler/planner.go) for policy.

## Session loss

Losing a control or data connection ends that lease. A detected local interface loss or change of interface index or prefixes deselects the link, removes its discovery routes and cancels any in-progress connection check. Grants using that link for control or data end. Existing grants on unaffected links continue. The app does not silently select a replacement route.

Explicit network or quota changes, **Stop all** and desktop safety resets on detected sleep, lock or memory pressure end all sessions in that app. Revoking one grant preserves the opposite direction and other providers. A new request needs a new approval.

## Scope

This prototype trusts both owners with the data their machines receive. It does not sandbox local processes or prevent OS swapping or crash dumps. Anyone controlling an endpoint may inspect data there. First-use pairing and platform protections require independent review. Use trusted links only. See [validation](../VALIDATION.md) for limitations.
