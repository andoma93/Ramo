# Ramo protocol v2

The SwiftUI and Tk clients launch one agent each and exchange newline-delimited JSON over inherited standard streams. There is no local HTTP endpoint or public SDK. [models.go](models.go) defines the commands and snapshots. Commands do not carry private keys, files or arbitrary payloads. Control of the local desktop account is a trust boundary. The app starts with no selected links. Closing stdin shuts down the agent.

## Identity and approval

The agent creates a local Ed25519 key and a self-issued certificate. [go-keyring](https://github.com/zalando/go-keyring) uses Keychain, Secret Service or Windows Credential Manager. If protected storage fails, the identity is temporary and pairing decisions apply only until exit. A file in the user's configuration directory stores public certificate fingerprints and block decisions, keyed by local identity. Forgetting or blocking a device closes both directions for that fingerprint. A new key requires another comparison. Blocking cannot stop a device from generating a new identity.

1. Opt in to browse or offer on selected interfaces. DNS-SD advertises `_ramo._tcp` with a temporary alias, run ID and `v=2`. Candidate IDs group untrusted hints. Announcements expire locally after 13 seconds with another 20 seconds of offline visibility. Filtering currently excludes 0.2 peers. Numeric manual entry stays on a selected private or link-local subnet.
2. Both peers present certificates in [Go TLS](https://pkg.go.dev/crypto/tls#Config) with TLS 1.3, ALPN `ramo/2` and resumption disabled. An explicit verifier checks the self-signature, lifetime, key type and protocol. A certificate proves control of a key. The owners establish who holds it by comparing the full SHA-256 certificate fingerprints on the two screens. The UI never grants permission through an alert.
3. Identify each candidate route. Refuse mixed certificates. Confirm the provider before opening a fresh pinned control connection. The provider has one incoming slot, prompts at most once every three seconds, checks the request ID again at decision time and may lower either limit. The requester must accept changed limits. Each review has a 60-second deadline. A stale local action cannot accept another request.
4. The provider checks the final terms, starts one worker and verifies its zero-byte status before acknowledging. A lease lasts at most 600 seconds. The provider's monotonic clock is authoritative. A new lease always requires a new decision. The built-in client requests temporary memory operations only. Neither endpoint can request a file, command or model.
5. The first test measures each verified interface with a warm-up, three one-byte round trips and a 256 KiB echo. The requester displays mean round trip, range and two-way payload rate. It selects the fastest measured route for this bulk test or uses the owner's single-link override. The initial control connection stays open. The data connection stays on the selected link for the lease.

## Frames and lifecycle

A two-byte big-endian size precedes each control JSON object, capped at 1,024 bytes. Operations are `identify`, `identity`, `request`, `offer`, `accept`, `ready`, `busy`, `ping` and `closed`. After approval, `probe` and `data` start separate TLS connections. The provider checks the approved peer certificate, current request ID, deadline and allowed link. Only one data connection may attach. A lost control connection ends access even if a different link carries the data. Two-second heartbeats have a nine-second read timeout. The app closes on detected loss, with no silent failover or renewal.

The data channel uses the same fixed-size binary headers as the local [Rust worker](../src/worker.rs). A request is one opcode and three big-endian unsigned 64-bit fields for block ID, offset and size. Unused fields are zero. Positive block IDs increase within the lease. A response is one status byte and a big-endian 64-bit allocated-byte count. A failed operation never returns payload bytes.

| Opcode | Action | Payload |
| --- | --- | --- |
| 1 | Allocate up to the approved quota | None |
| 2 | Append at the exact next offset | 1–262,144 request bytes |
| 3 | Read a published range | 1–262,144 response bytes on success |
| 4 | Release or cancel the block | None |
| 5 | Inspect usage | None |
| 6 | Close the worker | Private local pipe only |

Status values are 0 for success, 1 for invalid or disallowed requests, 2 for capacity, 3 for incomplete data and 4 for expiry. Each operation waits for its reply. A block is immutable once fully written. Incomplete writes count against the budget. The maximum is 256 live blocks with a total payload of at most 1 GiB. Transfers use bounded staging buffers. The desktop checks available memory with a 256 MiB reserve when approving. Payload quota and resident memory are different measurements.

When the last block of a store that reached 64 MiB is released, the supervisor retires that process and checks a fresh empty worker before responding. The deadline and used block IDs carry over. A worker crash ends permission. There is no crash recovery of private data. A reset on detected sleep, lock, pressure, network reconfiguration or interface address changes stops both directions. Revoking a single lease preserves the opposite one.

## Scope

This prototype trusts both owners with the generated bytes. It does not sandbox local processes or prevent OS swapping or crash dumps. Anyone controlling an endpoint may inspect data there. First-use pairing and platform protections require independent review. Use trusted links only. See [validation](../VALIDATION.md) for limitations.
