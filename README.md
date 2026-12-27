# Ramo

**Let an app borrow memory from a nearby computer, with permission.**

Ramo is a peer-to-peer memory library in development. Each computer decides how much memory to lend, who may use it, and for how long. Both peers can lend and borrow at the same time. There is no central server, relay, cloud account, or permanent leader.

> **Developer preview 0.3.** Test a direct memory lease with generated data on a trusted LAN. The app cannot increase the system RAM seen by other programs. Both peers need protocol v2. The 0.2 discovery preview cannot participate. The desktop protocol still needs an independent review and physical two-computer testing. Keep private data and AI models out of this preview.

[Linux and Windows](desktop/README.md) · [Test coverage and compatibility](VALIDATION.md) · [Protocol](agent/README.md)

[Mac app](#mac-app) · [Updates](#updates) · [Run locally](#run-locally) · [Desktop demo](#desktop-demo) · [Architecture](#architecture) · [Discovery](#discovery) · [Permissions](#permissions) · [Memory](#memory) · [Build plan](#build-plan) · [Benchmarks](#benchmarks) · [Release checklist](#release-checklist) · [First contribution](#first-contribution)

## Mac app

1. On each Apple silicon Mac running macOS 14 or later, download the **DMG** from [GitHub Releases](https://github.com/andoma93/Ramo/releases).
2. Open the image, drag **Ramo** to **Applications**, eject the image, and open the installed copy. This preview is ad hoc signed and has no Apple notarization. macOS may block it. You can also build from source below.
3. Select a trusted network on both Macs. Enable **Browse nearby** on the requester and **Offer memory** on the lender. Allow local network access if prompted. Notifications are optional. Both roles can run on one computer.
4. Follow the [desktop demo](#desktop-demo). To stop all access, use **Stop all & disconnect** or quit. To remove recognition, open **Fingerprint & devices** and forget the device on both computers. To uninstall, quit and remove Ramo from Applications. The local device identity remains in the OS credential store until you remove the Ramo peer item. Keep the separate release signing identity intact.

If discovery is empty, check both switches, selected interfaces and **System Settings → Privacy & Security → Local Network**. A firewall, guest isolation or filtered multicast can interfere. **Enter address** accepts a private or link-local IP and port on the selected interface. Use the details shown by the lender. A link-local IPv6 zone, if supplied, must name the requester's selected interface. A manual connection follows the same identity and approval flow.

### Build on a Mac

Install Xcode or its Command Line Tools, Rust, Go 1.26 or later and Python 3. Run these commands from the project folder on an Apple silicon Mac.

```sh
sh macOS/test.sh
sh macOS/build.sh
open dist/Ramo.app
```

The first build downloads the pinned [Sparkle](https://sparkle-project.org/) archive and Go dependencies. The build verifies the archives and includes license notices. Use `sh macOS/dmg.sh` to package the existing app. Release artifacts go in `dist`. See [validation](VALIDATION.md) for loopback and opt-in multicast tests.

## Updates

Use **Ramo → Check for Updates…** to check on demand. **Ramo → Settings…** offers three independent choices in order.

1. Check for new versions daily while the app runs.
2. Automatically download and install available updates. Sparkle normally completes installation when the app quits.
3. Let Ramo restart once discovery, connection attempts and all sessions have stopped. If a restart is pending, quitting also lets installation proceed.

All three choices start off. Check and download settings are stored by Sparkle. The restart preference stays on this Mac. Checks contact GitHub over HTTPS. Discovery is independent of GitHub. Sparkle verifies the signed appcast and the signed update archive. The first download still requires a trusted source.

See the [release guide](macOS/RELEASING.md) to publish a new build or configure an independent fork.

## Run locally

Install [stable Rust with Cargo](https://rust-lang.github.io/rustup/installation/index.html) if needed. Open a terminal in the project folder. The core uses only the Rust standard library.

```sh
cargo run --offline --locked --example peers
cargo test --offline --locked
```

The [example](examples/peers.rs) asks for 8 KiB, accepts a smaller 4 KiB offer, and verifies all 4,096 bytes. The other peer borrows 1 KiB in the opposite direction. During a simulated outage, one owner revokes access. After reconnection, the reverse grant still works. The last line confirms both peers released all memory.

### Rust simulation

| Component | Behavior |
| --- | --- |
| [Peer](src/peer.rs) | Each device owns its incoming decision and quota. A zero quota disables lending. Each direction has one pending request or active lease at a time. |
| [Direct link](src/simulation.rs) | The simulator delivers calls directly between two peers. A manual clock controls deadlines. Route names are labels for tests. The simulator opens no sockets. |
| [Memory store](src/store.rs) | Each lease holds up to 256 live, zero-initialized blocks. The byte limit covers payloads. Allocator overhead and the caller's buffers are separate. |
| [Permission tests](tests/permissions.rs) | Verify denial, expiry, replay handling, byte limits, endpoint checks, and offline revocation. |
| [Peer tests](tests/peer_to_peer.rs) | Verify reciprocal grants, independent revocation, transfers, and reconnection. |

Use positive request IDs that increase in each direction and positive block IDs that increase within each lease. Retrying the latest identical request returns its current decision. A live block allocation can be retried with the same size without overwriting its data. Each write commits one slice. The separate desktop worker publishes a block after its entire contents have arrived.

The simulator trusts its in-process endpoints. Identifiers are local to one simulation. They carry no proof of device identity. A disconnect cancels pending requests and pauses active transfers. The original lease deadline and the 15-second grace period both apply. The earlier deadline wins.

## Desktop demo

1. Open Ramo on both computers. Set the lender's **Sharing limit** to at least 256 MiB. Choose the same trusted network on both computers and enable the roles above. No internet connection is needed after installation.
2. On the requester, select the lender in **Nearby**, choose **Request…**, and review a request for 256 MiB and 600 seconds. The only job is the built-in synthetic memory test.
3. On first contact, open **Fingerprint & devices** on the lender. Compare the entire lender fingerprint with the one displayed by the requester. Cancel if they differ. Choose **Confirm & request**.
4. On the lender, open **Pending** or use **Review** in the notification. Compare the requester's entire fingerprint with the one on the requesting screen. Choose **Allow once**. If the lender reduces the amount or duration, the requester must accept the new terms.
5. On the requester, choose **Test memory**. Ramo probes verified routes, writes generated bytes, reads them back, compares them and releases the block. The permission stays active until stopped or expired. No public SDK or AI inference is included.
6. On the lender, choose **Stop sharing** during another test. The opposite grant, if any, stays active. A new request always needs a new decision. Changing network settings or the quota ends both directions.

The [Linux and Windows preview](desktop/README.md) uses the same protocol and a separate desktop layout. See [validation](VALIDATION.md) for the limits of current testing.

All computers are equal peers. The requester is the **coordinator** for one job. Each peer that lends resources is a **provider** for that job. Both computers can request and offer memory at the same time. Revoking a grant in one direction leaves the other grant intact.

### What the owner sees

| Screen | Information | Actions |
| --- | --- | --- |
| Nearby | One verified computer per row, available connections, last seen, and compatibility | Request memory, enter an address, inspect connections |
| Incoming request | Requesting device, verification state, purpose, memory limit, duration, and optional compute | Allow once, reduce limits, decline, block |
| Sharing now | Device, bytes reserved and in use, current connection, time left, and memory pressure | Stop one session or stop all sharing |
| Settings | Allowed networks, resource limits, paired devices, and notification status | Pause offers, forget a device, change limits |

The notification can say **“A nearby computer wants to use 256 MiB for 10 minutes.”** Its actions are **Review** and **Decline**. Keep device details and workload names off the lock screen.

## Architecture

Ramo is local-first and peer-to-peer. Each app keeps its settings, paired identities, quotas, and approvals on its own device. Jobs use direct links between participating peers. Discovery, consent, and execution work without internet access, an account, a cloud service, a central directory, a relay, or a permanent leader.

Keep the memory service independent of AI. A cache, a data processing tool, and an inference engine should all be able to use the same permission system. The diagram shows one job.

```text
Requesting computer                         Offering computer

App or local SDK                            Owner's desktop app
       |                                          |
       | local user session                       | review and revoke
       v                                          v
Coordinator  <------ local discovery ------>  Provider agent
       |                                          |
       +<------ direct authenticated session ---->+-- bounded memory store
                                                  |
                                                  +-- optional compute worker
```

| Component | Responsibility | First implementation |
| --- | --- | --- |
| Desktop app | Discovery list, requests, notifications, and stop controls | SwiftUI on macOS and Tk on Linux and Windows |
| Shared core | Device records, permissions, quotas, protocol, and connection policy | Go agent and Rust memory store |
| Platform adapters | Network interfaces, discovery, credentials, notifications, and memory pressure | Native OS APIs behind narrow interfaces |
| Local bridge | Let a local app request an approved operation | Inherited private pipes for the built-in client |
| Memory store | Hold temporary blocks owned by one session | Bounded in-memory allocations in a separate worker |
| Compute adapter | Run a named operation on data already held by a provider | Optional worker added after the memory service passes its tests |

Start with one app process per signed-in user and a supervised worker. Keep the consent UI in the user's desktop session. Require explicit opt-in for launch at login. Only peers offering resources open a listener for incoming requests, and only on networks their owner allows. Pausing offers withdraws the announcement and closes that listener. Changing these settings stops both directions in this preview. Each grant can also be revoked individually.

The SDK talks to the local bridge. It never receives device private keys. Show which local app initiated a request when its identity can be verified. Treat any app-supplied purpose as a description. Bind each session to its local caller and do not expose a general-purpose network API to local apps.

### Platform choices

| Platform | Discovery and publishing | Consent | Initial target |
| --- | --- | --- | --- |
| macOS | Multicast DNS on selected links | [UserNotifications](https://developer.apple.com/documentation/usernotifications/declaring-your-actionable-notification-types) and a SwiftUI window | Two Macs over Wi-Fi, Ethernet and IP over Thunderbolt |
| Linux | Multicast DNS on selected links | [Desktop notifications](https://specifications.freedesktop.org/notification/latest-single/) when available and a Tk window | Local graphical session with logind |
| Windows | Multicast DNS on selected links | Local notification area alert and a Tk window | Windows 11 as an ordinary user |

The following sections include design goals beyond the current build. The [implemented protocol](agent/README.md) and [validation matrix](VALIDATION.md) describe the behavior of this preview.

## Discovery

Use [DNS-based Service Discovery](https://www.rfc-editor.org/rfc/rfc6763.html) over [Multicast DNS](https://www.rfc-editor.org/rfc/rfc6762.html) on each allowed local link. Bonjour is the Apple implementation of this approach. No central directory is required.

1. **Ask first.** Publishing is off by default. Let the owner choose trusted networks and explain what nearby devices can see. On macOS, declare the service type and usage description, then handle [local network privacy](https://developer.apple.com/documentation/technotes/tn3179-understanding-local-network-privacy) separately from notification permission.
2. **Advertise little.** Use `_ramo._tcp` as a provisional development service type. Publish a temporary display alias, protocol version, and service port through DNS-SD. Keep personal names, permanent identifiers, hardware inventory, model names, memory totals, and credentials out of announcements. Explain that OS network records may still expose a host name.
3. **Keep every route.** Track service instance, local interface index, address family, scoped address, port, and expiry. Preserve the zone for link-local IPv6. Remove stale routes on withdrawal, expiry, sleep, and interface changes.
4. **Verify identity.** Treat announcements as hints. Group tentative matches visually, then merge confirmed routes only when the remote device proves the same identity. Two computers with the same display name must stay distinct. Never copy trust from an address or alias.
5. **Choose a path.** After approval, measure round-trip time, variation, and useful throughput with bounded probes. Bind each trial to its intended interface and check the actual route. Prefer low delay for small exchanges and high throughput for large blocks. Allow a manual override.
6. **Handle changes.** Keep a healthy route for the current operation. Re-evaluate between operations. If a link fails, pause and reconnect only to the same verified device on an allowed network. Refuse silent fallback to a network the owner excluded.

Wi-Fi, Ethernet, and an active [Thunderbolt IP bridge](https://support.apple.com/guide/mac-help/mchld53dd2f5/mac) can all carry the same protocol. Discover usable IP paths through the OS. If the OS cannot identify the physical link, show **Wired** or **Unknown**. Test Thunderbolt between Macs first. Other combinations require explicit compatibility tests.

Multicast discovery normally stays on the local link. Offer **Enter address** when multicast is filtered. Manual entry still requires direct reachability on an allowed network, verification, and consent. A firewall, guest isolation, or separate LANs can prevent a connection. Show which check failed when the OS can tell.

If no peer is reachable, keep local work available. For a job that needs more resources, report the shortfall and offer a retry. Never queue requests for offline peers or forward traffic through another device.

## Permissions

Discovery, pairing, and resource access are separate decisions. Remembering a device only helps recognize it next time. Every new resource request needs the provider's approval in the first release.

### Request flow

1. The coordinator selects a device and sends a bounded request with an ID, requested operations, maximum bytes, purpose, and duration. A request may ask for memory alone.
2. The provider receives the request directly, adds it to **Pending**, and asks its own OS to show a **local notification**. All notifications originate on the device displaying them. An offline peer receives no alert.
3. On first contact, both owners verify the device identities on their screens. A changed identity requires new verification. The local user must unlock the device to approve.
4. The provider may reduce the requested quota or duration. If limits change, the coordinator must accept the reduced offer before any allocation. Declining, dismissing, or ignoring a notification never grants access.
5. The provider issues a **lease**, a temporary permission tied to the verified requester, allowed operations, final quota, and deadline. Check it on every operation. A lease identifier alone grants nothing.
6. Either party may close the session. The provider can revoke it locally, even while disconnected. Cancel queued work, reject further operations, discard late responses, release buffers, and report a reason to the coordinator when reachable.

Ask for [notification permission on macOS](https://developer.apple.com/documentation/usernotifications/asking-permission-to-use-notifications) when the owner enables sharing. If notifications are disabled, keep the request visible in the app. Linux desktops may lack notification buttons. Windows notifications must run in a non-elevated app. A machine without an active approval UI cannot approve new requests in the first release.

### Proposed defaults for the prototype

| Setting | Initial value | Reason |
| --- | --- | --- |
| Incoming request | Expires after 60 seconds | Prevent stale approvals |
| Session | 10 minutes, no automatic extension | Keep the owner's decision time-limited |
| Concurrent leases | One incoming grant per device, independent of outgoing requests | Keep local accounting simple while allowing both roles |
| Lost connection | Release immediately on detection in the desktop preview | A new request is required after a lost connection |
| Provider sleep, logout, agent restart, or explicit stop | End the lease | Avoid restoring an old grant |
| Compute, persistent storage, public network access | Off | Keep memory sharing narrowly scoped |

Use a provider-owned deadline. A reconnect cannot extend it. A stopped or expired session always requires a fresh request. Rate-limit prompts, coalesce retries by request ID, and let owners block unwanted devices.

### Trust and privacy

- Use a maintained [TLS 1.3](https://www.rfc-editor.org/rfc/rfc8446.html) implementation. Keep the first contact restricted to pairing and review. For the prototype, compare the full certificate fingerprints on the two screens in both directions. Store verified public identities locally and require mutual authentication for data transfers. Have the pairing design reviewed before release.
- Generate each device identity locally. Store private material in the OS credential store. If protected storage is unavailable, disable remembered pairing. Forgetting a device revokes its active leases and removes the saved identity.
- Treat providers as trusted with the data they receive. Transport encryption protects traffic in transit. A provider with control of its machine may inspect data in use. Explain this before sending model data or prompts. Revocation cannot retract bytes already delivered.
- Keep diagnostics local and opt-in. Exclude prompts, payloads, keys, device names, network addresses, and file locations from exported logs. Use synthetic data for public reports.

## Memory

The provider allocates fresh buffers inside a Ramo worker. An app using the SDK can put data into those buffers and read it back while its lease is valid. Existing apps will still see the same amount of local system RAM. Ramo never exposes physical addresses, another process's memory, or arbitrary files.

### Resource rules

1. **Set a ceiling.** Each owner sets and enforces a local quota. Never count borrowed memory toward the amount a peer can offer. Before accepting a lease, subtract existing reservations, worker overhead, and a safety margin from the current budget. Recheck under a single accounting lock when reserving bytes. Reject requests that no longer fit.
2. **Allocate on demand.** Show reserved bytes, allocated bytes, and observed resident memory separately. Count staging buffers, in-flight transfers, and model workspaces. Limit concurrent transfers. Zero new buffers before exposing them.
3. **Respect the hardware.** On unified-memory devices, charge CPU and GPU allocations against one shared budget. On discrete GPUs, track host RAM and VRAM separately, including any copies. Keep GPU access off unless specifically requested and approved.
4. **Protect the owner.** Stop new allocations under pressure, notify the coordinator, and reclaim memory if needed. Monitor [macOS memory pressure](https://developer.apple.com/documentation/dispatch/dispatchsourcememorypressure), evaluate [Linux cgroup limits](https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html) where available, and test [Windows Job Objects](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects). Enforce quotas inside Ramo on every platform.
5. **Expect loss.** Keep a source copy of important data. A provider can disappear at any time. Ramo does not intentionally write shared blocks to disk. The OS may still swap pages or capture a crash dump. Make no guarantee of physical residency or forensic erasure.

### Proposed SDK

The first client is the built-in memory test. Use the same calls that third-party developers will use.

```text
device = choose(discover())
test_bytes = generate_test_data(1 MiB)
lease = request(device, memory = 256 MiB, duration = 10 minutes)
if lease.approved:
    try:
        block = lease.allocate(1 MiB)
        block.write(offset = 0, data = test_bytes)
        assert block.read(offset = 0, size = length(test_bytes)) == test_bytes
        block.release()
    finally:
        lease.close()
```

This pseudocode uses one small block within the approved quota. The SDK must report denial, expiry, revocation, capacity changes, and connectivity loss separately. A failed transfer must never look like a successful read of empty data.

### Protocol contract

| Phase | Allowed operations | Required behavior |
| --- | --- | --- |
| Discovery | Browse, resolve | Collect candidates without exposing private capabilities |
| First contact | Negotiate version, request review, verify identity, cancel | Reject incompatible versions and any data operation |
| Approved session | Confirm limits, inspect permitted capabilities, check status | Match both identities, the request, and the final grant |
| Memory | Allocate, write, read, release | Check ownership, byte limits, offsets, and expiry for every block |
| Compute, later | Run or cancel a known operation | Require a separate compute grant and a locally installed adapter |
| End | Close, revoke, expire | Reject new work, cancel pending work, and release all resources |

Use framed messages over TLS and TCP for the first version. Define a versioned control schema and bounded binary chunks. Include request IDs, lengths, and acknowledgement rules. A repeated allocation request must return the original result or a clear error. Publish a multi-chunk write only after all chunks arrive. If the connection drops, discard incomplete writes. Keep a separate control channel responsive during large transfers.

## Build plan

Each step ends with a test that can be demonstrated. Run every peer workflow with internet access disabled and all required software and data already on the devices. Steps 1–5 deliver the first two-Mac memory demo. Steps 6 and 7 can proceed in parallel once the protocol is stable. AI work starts after the memory service can be measured on its own.

### Step 1 — Prove the permission model locally

- [x] Define device, route, request, lease, and block records. Use bytes and monotonic elapsed time in the core.
- [x] Implement a fake clock, two in-process devices, a simulated network, and a small bounded store.
- [x] Test approval, lower offers, denial, duplicate requests, expiry, and revocation without opening a network port.

**Verified in simulation.** Generated data survives a round trip. Denied operations leave the payload allocation unchanged. Revocation releases every block in the affected lease.

### Step 2 — Build the Mac discovery window

- [x] Add **Nearby**, **Offer memory**, network selection, and a clear permission explanation.
- [x] Browse independently of offering. Start the listener and publish the service only after opt-in. Implement add, change, removal, and manual address entry.
- [x] Collect the available routes for each candidate and show why a route is unavailable.

**Hardware validation pending.** This preview resets both directions when a selected link changes. Keeping the remaining routes online is still an open item. Pass when two opted-in Macs find each other on each supported test link. Disconnecting one of two active links removes only that route. With both links down, the app reports the peer as unavailable and local work continues.

### Step 3 — Connect the two approval screens

- [x] Add protected device identities, first-use verification, and an authenticated session after approval.
- [x] Wire **Review** and **Decline** to the local pending request. Recheck that the request is current when the owner clicks.
- [x] Add **Stop sharing**, **Block**, and **Forget device**. Merge verified routes and keep same-name devices separate.

**Local tests cover fresh approval, expiry, changed certificates and simulated lock state.** Test on physical Macs. Pass when a paired Mac still needs approval for each new request. An expired notification, a changed identity, or a locked screen cannot open a session.

### Step 4 — Transfer real bytes

- [x] Launch the supervised worker and enforce one incoming grant at a time on each peer. Implement the SDK operations and bounded transfer frames.
- [x] Show the quota and current usage on both computers. Compare the returned data locally with the generated source.
- [x] Cancel during a write, exceed the quota by one byte, close twice, and force the worker to exit.

**Verified on loopback.** The 256 MiB test compares every byte, rejects excess allocation and keeps incomplete uploads hidden. Tests check zero live bytes and the exit of the process that held the large allocation.

### Step 5 — Finish the two-Mac demo

**Local tests passed.** The packaged macOS UI completed two full 256 MiB tests with a separate process on the same host. Reciprocal grants, one-way revocation, worker death, socket loss and safety resets run on a single computer. Physical links and two-computer tests remain open.

- [x] Compare allowed links using the same sample sizes. Show the selected connection and a reason for the choice.
- [ ] Exercise unplugging, sleep, reconnect, network changes, pressure, and revocation during transfer.
- [ ] Have both Macs lend and borrow simultaneously. Revoke one grant locally and verify that transfers in the other direction still work.
- [ ] Package a desktop build and run the [desktop demo](#desktop-demo) on clean machines with internet access disabled.

**Pass when** the owner can stop sharing during a large transfer, a lost session releases its memory within the configured grace period after detection, and neither app silently changes networks or restores permission.

### Step 6 — Add Linux and Windows

**Experimental.** The [0.3.0 desktop workflow](https://github.com/andoma93/Ramo/actions/runs/52090039584) passed on all three runners. Linux and Windows archives are available in [Releases](https://github.com/andoma93/Ramo/releases/tag/v0.3.0). Physical compatibility remains unverified.

- [x] Port discovery, protected identity storage, consent UI, worker supervision, and pressure monitoring to Linux and Windows.
- [x] Ship a normal desktop app on each platform. Keep **Pending** accessible without a tray icon or actionable notifications.
- [ ] Test each OS pair in both directions, including simultaneous requests. Check IPv4, scoped IPv6, manual entry with blocked multicast, and firewall prompts. Record unsupported link combinations explicitly.

**Pass when** the same demo works for Mac–Linux, Mac–Windows, and Linux–Windows with either side requesting memory. Run same-platform tests before publishing a support claim.

### Step 7 — Expose the SDK and add multiple providers

- [ ] Provide a documented local API, a Python client, and a minimal example using generated data. Keep a CLI available for development and diagnostics.
- [ ] Request a separate lease directly from each provider. Keep the job plan on the requesting peer. Show the total granted capacity and the individual limits. Let the caller choose whether partial capacity is useful.
- [ ] Track which blocks live on each device. If one provider leaves, invalidate only its blocks. Never move user data to a new device without approval.
- [ ] Disconnect the coordinator. Let each provider expire that job's leases locally after the grace period. Verify that unrelated jobs continue without electing a replacement.

**Three-device demo.** A laptop requests 256 MiB from a second laptop over a Thunderbolt bridge and 256 MiB from a desktop over Ethernet. The desktop owner offers 128 MiB. After the coordinator accepts, show 384 MiB across two leases. Disconnect the desktop and verify that the first 256 MiB remains readable.

**Pass when** a coordinator requests two providers, one declines or disconnects, and the other continues serving its own blocks. An unrelated local app cannot reuse the first caller's lease.

### Step 8 — Add optional inference workers

- [ ] Ask separately for permission to use a model, CPU, and GPU. Display the workload, allowed devices, memory budget, and maximum running time.
- [ ] Run locally when the job fits and the caller chooses local execution. For a split, verify a direct connection and an independent grant for each pair exchanging data. Reject plans that need a relay.
- [ ] Start with a fixed, locally installed operation. Accept typed inputs and model identifiers from a local catalog. Reject arbitrary commands, scripts, executable uploads, and remote file paths.
- [ ] Prototype [MLX](https://github.com/ml-explore/mlx) on Apple silicon and [llama.cpp](https://github.com/ggml-org/llama.cpp) on CPU or a validated Vulkan device. Keep workers local to the agent. The upstream [RPC prototype](https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md) is unsuitable as a public network endpoint.
- [ ] Compare remote block reads, independent inference requests, and a model split by whole layers. Check model revision, tokenizer, quantization, tensor layout, and numeric precision before sharing work.

**Pass when** a memory-only lease cannot start computation, the owner can cancel a running job, and a compatible split passes a fixed-input correctness test against its single-device reference.

### Step 9 — Evaluate dynamic expert placement

- [ ] Start with a single mixture-of-experts layer. Record how often each expert is selected and how much time is spent waiting for remote results.
- [ ] Compare a fixed assignment with an assignment chosen after processing the prompt. Keep model weights on their assigned machines and send activations only when needed.
- [ ] Let the job coordinator propose a move only when sustained savings are likely to exceed transfer, allocation, and synchronization costs. Require a direct path and both owners' permission. Recheck the receiving peer's quota before committing the move.
- [ ] Reproduce the original router choices, weights, and reduction order. Check output differences on identical token prefixes before measuring free generation.

**Pass when** the adaptive method improves a declared metric over the best fixed placement at comparable output quality. If it loses, keep the fixed method and document the result.

## Benchmarks

Measure three outcomes separately. **Capacity** asks whether the job fits. **Latency** asks how long one user waits. **Throughput** asks how many requests finish together. More available memory can improve capacity even when one response becomes slower.

For example, the theoretical minimum for sending 2 MiB over a 1 Gbit/s link is about 16.8 ms in one direction before protocol overhead. At 50 tokens per second, the entire time budget is 20 ms per token. This is why running an operation where its data lives is worth testing.

| Test | Compare | Record |
| --- | --- | --- |
| Discovery | Each link alone, then two links together | Time to appear, duplicate rows, stale routes, and reconnect time |
| Network | 4 KiB, 1 MiB, and 64 MiB in both directions | Median and 95th-percentile delay, useful bytes per second, and actual interface |
| Storage | Local RAM, local disk cache, and remote memory | Read and write time, peak resident bytes, swap activity, and errors |
| Single response | Best local implementation, same runtime locally, whole layers, and expert placement | Time to first token, tokens per second, long gaps, output differences, and peak memory per node |
| Parallel requests | One, two, then three peers issuing jobs from their own queues | Completed requests per minute, per-request latency, failures, and work per device |
| Recovery | Decline, revoke, unplug, sleep, worker exit, and memory pressure | Time to stop, bytes still reserved, stale permissions, and unaffected sessions |

Use the same inputs, model revision, context length, sampling rules, and quantization within a comparison. Separate cold starts from warmed runs. Start with ten repetitions per configuration, alternate run order, and report variation. Collect enough individual transfer samples to estimate tail latency. Record compute and network waits separately with local monotonic clocks. Do not subtract timestamps from different computers.

Publish a result only when the configuration and test method can be reproduced. Label estimates explicitly. Keep the local path available whenever distribution would make a supported job slower.

## Release checklist

The public repository should start from a clean history. Keep development machines, private experiments, and model files outside it.

### Before the first public push

- [ ] Confirm the project name and check the provisional service name against the [IANA registry](https://www.iana.org/assignments/service-names-port-numbers/service-names-port-numbers.xhtml) before wider distribution.
- [x] Choose an [open-source license](https://opensource.org/licenses), add its full text, and review dependency and model redistribution terms. [GitHub's licensing guide](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository) explains why a public repository needs a license.
- [x] Add ignore rules for local state, credentials, signing files, build output, model weights, captures, and diagnostic logs.
- [x] Keep all documentation, UI strings, example data, and contributor instructions in English. Use relative paths and platform configuration APIs. Generate test identities at runtime.
- [ ] Review tracked files and history for secrets, personal details, machine-specific paths, network identifiers, and private screenshots. Enable [secret scanning](https://docs.github.com/en/code-security/secret-scanning/introduction/about-secret-scanning) and [push protection](https://docs.github.com/en/code-security/secret-scanning/introduction/about-push-protection) where available.

### Before the first downloadable build

- [ ] Provide simple install, update, and removal instructions for each tested platform. Verify them on clean machines. Document how to stop sharing and delete remembered device identities.
- [ ] Add contribution guidance, a private security reporting process, and a short explanation of what providers can see.
- [ ] Run automated build, protocol, quota, and lifecycle tests on all supported platforms. Use simulated peers in continuous integration and real machines for multicast, notification, and physical-link tests.
- [ ] Verify discovery, consent, transfers, and revocation on an isolated LAN. Confirm that each peer works alone and that direct sessions survive the loss of an unrelated peer.
- [ ] Complete an independent review of pairing, local caller isolation, and lease enforcement. Check signed release packages and publish a compatibility table that distinguishes tested, untested, and unsupported combinations.

## License

Ramo is available under the [MIT License](LICENSE). Sparkle and its bundled components retain their [upstream licenses](https://github.com/sparkle-project/Sparkle/blob/2.11.1/LICENSE). The desktop builds also include third-party dependency notices. No model weights are distributed.

## First contribution

Run the local example and tests. For a first change, add a deterministic test case to the existing simulation. Use generated data, advance the clock explicitly, and check both the operation result and each peer's remaining allocation. Before submitting, run the formatting and lint checks with Rustfmt and Clippy installed.

```sh
cargo fmt --all -- --check
cargo clippy --offline --locked --all-targets -- -D warnings
```
