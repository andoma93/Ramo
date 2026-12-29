# How Ramo works

[Desktop guide](GUIDE.md) · [Protocol v3](agent/README.md) · [Model routing](CLUSTER_MODELS.md#automatic-routing) · [Memory budgets](RESOURCES.md#choose-a-limit)

## Architecture

Ramo is local-first and peer-to-peer. Each app keeps its settings, paired identities, quotas, and approvals on its own device. Jobs use direct links between participating peers. Discovery, consent, and execution work without internet access, an account, a cloud service, a central directory, a relay, or a permanent leader.

The coordinator requests a specific operation from the provider. These roles last for one job. Each desktop can perform both roles concurrently. An application can use the memory service independently of inference.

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

| Component | Responsibility | Implementation |
| --- | --- | --- |
| Desktop app | Discovery list, requests, notifications, and stop controls | SwiftUI on macOS and Tk on Linux and Windows |
| Shared core | Device records, permissions, quotas, protocol, and connection policy | Go agent and Rust memory store |
| Platform adapters | Network interfaces, discovery, credentials, notifications, and memory pressure | Native OS APIs behind narrow interfaces |
| Local bridge | Let a local app request an approved operation | Private desktop pipes and an optional account-local SDK socket |
| Memory store | Hold temporary blocks owned by one session | Bounded in-memory allocations in a separate worker |
| Compute adapter | Run a named operation on data already held by a provider | A supervised CPU worker, Metal on Apple silicon or a Vulkan worker on Linux |

The desktop owns the consent UI. Discovery and sharing operate together on selected networks. Changing network selection ends active sessions. Disconnecting all networks also withdraws announcements. Either owner can end an individual grant at any time.

The desktop app and integrated SDK use **one computer fingerprint per OS account**. Pair once in the desktop apps. On the requester, enable **SDK & benchmarks** under **Fingerprint & devices** on macOS or **Devices** on Linux and Windows. Keep Ramo open and select only the networks you intend to use. The provider can reuse its existing desktop trust, including for Qwen3. A one-time or limited approval keeps its original scope.

While enabled, other programs under your OS account can request resources from paired computers. They get isolated sessions and cannot use the SDK to approve requests, edit pairings or obtain the private key. Turning this off ends integrated sessions and preserves computer trust. Peer commands use this mode by default. Python callers opt in with `Client(persistent=True, reconnect=True)`. See [SDK setup and upgrades](sdk/README.md#use-one-computer-identity).

### Platform choices

| Platform | Discovery and publishing | Consent | Initial target |
| --- | --- | --- | --- |
| macOS | Multicast DNS on selected links | [UserNotifications](https://developer.apple.com/documentation/usernotifications/declaring-your-actionable-notification-types) and a SwiftUI window | Two Macs over Wi-Fi, Ethernet and IP over Thunderbolt |
| Linux | Multicast DNS on selected links | [Desktop notifications](https://specifications.freedesktop.org/notification/latest-single/) when available and a Tk window | Local graphical session with logind |
| Windows | Multicast DNS on selected links | Local notification area alert and a Tk window | Windows 11 as an ordinary user |

The [protocol](agent/README.md) and [validation matrix](VALIDATION.md) distinguish implemented behavior from validation on real hardware.

## Model execution

The desktop and [OpenCode](integrations/opencode/README.md) use the same [placement policy](agent/placement.go). Each request considers one Mac alone or the Mac with one compatible trusted member. The local coordinator checks the active group, the model revision, GPU support, memory pressure and the route. There is no global queue.

| Execution | Work on the requesting Mac | Work on a second computer |
| --- | --- | --- |
| Local DeepSeek V2 Lite BF16 | Two Metal workers read the same files, with 15 layers followed by 12 | None |
| Two Macs | First layers and tokenization | Remaining layers, final projection and token choice on Metal. The boundary depends on memory tiers. |
| Mac with Linux AMD GPU | First 23 DeepSeek layers and tokenization | [Last four layers and output head](linux-vulkan/README.md) with Vulkan and CPU support |

![DeepSeek V2 Lite transferring one 4 KiB activation per position to a Linux provider and receiving one token ID during decode](brand/DeepSeek.svg)

Both sides keep a verified checkpoint on disk and cache attention state for their own layers. The [generation path](agent/large_generation.go) sends a 4 KiB activation per position. A provider returns a marker during prompt processing or a token ID when a prediction is due. These derived values can disclose prompt information. The separate [SDK experiments](MODELS.md) can also upload selected weights with approval.

During prompt processing, several input positions are already known. The requester can start the next while the provider finishes the previous one. [Two measured links](agent/multipath.go) can carry different rows if the predicted saving covers setup. The provider preserves position order. Reply tokens require a round trip before the next position can start. See the [transfer measurements](TRANSPORT.md).

The agent estimates completion time from startup, input length and the reply limit. It can try a prepared peer after measuring the local route. Once both routes are measured, switching for speed requires a predicted saving above 5%. A peer can also supply capacity when local execution cannot fit. Timings expire after 15 minutes. A failure lowers priority for 45 seconds. Setup can select another eligible route. Processing an input commits the request to that route and an interruption stops the answer.

## Discovery

Use [DNS-based Service Discovery](https://www.rfc-editor.org/rfc/rfc6763.html) over [Multicast DNS](https://www.rfc-editor.org/rfc/rfc6762.html) on each allowed local link. Bonjour is the Apple implementation of this approach. No central directory is required.

1. **Select networks.** A new installation with a persistent identity selects eligible private or link-local connections. The owner can deselect each one. On macOS, handle [local network privacy](https://developer.apple.com/documentation/technotes/tn3179-understanding-local-network-privacy) separately from notification permission.
2. **Advertise little.** Use `_ramo._tcp` as a provisional development service type. Publish a temporary display alias, run ID, app version, platform, coarse OS release, protocol version and service port through DNS-SD. See [the TXT fields](agent/README.md#discovery). Nearby shows version compatibility before selection. Older v3 announcements remain eligible with unknown details. Other versions are listed but cannot be selected. Keep personal names, permanent identifiers, hardware inventory, model names, memory totals, and credentials out of announcements. Explain that OS network records may still expose a host name.
3. **Keep every route.** Track service instance, local interface index, address family, scoped address, port, and expiry. Preserve the zone for link-local IPv6. Remove stale routes on withdrawal, expiry, sleep, and interface changes.
4. **Verify identity.** Treat announcements as hints. Group tentative matches visually, then merge confirmed routes only when the remote device proves the same identity. Two computers with the same display name must stay distinct. Never copy trust from an address or alias.
5. **Choose a path.** After approval, measure round-trip time, variation, and useful throughput with bounded probes. Bind each trial to its intended interface and check the actual route. For compute, prefer the lowest sum of median and p95 round-trip time. For storage, prefer high throughput. Allow a manual override.
6. **Handle changes.** Keep the selected routes for the life of the grant. A lost control or data route ends the affected grant. Request a fresh lease to reconnect. Other sessions on unaffected links continue.

Wi-Fi, Ethernet, and an active [Thunderbolt IP bridge](https://support.apple.com/guide/mac-help/mchld53dd2f5/mac) can all carry the same protocol. Discover usable IP paths through the OS. If the OS cannot identify the physical link, show **Wired** or **Unknown**. Test Thunderbolt between Macs first. Other combinations require explicit compatibility tests.

Multicast discovery normally stays on the local link. Offer **Enter address** when multicast is filtered. Manual entry still requires direct reachability on an allowed network, verification, and consent. A firewall, guest isolation, or separate LANs can prevent a connection. Show which check failed when the OS can tell.

If no peer is reachable, keep local work available. For a job that needs more resources, report the shortfall and offer a retry. Never queue requests for offline peers or forward traffic through another device.

## Permissions

Discovery, pairing, and resource access are separate decisions. Remembering a device only helps recognize it next time. Each request needs either a one-time approval or an explicit matching [standing permission](RESOURCES.md#grant-and-revoke-access).

### Request flow

1. The coordinator selects a device and sends a bounded request with an ID, requested operations, maximum bytes, purpose, and duration. A request may ask for memory alone.
2. Unless a matching rule applies, the provider receives the request directly, adds it to **Pending**, and asks its own OS to show a **local notification**. All notifications originate on the device displaying them. An offline peer receives no alert.
3. On first contact, both owners verify the device identities on their screens. A changed identity requires new verification. The local user must unlock the device to approve.
4. The provider may reduce the requested quota or duration. If limits change, the coordinator must accept the reduced offer before any allocation. Declining, dismissing, or ignoring a notification never grants access.
5. The provider issues a **lease** tied to the verified requester, allowed operations, final quota and agreed duration. A trusted requester may ask to keep the session open until disconnected or revoked. A lease identifier alone grants nothing.
6. Either party may close the session. The provider can revoke it locally, even while disconnected. Cancel queued work, reject further operations, discard late responses, release buffers, and report a reason to the coordinator when reachable.

The app handles [notification permission on macOS](https://developer.apple.com/documentation/usernotifications/asking-permission-to-use-notifications) separately from discovery. If notifications are disabled, keep the request visible in the app. Linux desktops may lack notification buttons. Windows notifications must run in a non-elevated app. Creating a standing permission requires an active approval screen.

### Preview limits and defaults

| Setting | Initial value | Reason |
| --- | --- | --- |
| Incoming request | Expires after 60 seconds | Prevent stale approvals |
| Memory | Medium-high by default, up to 85% of [live headroom](RESOURCES.md#choose-a-limit) after the host reserve | Keep headroom for local work |
| Standing permission | Off | Require explicit consent for each scope |
| Session | Up to 10 minutes, or no time limit by agreement for trusted computers | Timed requests keep their deadline |
| Concurrent leases | One incoming grant per desktop agent and up to eight outgoing providers per agent | Keep local accounting simple while allowing both roles |
| Lost connection | Release immediately on detection in the desktop preview | A new request is required after a lost connection |
| Provider sleep, logout, agent restart, or explicit stop | End the lease | Avoid restoring an old grant |
| Catalog model access | Separate approval per revision | Keep model preparation and use under local control |

The provider enforces the agreed duration. A lost session cannot be resumed. A stopped or expired session always requires a fresh request. The provider rate-limits prompts and lets owners block unwanted devices.

### Trust and privacy

- Use a maintained [TLS 1.3](https://www.rfc-editor.org/rfc/rfc8446.html) implementation. Keep the first contact restricted to pairing and review. For the prototype, compare the full certificate fingerprints on the two screens in both directions. Store verified public identities locally and require mutual authentication for data transfers. Have the pairing design reviewed before release.
- Store the desktop identity in the OS credential store. If protected storage is unavailable, disable remembered pairing and the integrated SDK. Python `Client()` and the explicit CLI `--temporary` option use fresh one-time identities. Forgetting a device ends its active leases and removes the pairing.
- Treat providers as trusted with the data they receive. Transport encryption protects traffic in transit. A provider with control of its machine may inspect data in use. Explain this before sending model data or prompts. Revocation cannot retract bytes already delivered.
- Keep diagnostics local and opt-in. Exclude prompts, payloads, keys, device names, network addresses, and file locations from exported logs. Use synthetic data for public reports.

## Memory

The provider allocates fresh buffers inside a Ramo worker. An app using the SDK can put data into those buffers and read it back while its lease is valid. Existing apps will still see the same amount of local system RAM. Ramo never exposes physical addresses, another process's memory, or arbitrary files.

The preview enforces a payload quota per storage worker. It does not combine RAM into a shared address space. The 16 MiB minimum for compute is a grant threshold. The Go worker's memory target is a soft limit, and process memory can exceed that target.

### Resource design goals

1. **Set a ceiling.** Each owner sets and enforces a local quota. Never count borrowed memory toward the amount a peer can offer. Before accepting a lease, subtract existing reservations, worker overhead, and a safety margin from the current budget. Recheck under a single accounting lock when reserving bytes. Reject requests that no longer fit.
2. **Allocate on demand.** Show reserved bytes, allocated bytes, and observed resident memory separately. Count staging buffers, in-flight transfers, and model workspaces. Limit concurrent transfers. Zero new buffers before exposing them.
3. **Respect the hardware.** On unified-memory devices, charge CPU and GPU allocations against one shared budget. On discrete GPUs, track host RAM and VRAM separately, including any copies. Keep GPU access off unless specifically requested and approved.
4. **Protect the owner.** Stop new allocations under pressure, notify the coordinator, and reclaim memory if needed. Monitor [macOS memory pressure](https://developer.apple.com/documentation/dispatch/dispatchsourcememorypressure), evaluate [Linux cgroup limits](https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html) where available, and test [Windows Job Objects](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects). Enforce quotas inside Ramo on every platform.
5. **Expect loss.** Keep a source copy of important data. A provider can disappear at any time. Ramo does not intentionally write shared blocks to disk. The OS may still swap pages or capture a crash dump. Make no guarantee of physical residency or forensic erasure.

### Python SDK

See the [API guide](sdk/README.md) and [runnable example](sdk/sample.py). The SDK can skip the verification callback when reconnecting with a paired certificate and current provider trust. Reduced terms still need a separate decision. After approval, an application can use the following code with a memory lease.

```python
data = bytes(range(256)) * 16
with lease.allocate(len(data)) as block:
    block.write(data)
    if block.read() != data:
        raise RuntimeError("Read-back mismatch")
```

The context manager releases the block. The agent publishes a block only after the final sequential write. Commands and `client.refresh()` detect lost grants. Catch `LeaseEnded` to discard affected handles and keep using other providers. A failed transfer raises an error. For large reads, iterate over `block.chunks()`.

### Protocol contract

| Phase | Allowed operations | Required behavior |
| --- | --- | --- |
| Discovery | Browse, resolve | Collect candidates without exposing private capabilities |
| First contact | Negotiate version, request review, verify identity, cancel | Reject incompatible versions and any data operation |
| Approved session | Confirm limits, inspect permitted capabilities, check status | Match both identities, the request, and the final grant |
| Memory | Allocate, write, read, release | Check ownership, byte limits, offsets, and expiry for every block |
| Compute | Predict or benchmark the built-in model | Require matching model revision, explicit CPU consent and separate approval for adaptive placement |
| Model stages | Run a fixed expert bank, consecutive layers or a catalog stage | Check the workload, trust, permissions, model and capacity on the provider |
| End | Close, revoke, expire | Reject new work, cancel pending work, and release all resources |

[Protocol v3](agent/README.md) uses separate TLS control and data connections. Each lease authorizes one workload. The storage worker accepts bounded binary chunks. The CPU worker accepts a fixed set of numerical operations. Neither grant can enable the other workload.
