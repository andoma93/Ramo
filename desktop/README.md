# Ramo for Linux and Windows

**Developer preview 0.39.0.** Use matching builds on both computers. See the [wire protocol](../agent/README.md) for compatibility. Keep each release's executables together. Physical cross-platform validation remains open.

The desktop preview uses a Tk window and two local executables. The window exchanges newline-delimited JSON with its own `ramo-agent` child over private pipes. The agent owns discovery, device identities, pairing, approvals and worker supervision. Storage uses `ramo-worker`. Optional CPU execution uses a dedicated child of the agent. Closing the window ends every session.

## Start a cluster

1. Keep the entire extracted **Ramo** directory together, including `_internal`. Open **Ramo** on Linux or **Ramo.exe** on Windows as an ordinary desktop user. Open **Settings** and check your networks on both computers. Ramo discovers peers and shares resources on the selected links. Choose **Apply** after changing the selection. This ends current sessions.
2. On the requesting computer, select an available peer under **Cluster → Nearby computers** and choose **Pair computer**. If a computer is already trusted, choose **Pair another computer…** to show nearby peers. Pairing uses a 1 MiB test for 60 seconds. Compare the entire fingerprint in **Borrowing** with **My fingerprint…** on the other screen. Cancel if they differ. Choose **Confirm and request**.
3. On the other computer, open **Review incoming request**. Verify the requesting computer’s full fingerprint and choose **Trust computer…** to allow future requests until revoked. For a one-time test choose **Allow once**. Use **Decline** if unsure.
4. To use the cluster in either direction, choose **Trust computer…** on the requesting computer too. This action appears under **Borrowing** for an active session with a paired computer, or under **Devices** for a remembered computer. Review the fingerprint and scope before confirming. End the pairing test with **Stop**.
5. The initial selection includes all trusted computers. To limit requests to a specific set, choose **New cluster…**, name it, select one to eight trusted computers and choose **Save cluster**. The saved cluster becomes active. Choose a different cluster from the list to switch. **Edit…** changes its name or members. **Delete…** returns to all trusted computers and keeps existing permissions.
6. For a RAM test, enter a total in MiB and choose **Borrow from cluster**. The agent picks available trusted members and can split the request between computers. Each active session has its own **Stop** button. Once the grants are ready, each runs a synthetic memory test automatically. Open **Borrowing** for the measured transfer rate and verification result.

Each computer can coordinate its own selection of up to 16 saved clusters and serve other trusted computers. Selections are local. Offline members remain in the group. **Rename this computer…** updates the name shared with trusted computers on the next authenticated status refresh. Choose a printable name of 1 to 32 characters. Identities and trust stay tied to fingerprints, even if two computers have the same name.

## Share RAM from this computer

Ramo reserves memory on demand. **Memory risk** controls how much of the live maximum is available for a new grant. The live maximum accounts for the host reserve and the 65536 MiB per-grant ceiling. The agent checks available memory again at admission. A connected computer can have zero capacity while busy or under pressure.

| Memory risk | Share of live maximum |
| --- | ---: |
| Low | 40% |
| Medium | 65% |
| Medium-high (default) | 85% |
| High | 100% |

On first launch, Ramo can select eligible local network adapters. **Select local networks** adds eligible adapters to your selection. With a saved local identity, Ramo restores matching links and risk after checking the local session and memory. A temporary identity cannot save preferences, clusters or trust. A live system without persistent storage loses saved choices on reboot.

**Stop** ends one session. **Stop all** ends sessions and clears the network selection. Both keep saved trust. **Devices** lets you review and revoke permissions. The **Pending**, **Sharing** and **Borrowing** tabs appear only when relevant.

The same adapter can see the same private subnet on different networks. Use **Stop all** before moving to an untrusted network.

## Run DeepSeek on Linux

On Debian 13 amd64, close any old copy and install the [Debian package](../linux-vulkan/README.md#install-on-the-pc). Open **Settings → DeepSeek V2 Lite · AMD GPU** and choose **Set up…**. This optional provider runs the final four layers with a supported AMD Vulkan device. A separate local confirmation allows the pinned model and GPU. **Turn off** ends access and keeps the model files. **Remove files…** deletes the local copy. A mutually trusted Mac can request these layers when at least 2048 MiB is available to share. Computers without a supported GPU can still share RAM.

## Read the Nearby list

When offering memory, Ramo advertises a temporary alias, the app version, the OS family and a short OS release when available, and the protocol version. Anyone on the selected local link can see these details. Choose **Options** to show the **Ramo** and **Links** columns. A dash in **Ramo** or **System** means that the other computer did not advertise that information.

**Protocol** shows the advertised version and whether this client can use it. Computers with the same protocol can have different app versions. Select an online, compatible computer to enable **Pair computer**. Choose **Options** for a direct **Request memory** test. An incompatible record remains visible so you can check which computer needs an update. Discovery details are unverified. Ramo checks the actual protocol and certificate on the direct connection.

## Follow a cluster

Choose **Activity** in the top bar to open a live, read-only view of this Ramo window's connections. Leave it open during a transfer or benchmark. It uses existing agent updates and sends no extra requests or probes.

- **Active grants** includes sessions that are ready or testing. Two grants in opposite directions with the same verified identity count as two grants and one peer. Requests in review are counted separately. Nearby computers without active grants are excluded.
- **Local RAM estimate** uses the share of local RAM outside the current available-memory estimate. If the estimate is missing or there is no measurable headroom, the reading is **Unknown**. **Worker RSS** shows the local provider process's resident memory when measured.
- **Borrowed storage** and **Shared storage** compare the allocated bytes in each direction with the corresponding granted capacity. The totals cover RAM tests and SDK storage. CPU grants appear separately in the table. Grant sizes, allocated bytes and resident memory measure different things and should never be added together.
- **This computer** shows local CPU threads and the OS display label. CPU and GPU utilization and peer-wide RAM load are unavailable. The workload counts show approved sessions, including idle grants.
- **Borrow #** matches the provider number in **Borrowing**. **Sharing** is an incoming grant. The peer prefix helps distinguish sessions. Always use the full fingerprint for approval. **RTT ms** and **MiB/s** come from the selected route's median round trip and aggregate two-way throughput test. These measurements stay fixed during a grant. A dash indicates no measurement.

Use the main window for approvals, revocation and tests. The cluster view clears its readings while the agent applies settings or stops. Press Esc to close the view.

## Hardware, routes and scheduling

Choose **Settings → Diagnostics** for the local CPU, display label, available memory estimate and host reserve. Linux and Windows support RAM grants and a synthetic CPU benchmark in this desktop. The CPU and display names are OS labels. A display name does not verify drivers, GPU compute support or usable video memory. On supported Linux hosts the optional DeepSeek provider requires separate local setup. To check a specific pair, run **Test memory** or **Run benchmark** with the corresponding approved workload.

After approval, the requester can see the provider's OS, architecture, logical CPU count and total RAM rounded down to whole GiB. A trusted computer can query the chosen Ramo name, OS family, shareable MiB, GPU availability and model readiness. Local CPU and graphics hardware names stay on the provider.

After the first test or scheduled batch, select a provider in **Borrowing** and open **Settings → Diagnostics** to compare eligible paths. The selected path carries all data for that grant. Storage favors combined throughput. CPU operations favor low median and p95 latency.

For an active CPU lease choose a **Goal** and **Run scheduler**. This demo schedules eight independent jobs between this computer and the selected provider. See [the scheduling guide](../SCHEDULING.md) for the selection rules.

The packaged Linux and Windows apps can store Qwen3 expert weights under an **SDK application data** grant. The requester uses the [Python SDK](../sdk/) and runs the model. Delegating the expert computation requires a separate grant on an Apple silicon Mac with Metal and macOS 15 or later. Its desktop app includes the native helper. Neither provider mode requires installing Python or a model on the provider.

## Request an individual test

Under **Cluster → Nearby computers**, choose **Options** to set a test amount and duration or to select a specific link. **Request MiB** starts at 256 MiB and can reach 65536 MiB. Choose **Request memory**. If discovery is unavailable, choose **Enter address…**, select an enabled link and enter the lender's local IP address and port. Select the corresponding link in **Settings** on the lender to see its address.

Enter 1–600 seconds for a timed grant. **Stay connected if trusted** requests a session with **No time limit** if the provider grants full trust. Otherwise the entered seconds apply, subject to the provider's approval. Turn this option off to request a timed session even with a trusted computer. All sessions remain subject to revocation, disconnection and local safety checks.

If the provider can only offer a smaller amount, check it before choosing **Accept offer**. On the requester, use **Test memory** to test the grant. Use synthetic data only.

The window always exposes incoming decisions. Linux uses `notify-send` when available. Windows uses a temporary [notification area icon](https://learn.microsoft.com/en-us/windows/win32/api/shellapi/ns-shellapi-notifyicondataw) for a local alert. Neither alert includes peer details or approves a request. Notifications may be suppressed. The window shows whether the local identity is temporary.

## Choose who can use this computer

**Allow once** covers only this request. A remembered fingerprint alone gives no ongoing access. Trust requires a saved local identity, a reviewed fingerprint and explicit confirmation. It replaces any previous permission for that identity and persists across restarts. A changed identity needs its own review. Automatic approvals require a selected network and enough memory.

**Trust computer…** lets this identity use all supported workloads on every link you enable, including RAM, SDK storage, Mini MoE CPU and adaptive expert placement, without another prompt. It also permits sessions with no time limit when requested. A smaller offer for the current request does not cap future requests. If the requester asked to stay connected, trusting it removes the countdown even on a reduced offer. You can also select an unblocked paired computer in **Devices** and choose **Trust computer…**.

On subsequent requests, the requester can skip **Confirm and request** for a paired computer when Ramo verifies trust on either side of the connection. This applies only to the exact request you just started on an enabled link. The provider independently checks permission and capacity. To allow both directions automatically, trust the other identity on each provider. A changed offer still requires **Accept offer**.

**Pending** shows whether the requester reports a desktop, SDK or temporary caller. A temporary identity can use **Allow once**. Trust follows the verified fingerprint. Older SDKs may still use a separate fingerprint. If a request needs approval again, compare the full fingerprint with the **Trusted** record in **Devices**. Revoke any obsolete approvals you no longer need.

## Use the same computer identity for SDK requests

1. Pair the computers in Ramo. On the provider, choose **Trust computer…** if you want subsequent requests from that fingerprint to run without another approval.
2. On the requester, select the links to use and click **Apply**. Keep Ramo open.
3. Choose **Devices → Enable SDK & benchmarks…** on the requester. Review this computer's fingerprint and confirm. Use the matching [SDK](../sdk/) with the packaged agent.

This setting starts off and persists across launches. Enabling it lets programs running under your OS account request resources as this computer from paired devices on selected networks. Providers apply the same trust decisions and limits as for the desktop. Each SDK client opens its own outbound sessions. It cannot join desktop sessions or approve incoming work.

Closing Ramo or using **Stop all** pauses this access. Choose **Devices → Disable SDK & benchmarks** to stop it across launches. Saved computer trust remains in place. To remove the provider's permission, use **Revoke access** on that computer.

## Review or revoke access

- **Sharing** identifies a request approved by a saved permission. **Stop sharing** ends only that grant. **Stop all** also disconnects selected networks. Saved permissions remain available when you reconnect.
- In **Devices**, select a **Trusted** or **Saved limits** record to inspect its scope. **Revoke access** removes the permission and ends that device's incoming grant. Other providers and outgoing grants stay active. **Block** or **Forget** also ends outgoing sessions with that computer.
- If changing a saved decision fails, the last saved records remain visible. Automatic approvals pause and **Devices** marks affected permissions **Suspended**. When **Retry saving** is available, use it before quitting to retry pending revocations, blocks and removals. Check that the warning clears and review the records again. Earlier permissions can return after restart if the change was never saved.

## Use several providers

Use **Borrow from cluster** for automatic selection. In **Borrowing**, use the selector to inspect each provider, its approved amount, remaining time and route. The tab shows the combined memory quota. Each desktop agent can have up to eight outgoing providers and one incoming grant at a time. A lost interface ends sessions using that link. Applying network changes resets all sessions.

A request labelled **SDK application data** permits blocks supplied by the calling program. Approve only a trusted requester. This can include a layer of trained expert weights. The provider stores bytes and does no inference for this grant. The [Python SDK](../sdk/) command `demo --providers 2 --partial --hold` keeps test blocks open across checks so you can verify a surviving read after revocation.

## Try the CPU benchmark

1. In **Cluster → Options**, select **Mini MoE v1 on both CPUs** and request at least 16 MiB. Select **Adaptive placement** only if you want to test expert moves. Start the request and compare fingerprints.
2. On each review screen, inspect the amount, duration and workload. Confirm **Use model** and **Use CPU** separately. If adaptive placement was requested, both owners must also consent to **Move experts**. Decline if you do not want that permission. The requester must accept any reduced terms.
3. In **Borrowing**, select the active CPU provider. Choose **Benchmark repetitions** from 1 to 20 and click **Run benchmark**. Each grant starts at 3 and keeps your choice until it closes, even when you switch providers. Use **Cancel** or **Stop sharing** to end the session. A memory-only grant cannot run a model.

The [synthetic model](../agent/inference/) uses generated weights, eight experts and integer IDs. The experiment compares one pair of CPUs at a time. GPU access is disabled. See the [benchmark notes](../BENCHMARKS.md) for the selection rule and the [separate local backend experiments](../backends/README.md) for MLX and llama.cpp. No trained model is included.

## Desktop requirements and limits

- **Linux** targets a local graphical session with systemd-logind and a screen locker that updates [LockedHint](https://www.freedesktop.org/software/systemd/man/252/org.freedesktop.login1.html). The app checks `loginctl` for an active, unlocked, local session. An unavailable session check prevents sharing. A desktop that fails to report its lock state may give an inaccurate result. Verify lock behavior on the target desktop before relying on it. Saved identity requires a working Secret Service keyring.
- **Windows** targets a 64-bit Windows 11 session. The client checks the [Windows session state and lock flag](https://learn.microsoft.com/en-us/windows/win32/api/wtsapi32/ns-wtsapi32-wtsinfoex_level1_w) and the smaller of available physical and commit memory from [GlobalMemoryStatusEx](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-globalmemorystatusex). Job Object memory limits are outside this check.
- **Memory** must cover the amount plus the host reserve at approval. The agent rechecks the budget for both manual and automatic grants. The Linux window additionally checks `MemAvailable` and the smaller remaining budget across accessible [cgroup v2](https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html) ancestors under the standard mount, using `memory.high`, `memory.max` and `memory.current`. It does not evaluate cgroup v1.
- **Reset** occurs on detected session lock, sleep, a long pause, or less than 256 MiB free. The UI polls about once per second and rechecks before manual approval. Short changes between polls can be missed. Sustained memory pressure can stop an incoming grant earlier. The window waits for the agent to acknowledge **Apply** or **Stop all** before enabling settings again. After a safety reset, select links and apply settings again to resume in this window. Your saved launch choices stay unchanged. Existing sessions never resume automatically.

## Run from source

Use Python 3.13 with Tk, Go 1.26 or later and Rust. On Linux, install the distribution's Tk support for Python and `libnotify-bin` if you want notifications. Run commands from the repository root. Start the regular desktop build only in a local graphical session.

Linux

```sh
mkdir -p dist
(cd agent && go build -o ../dist/ramo-agent .)
cargo build --locked --release --bin ramo-worker
cp target/release/ramo-worker dist/
# Optional for local CPU development. Required for Linux releases.
sh linux-vulkan/build.sh dist
python3 -B desktop/ramo.py
```

Windows PowerShell

```powershell
New-Item -ItemType Directory -Force dist | Out-Null
go -C agent build -o ../dist/ramo-agent.exe .
cargo build --locked --release --bin ramo-worker
Copy-Item target/release/ramo-worker.exe dist/
python -B desktop/ramo.py
```

## Package and verify

Build on each target OS with the agent and worker staged in `dist`. Linux also requires the [Vulkan build dependencies](../linux-vulkan/README.md#test-and-reproduce). Install [PyInstaller](https://pyinstaller.org/en/stable/usage.html) into a Python environment that includes Tk. The build scripts bundle the header mark and platform icon from [brand](../brand/). Windows also embeds the icon in the executable. The build replaces the generated `dist/Ramo` directory. Distribute that directory as a unit. Preserve executable permissions and symbolic links in Linux archives.

Linux

```sh
python3 -m pip install 'pyinstaller>=6.15,<7'
python3 -B -m unittest discover -s desktop/tests -v
python3 agent/licenses.py
sh linux-vulkan/build.sh dist
sh desktop/build-linux.sh
xvfb-run -a dist/Ramo/Ramo --ui-smoke
```

Windows PowerShell

```powershell
python -m pip install 'pyinstaller>=6.15,<7'
python -B -m unittest discover -s desktop/tests -v
./desktop/build-windows.ps1
$test = Start-Process -FilePath dist/Ramo/Ramo.exe -ArgumentList '--ui-smoke' -Wait -PassThru
if ($test.ExitCode -ne 0) { throw 'Desktop smoke test failed.' }
```

The smoke test checks the packaged helper paths, header mark, network selection, contextual tabs, request options, risk controls, cluster membership, active sessions, discovery columns, protocol compatibility, cluster readings, timed and unlimited requests, temporary callers, trusted reconnection, local SDK consent, benchmark repetitions, saved limits, safety resets and explicit stop with simulated records. It starts no real agent and sends no notifications. A successful smoke test leaves live discovery, transfers, credential storage, sleep, lock, firewall prompts and OS notifications to verify on physical machines. Test both directions for every OS pair before claiming compatibility.
