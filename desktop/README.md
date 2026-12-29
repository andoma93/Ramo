# Ramo for Linux and Windows

**Developer preview 0.37.0.** Use matching builds on both computers. See the [wire protocol](../agent/README.md) for compatibility. Keep each release's executables together. Physical cross-platform validation remains open.

The desktop preview uses a Tk window and two local executables. The window exchanges newline-delimited JSON with its own `ramo-agent` child over private pipes. The agent owns discovery, device identities, pairing, approvals and worker supervision. Storage uses `ramo-worker`. Optional CPU execution uses a dedicated child of the agent. Closing the window ends every session.

## Run DeepSeek on Linux

On Debian 13 amd64, close any old copy and install the [Debian package](../linux-vulkan/README.md#install-on-the-pc). Open **Settings → DeepSeek V2 Lite · AMD GPU** and choose **Set up…**. This optional provider runs the final four layers with a supported AMD Vulkan device. A separate local confirmation allows the pinned model and GPU. **Turn off** ends access and keeps the model files. **Remove files…** deletes the local copy. Enable **Offer memory** with at least 2048 MiB for a trusted Mac. Computers without a supported GPU can still share RAM.

## Share RAM from this computer

1. Open **Nearby**. Check **Limit** and **Live maximum**. The bar shows how much of the live maximum fits under the configured limit. Ramo reserves memory only when needed.
2. Choose **Offer memory…** and review the networks before confirming. To make a change, choose **Networks & limit** first. If no adapter is selected, open **Settings**, choose **Select local networks** or toggle individual links, select **Offer memory** and choose **Apply**.
3. On the other computer, open **Nearby** and request memory. Choose **Review incoming request** on this computer and compare both full fingerprints. New devices require approval. Trusted devices can use saved permissions.

**Turn off offering…** keeps your current browsing setting. **Stop all** also turns off browsing and clears the network selection. Both end current sessions and keep saved trust. **Devices** lets you review and revoke permissions. The **Pending**, **Sharing** and **Borrowing** tabs appear only when relevant.

On first launch, Ramo can select eligible local network adapters and turn on **Browse nearby**. Offering starts off. **Select local networks** adds eligible adapters to your selection. Review the list before choosing **Apply**. With a saved local identity, Ramo restores your roles, matching links and limit after checking the local session and memory. A temporary identity cannot save preferences or trust. A live system without persistent storage loses saved choices on reboot.

The same adapter can see the same private subnet on different networks. Use **Stop all** before moving to an untrusted network.

## Read the Nearby list

When offering memory, Ramo advertises a temporary alias, the app version, the OS family and a short OS release when available, and the protocol version. Anyone on the selected local link can see these details. Choose **Options** to show the **Ramo** and **Links** columns. A dash in **Ramo** or **System** means that the other computer did not advertise that information.

**Protocol** shows the advertised version and whether this client can use it. Computers with the same protocol can have different app versions. Select an online, compatible computer to enable **Request memory**. An incompatible record remains visible so you can check which computer needs an update. Discovery details are unverified. Ramo checks the actual protocol and certificate on the direct connection.

## Follow a cluster

Choose **Cluster** in the top bar to open a live, read-only view of this Ramo window's connections. Leave it open during a transfer or benchmark. It uses existing agent updates and sends no extra requests or probes.

- **Active grants** includes sessions that are ready or testing. Two grants in opposite directions with the same verified identity count as two grants and one peer. Requests in review are counted separately. Nearby computers without active grants are excluded.
- **Local RAM estimate** uses the share of local RAM outside the current available-memory estimate. If the estimate is missing or there is no measurable headroom, the reading is **Unknown**. **Worker RSS** shows the local provider process's resident memory when measured.
- **Borrowed storage** and **Shared storage** compare the allocated bytes in each direction with the corresponding granted capacity. The totals cover RAM tests and SDK storage. CPU grants appear separately in the table. Grant sizes, allocated bytes and resident memory measure different things and should never be added together.
- **This computer** shows local CPU threads and the OS display label. CPU and GPU utilization and peer-wide RAM load are unavailable. The workload counts show approved sessions, including idle grants.
- **Borrow #** matches the provider number in **Borrowing**. **Sharing** is an incoming grant. The peer prefix helps distinguish sessions. Always use the full fingerprint for approval. **RTT ms** and **MiB/s** come from the selected route's median round trip and aggregate two-way throughput test. These measurements stay fixed during a grant. A dash indicates no measurement.

Use the main window for approvals, revocation and tests. The cluster view clears its readings while the agent applies settings or stops. Press Esc to close the view.

## Hardware, routes and scheduling

Choose **Settings → Diagnostics** for the local CPU, display label, available memory estimate and host reserve. Linux and Windows support RAM grants and a synthetic CPU benchmark in this desktop. The CPU and display names are OS labels. A display name does not verify drivers, GPU compute support or usable video memory. The desktop never enables GPU computation. To check a specific pair, run **Test memory** or **Run benchmark** with the corresponding approved workload.

After approval, the requester can see the provider's OS, architecture, logical CPU count and total RAM rounded down to whole GiB. Device names, available memory and the local budget stay on the provider.

After the first test or scheduled batch, select a provider in **Borrowing** and open **Settings → Diagnostics** to compare eligible paths. The selected path carries all data for that grant. Storage favors combined throughput. CPU operations favor low median and p95 latency.

For an active CPU lease choose a **Goal** and **Run scheduler**. This demo schedules eight independent jobs between this computer and the selected provider. See [the scheduling guide](../SCHEDULING.md) for the selection rules.

The packaged Linux and Windows apps can store Qwen3 expert weights under an **SDK application data** grant. The requester uses the [Python SDK](../sdk/) and runs the model. Delegating the expert computation requires a separate grant on an Apple silicon Mac with Metal and macOS 15 or later. Its desktop app includes the native helper. Neither provider mode requires installing Python or a model on the provider.

## Try it on a trusted network

1. Keep the entire extracted **Ramo** directory together, including `_internal`. Open **Ramo** on Linux or **Ramo.exe** on Windows as an ordinary desktop user.
2. Check the selected links under **Settings** on both computers. Enable **Browse nearby** on the requester and **Offer memory** on the lender. Either machine can do both jobs. **Apply** ends all sessions in the app.
3. In **Nearby**, select a compatible computer. Check the amount and duration, then click **Request memory**. Use **Options** to change the defaults or select a specific link. If discovery is unavailable, choose **Enter address…**, select an enabled link instead of **Automatic** and enter the lender's local IP address and port. Select the corresponding link in **Settings** on the lender to see its address.
4. In **Borrowing**, compare the entire remote fingerprint with **My fingerprint…** on the other screen. Verify the reverse direction as well. If the values differ, cancel. The requester chooses **Confirm and request**. The lender opens **Pending**, verifies the identity and chooses **Allow once** or **Decline**. Reduced limits require **Accept offer** on the requester.
5. On the requester, use **Test memory** to test the grant. Use synthetic data only. On the lender, use **Sharing → Stop sharing** to end one grant. **Stop all** also turns off discovery and offering. In **Devices**, select a saved record to see the full fingerprint before blocking or forgetting it.

The window always exposes incoming decisions. Linux uses `notify-send` when available. Windows uses a temporary [notification area icon](https://learn.microsoft.com/en-us/windows/win32/api/shellapi/ns-shellapi-notifyicondataw) for a local alert. Neither alert includes peer details or approves a request. Notifications may be suppressed. The window shows whether the local identity is temporary.

## Choose a memory limit

In **Settings**, drag the slider or type a whole number in MiB. **Limit MiB** sets the local sharing ceiling when you click **Apply**. The initial setting is 1024 MiB, lowered when the first known budget is smaller. Under **Nearby → Options**, **Request MiB** starts at 256 MiB and can reach 65536 MiB (64 GiB). The provider decides what it can offer.

Enter 1–600 seconds for a timed grant. **Stay connected if trusted** is on by default for both discovered computers and manual addresses. It requests a session with **No time limit** if the provider grants full trust. Otherwise the entered seconds apply, subject to the provider's approval. Turn this option off to request a timed session even with a trusted computer. All sessions remain subject to revocation, disconnection and local safety checks.

On the provider, **Suggest** fills in the current recommendation. In **Pending**, the slider also respects the request and your configured limit. Adjust the amount and duration before approving. Changes in available RAM update the risk label and slider range without changing your typed amount. If the estimate is unknown or too low, approval is disabled.

The host reserve is the larger of 512 MiB and one eighth of total RAM. The current maximum is the available memory above that reserve, capped at 65536 MiB. The risk labels compare your amount with this maximum. **Low risk** covers up to 40%, **Moderate risk** up to the 70% recommendation and **High risk** the rest. The estimate can fall to zero under pressure. No setting guarantees physical residency or leaves a fixed amount of RAM free as other applications run.

## Choose who can use this computer

**Allow once** is the default. A remembered fingerprint alone gives no ongoing access. The two options below require a saved local identity, a reviewed fingerprint and explicit confirmation. Each replaces any previous permission for that identity and persists across restarts. A changed identity needs its own review. Automatic approvals require offering to be on and enough room under the current sharing ceiling and live budget.

- **Save limits…** allows repeat requests for the same workload and adaptive setting on the same link. Each request must fit the approved MiB and seconds. Repeated grants can extend use beyond one grant.
- **Trust computer…** lets this identity use all supported workloads on every link you enable, including RAM, SDK storage, Mini MoE CPU and adaptive expert placement, without another prompt. It also permits sessions with no time limit when requested. A smaller offer for the current request does not cap future requests. If the requester asked to stay connected, trusting it removes the countdown even on a reduced offer. You can also select an unblocked paired computer in **Devices** and choose **Trust computer…**.

On subsequent requests, the requester can skip **Confirm and request** for a paired computer when Ramo verifies trust on either side of the connection. This applies only to the exact request you just started on an enabled link. The provider independently checks permission and capacity. To allow both directions automatically, trust the other identity on each provider. A changed offer still requires **Accept offer**.

**Pending** shows whether the requester reports a desktop, SDK or temporary caller. A temporary identity can use **Allow once**. Trust follows the verified fingerprint. Older SDKs may still use a separate fingerprint. If a request needs approval again, compare the full fingerprint with the **Trusted** record in **Devices**. Revoke any obsolete approvals you no longer need.

## Use the same computer identity for SDK requests

1. Pair the computers in Ramo. On the provider, choose **Trust computer…** if you want subsequent requests from that fingerprint to run without another approval.
2. On the requester, select the links to use, enable **Browse nearby** and click **Apply**. Keep Ramo open.
3. Choose **Devices → Enable SDK & benchmarks…** on the requester. Review this computer's fingerprint and confirm. Use the matching [SDK](../sdk/) with the packaged agent.

This setting starts off and persists across launches. Enabling it lets programs running under your OS account request resources as this computer from paired devices on selected networks. Providers apply the same trust decisions and limits as for the desktop. Each SDK client opens its own outbound sessions. It cannot join desktop sessions or approve incoming work.

Closing Ramo or turning off **Browse nearby** and clicking **Apply** pauses this access. Choose **Devices → Disable SDK & benchmarks** to stop it across launches. Saved computer trust remains in place. To remove the provider's permission, use **Revoke access** on that computer.

## Review or revoke access

- **Sharing** identifies a request approved by a saved permission. **Stop sharing** ends only that grant. **Stop all** also turns off offering and browsing. Saved permissions remain available when you choose to offer again.
- In **Devices**, select a **Trusted** or **Saved limits** record to inspect its scope. **Revoke access** removes the permission and ends that device's incoming grant. Other providers and outgoing grants stay active. **Block** or **Forget** also ends outgoing sessions with that computer.
- If changing a saved decision fails, the last saved records remain visible. Automatic approvals pause and **Devices** marks affected permissions **Suspended**. When **Retry saving** is available, use it before quitting to retry pending revocations, blocks and removals. Check that the warning clears and review the records again. Earlier permissions can return after restart if the change was never saved.

## Use several providers

Leave the first lease open and request a different computer in **Nearby**. In **Borrowing**, use the selector to inspect each provider, its approved amount, remaining time and route. The tab shows the combined memory quota. Each desktop agent can have up to eight outgoing providers and one incoming grant at a time.

For a two-provider check, request 256 MiB from each. Have one owner reduce the offer to 128 MiB. Accept the new limits and check for 384 MiB total. Stop sharing on the second provider and test the first again. Its 256 MiB grant should remain available. A lost interface ends sessions using that link. Changing settings explicitly still resets all sessions.

A request labelled **SDK application data** permits blocks supplied by the calling program. Approve only a trusted requester. This can include a layer of trained expert weights. The provider stores bytes and does no inference for this grant. The [Python SDK](../sdk/) command `demo --providers 2 --partial --hold` keeps test blocks open across checks so you can verify a surviving read after revocation.

## Try the CPU benchmark

1. In **Nearby → Options**, select **Mini MoE v1 on both CPUs** and request at least 16 MiB. Select **Adaptive placement** only if you want to test expert moves. Start the request and compare fingerprints.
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

The smoke test checks the packaged helper paths, header mark, network selection, contextual tabs, request options, memory controls, discovery columns, protocol compatibility, cluster readings, timed and unlimited requests, temporary callers, trusted reconnection, local SDK consent, benchmark repetitions, saved limits, safety resets and explicit stop with simulated records. It starts no real agent and sends no notifications. A successful smoke test leaves live discovery, transfers, credential storage, sleep, lock, firewall prompts and OS notifications to verify on physical machines. Test both directions for every OS pair before claiming compatibility.
