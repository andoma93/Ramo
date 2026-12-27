# Ramo for Linux and Windows

**Developer preview 0.7.0.** Upgrade both computers to [protocol v3](../agent/README.md). Peers running 0.3.x cannot join. Keep each release's executables together. Physical cross-platform validation remains open.

The desktop preview uses a Tk window and two local executables. The window exchanges newline-delimited JSON with its own `ramo-agent` child over private pipes. The agent owns discovery, device identities, pairing, approvals and worker supervision. Storage uses `ramo-worker`. Optional CPU execution uses a dedicated child of the agent. Closing the window closes the pipe. A new launch starts with sharing off.

## Hardware, routes and scheduling

Choose **Diagnostics** for the local CPU, display label and memory estimate. When a provider approves a grant, the requester can see its OS, architecture, logical CPU count and total RAM rounded down to whole GiB. CPU and GPU labels and available memory stay local.

After the first test or scheduled batch, select a provider in **Borrowing** and open **Diagnostics** to compare eligible paths. The selected path carries all data for that grant. Storage favors combined throughput. CPU operations favor low median and p95 latency.

For an active CPU lease choose a **Goal** and **Run scheduler**. This demo schedules eight independent jobs between this computer and the selected provider. See [the scheduling guide](https://github.com/andoma93/Ramo/blob/v0.7.0/SCHEDULING.md) for the selection rules. Linux and Windows can provide application memory for the Qwen3 storage experiment. The optional Qwen3 compute provider requires an Apple silicon Mac running MLX.

## Try it on a trusted network

1. Keep the entire extracted **Ramo** directory together, including `_internal`. Open **Ramo** on Linux or **Ramo.exe** on Windows as an ordinary desktop user.
2. On each computer, choose a trusted link under **Trusted links**, then click **Toggle selected link**. On the lender, enable **Offer memory** and set a limit in MiB. On the requester, enable **Browse nearby**. Click **Apply** on each. Either machine can do both jobs. Applying changed settings ends all sessions in the app.
3. In **Nearby**, select the other computer, choose the amount and duration, leave the CPU and adaptive options off, then click **Request memory**. If discovery is unavailable, choose an enabled link instead of **Automatic**. Enter the other computer's local IP address and port and click **Review**. Select the corresponding link on the other computer to see its address.
4. In **Borrowing**, compare the entire remote fingerprint with **This computer's fingerprint** on the other screen. Verify the reverse direction as well. If the values differ, cancel. The requester chooses **Confirm and request**. The lender opens **Pending**, verifies the identity and chooses **Allow once** or **Decline**. Reduced limits require **Accept offer** on the requester.
5. On the requester, use **Test memory** to test the grant. Use synthetic data only. On the lender, use **Sharing → Stop sharing** to end one grant. **Stop all** also turns off discovery and offering. In **Devices**, select a saved record to see the full fingerprint before blocking or forgetting it.

The window always exposes incoming decisions. Linux uses `notify-send` when available. Windows uses a temporary [notification area icon](https://learn.microsoft.com/en-us/windows/win32/api/shellapi/ns-shellapi-notifyicondataw) for a local alert. Neither alert includes peer details or approves a request. Notifications may be suppressed. The window shows whether the local identity is temporary.

## Use several providers

Leave the first lease open and request a different computer in **Nearby**. In **Borrowing**, use the selector to inspect each provider, its approved amount, remaining time and route. The tab shows the combined memory quota. Each desktop agent can have up to eight outgoing providers and one incoming grant at a time.

For a two-provider check, request 256 MiB from each. Have one owner reduce the offer to 128 MiB. Accept the new limits and check for 384 MiB total. Stop sharing on the second provider and test the first again. Its 256 MiB grant should remain available. A lost interface ends sessions using that link. Changing settings explicitly still resets all sessions.

A request labelled **SDK application data** permits blocks supplied by the calling program. Approve only a trusted requester. This can include a layer of trained expert weights. The provider stores bytes and does no inference for this grant. Each [Python SDK](../sdk/) client has a fresh temporary fingerprint. The SDK's `demo --providers 2 --partial --hold` keeps test blocks open across checks so you can verify a surviving read after revocation.

## Try the CPU benchmark

1. In **Nearby**, select **Mini MoE v1 on both CPUs** and request at least 16 MiB. Select **Adaptive placement** only if you want to test expert moves. Start the request and compare fingerprints.
2. On each review screen, inspect the amount, duration and workload. Confirm **Use model** and **Use CPU** separately. If adaptive placement was requested, both owners must also consent to **Move experts**. Decline if you do not want that permission. The requester must accept any reduced terms.
3. Choose **Run benchmark** on the active provider. Use **Cancel** or **Stop sharing** to end the session. A memory-only grant cannot run a model.

The [synthetic model](../agent/inference/) uses generated weights, eight experts and integer IDs. The experiment compares one pair of CPUs at a time. GPU access is disabled. See the [benchmark notes](../BENCHMARKS.md) for the selection rule and the [separate local backend experiments](../backends/README.md) for MLX and llama.cpp. No trained model is included.

## Desktop requirements and limits

- **Linux** targets a local graphical session with systemd-logind and a screen locker that updates [LockedHint](https://www.freedesktop.org/software/systemd/man/252/org.freedesktop.login1.html). The app checks `loginctl` for an active, unlocked, local session. An unavailable session check prevents sharing. A desktop that fails to report its lock state may give an inaccurate result. Verify lock behavior on the target desktop before relying on it. Saved identity requires a working Secret Service keyring.
- **Windows** targets a 64-bit Windows 11 session. The client checks the [Windows session state and lock flag](https://learn.microsoft.com/en-us/windows/win32/api/wtsapi32/ns-wtsapi32-wtsinfoex_level1_w) and the smaller of available physical and commit memory from [GlobalMemoryStatusEx](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-globalmemorystatusex). Job Object memory limits are outside this check.
- **Memory** must cover the offered amount plus 256 MiB at approval. The Linux check starts with `MemAvailable` and takes the smaller remaining budget across accessible [cgroup v2](https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html) ancestors under the standard mount, using `memory.high`, `memory.max` and `memory.current`. It does not evaluate cgroup v1. The checks are estimates. Other processes can consume memory after a check.
- **Reset** occurs on detected session lock, sleep, a long pause, or less than 256 MiB free. The UI polls about once per second and rechecks before approval. Short changes between polls can be missed. If a reset occurs, select links and apply settings again. No approval is restored automatically.

## Run from source

Use Python 3.13 with Tk, Go 1.26 or later and Rust. On Linux, install the distribution's Tk support for Python and `libnotify-bin` if you want notifications. Run commands from the repository root. Start the regular desktop build only in a local graphical session.

Linux

```sh
mkdir -p dist
(cd agent && go build -o ../dist/ramo-agent .)
cargo build --locked --release --bin ramo-worker
cp target/release/ramo-worker dist/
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

Build on each target OS using the two executables already staged in `dist`. Install [PyInstaller](https://pyinstaller.org/en/stable/usage.html) into a Python environment that includes Tk. The build replaces the generated `dist/Ramo` directory. Distribute that directory as a unit. Preserve executable permissions and symbolic links in Linux archives.

Linux

```sh
python3 -m pip install 'pyinstaller>=6.15,<7'
python3 -B -m unittest discover -s desktop/tests -v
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

The smoke test checks the packaged helper paths and exercises the window with simulated records. It starts no real agent and sends no notifications. A successful smoke test leaves live discovery, transfers, credential storage, sleep, lock, firewall prompts and OS notifications to verify on physical machines. Test both directions for every OS pair before claiming compatibility.
