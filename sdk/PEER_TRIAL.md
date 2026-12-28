# Two-computer memory trial

Use the Ramo Python SDK to write and verify a **4 MiB** synthetic block on another computer. The owners check one-time access, a saved permission across a provider restart, revocation during repeated reads and a fresh request after revocation. Each grant lasts at most **180 seconds**. The trial requests application memory only. It never loads a model or requests CPU or GPU inference.

## Prepare both computers

Use two trusted computers on the same local link. Keep both awake and unlocked. Both owners run Ramo. The requester also runs one interactive Python process. The trial uses the SDK's direct connections and requires no account, relay or internet service.

1. Install Ramo 0.26.0 on both computers. Keep the provider's app intact. This trial uses its bundled storage worker and requires no Python installation on the provider. On the requester, install the SDK with Python 3.10 or later using `python -m pip install ./sdk` from the repository root, or run the commands below from the `sdk` directory. No optional Python dependencies are required.
2. On the **provider**, check that its desktop identity is saved and there is no existing automatic permission for the trial requester. Use a separate test pair if the provider already has a rule for this requester. Saving a new rule replaces that computer's previous rule. The trial closes an unexpected trusted grant before allocating data.
3. Check the provider's **Sharing limit** and live memory budget. Choose at least 4 MiB if available. Select one trusted link and enable **Offer memory**. On Linux and Windows click **Apply**. The requester can leave **Offer memory** off.
4. [Pair the computers and enable SDK & benchmarks](README.md#use-one-computer-identity) on the requester. For the pairing request choose **Allow once**. Keep the requester app open with **Browse nearby** on and the same network selected throughout the trial.
5. On the **requester**, run the following command and choose the matching local interface. Omit `--report peer-trial.json` to skip the file. The trial creates a new report only after all checks pass.

```sh
python -m ramo.peer_trial --report peer-trial.json
```

Keep the terminal open through the provider restart. This trial uses the requester's desktop identity. It intentionally asks for a manual fingerprint comparison at each stage to verify that the same provider returns. Do not pipe answers, redirect the terminal or share its transcript. It displays the fingerprints used for verification.

## Run the checks

At **each request**, choose the intended provider and compare all 64 characters of its fingerprint on the two screens. On the provider use **Fingerprint & devices** on macOS or **Devices** on Linux and Windows. The provider owner must also match the requester fingerprint with the one in the terminal. Discovery names are unverified. Only type `yes` for a check you observed. A changed provider identity stops the trial.

| Phase | Provider owner | Requester |
| --- | --- | --- |
| One-time grant | Open **Pending**, verify SDK application data, 4 MiB and 180 seconds, then choose **Allow once**. | Confirm the owner saw a review. The SDK writes and reads 4 MiB, checks every byte and confirms release. |
| Save the rule | Review the new request. On macOS select **Limited**. Choose **Allow until revoked** and check the fingerprint, link, workload, amount and duration. Verify the rule appears in the device list. | Confirm the saved scope. A second verified transfer runs and the lease closes. |
| Restart | Quit and reopen the provider app. Verify the same link, **Offer memory** and the saved rule return on their own. | Keep Python running. Confirm the restart, select the provider again and compare fingerprints. |
| Repeat | Check the active session shows automatic approval. If another manual approval is needed, decline and investigate. | Confirm the provider's indicator. The SDK verifies another block and keeps it allocated. |
| Revoke | Have **Revoke access** ready in the device list. When the terminal shows **TRANSFER ACTIVE**, choose it. Keep the app open and offering enabled. Check the rule is gone and there is no save error. | Watch for the lease ending during repeated reads and rejection of the old block. Confirm the owner actually revoked access. |
| Request again | Check that a new request now appears in **Pending** and choose **Decline**. | Compare fingerprints again and confirm that the owner saw and declined the request. An unexpected grant is immediately closed without allocating a block. |

Ramo deliberately pauses briefly between requests. The interruption check starts with at least 60 seconds left on the lease and performs at most 81 reads of 256 KiB, paced roughly half a second apart. Revoke promptly. A timeout, a silent disconnect or an expired lease cannot establish that the rule was removed. The final check requires a peer closure and operator confirmation of the decline.

**If interrupted**, use the provider's device list to remove only permissions created by this trial. Leave pre-existing trust unchanged. **Stop sharing** ends only the current grant. A saved rule can permit successive grants while offering is enabled. If a save error appears, use **Retry saving** where available and verify the rule is gone before quitting. Restore your original offering and sharing settings after the trial. A remembered fingerprint can remain for future manual reviews.

## Optional modes

- For **manual entry**, run `python -m ramo.peer_trial --manual` when multicast discovery is unavailable. Enter the provider's current numeric address and port at each prompt. The port can change after restart. The endpoint stays out of command history. Use `--link ID` to select one requester interface, or choose from the interactive list.
- To **select an agent**, add `--agent PATH` with a trusted local Ramo 0.26.0 executable when automatic lookup is unavailable.
- With a **third computer**, first pair that provider through Ramo using **Allow once** and no saved rules. Add `--survivor` for another approved provider on the same link. After the main provider restarts, select the **other** provider first, compare fingerprints and choose **Allow once**. Leave its 4 MiB block in place. Select the original provider when prompted. The SDK checks that the other block still reads back exactly after the original provider revokes access. At most two 4 MiB grants are active together.

## Interpret the results

The terminal shows the requester's live memory budget in MiB. The provider checks its own budget separately. Watch **Worker resident memory** on the provider for a local sample of the worker's resident set size. This process-level estimate includes runtime overhead and may change between samples. A grant is a ceiling. The sample and the bytes charged to a block measure different things.

The optional JSON report contains the requester budget, grant terms, numerical provider RAM tier when available, verified byte counts, allocation time including route setup, end-to-end payload read and write rates, and the SDK's route measurements. Median and p95 round-trip times are in milliseconds. Route throughput combines both directions. The read and write rates include SDK overhead. Each stage makes one measured round trip, so treat the numbers as diagnostics.

`operatorConfirmed` records human observations, including the provider restart and the saved-permission indicator. `interruption.secondsFromStart` includes time spent waiting for the owner. It does not measure revocation latency. The report omits fingerprints, aliases, interface names, addresses, ports, file paths and session identifiers. It stays local. Review the memory and timing data before sharing it.
