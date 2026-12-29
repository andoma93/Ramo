# Ramo desktop guide

[Install](#mac-app) · [Connect](#desktop-demo) · [Troubleshoot](#troubleshooting) · [Update](#updates) · [Build](#build-on-a-mac) · [Experiments](#experiments)

## Mac app

1. Download the [Apple silicon disk image](README.md#download) or [build from source](#build-on-a-mac). Use matching versions. The app requires macOS 14 or later. Built-in model inference requires macOS 15 or later.
2. Drag **Ramo** to **Applications**, eject the image and open the installed copy. macOS may block this ad hoc signed, unnotarized preview. Run only one copy.
3. Allow local network access. Under **Settings → Networks**, keep only links you trust. Ramo uses them for discovery and sharing. With a saved identity, new installations select eligible local networks. Review previous trust before upgrading from 0.37 or earlier.
4. To run a model on one Mac, [prepare a checkpoint](CLUSTER_MODELS.md#ask-on-this-mac) and keep a network selected. No pairing or Python installation is required. To use a second computer, follow the demo below.

For other systems see [Linux and Windows](desktop/README.md), [Debian with AMD Vulkan](linux-vulkan/README.md) or the [Debian USB image recipe](linux-live/README.md). Keep a desktop session open and unlocked for sharing.

## Desktop demo

A **coordinator** asks for work. A **provider** lends resources. The same computer can do both, and each direction has its own permission.

1. On both computers, select the same trusted network. On Linux and Windows, click **Apply**. Use the pencil on a Mac or **Rename this computer…** on a PC to choose a name. Only trusted peers see that name.
2. On the Mac, choose **Pair** under **Nearby**. On a PC, choose **Pair computer**. Compare the entire fingerprint shown in the request with the other computer’s fingerprint. Choose **Confirm & request** only if they match. Check the reverse direction on the provider.
3. Review what the other computer can do. For ongoing access, choose **Trusted → Trust & allow** on the lending Mac or **Trust computer…** on a PC. On the requesting Mac, choose **Trust until revoked**. On a requesting PC, save trust too and stop the pairing session. For a one-time request use **Once** or **Allow once**. Automatic routing requires mutual trust.
4. Choose **New cluster**, name the group and pick one to eight trusted members. Saving selects that group. A computer without a named group can use all of its trusted peers. Each coordinator saves its own groups.
5. On the Mac, expand the member list. Choose **Borrow 1 MiB**, then **Test memory** on the active session. Check the byte verification result and choose **Stop**. On a PC, enter an amount and choose **Borrow from cluster**. Verification runs automatically there.
6. For inference, [enable the same model](CLUSTER_MODELS.md) on participating computers and open **Ask a question** on the Mac. **Details** shows where it ran. For short questions in a terminal, [configure OpenCode](integrations/opencode/README.md).

### Control access

- **Activity** shows current sessions. The info button next to **Risk** on a Mac shows the memory budget. [Optional diagnostics](macOS/PAIRED_BENCHMARK.md#check-a-trusted-providers-memory) let trusted computers read detailed capacity before requesting work.
- **Stop** releases one session. **Disconnect all** on macOS and **Stop all** on a PC also clear the selected networks. Quitting releases active grants. [Network choices](RESOURCES.md#saved-network-settings), risk and trust persist with the saved identity.
- Removing a cluster member changes outgoing requests only. To withdraw incoming access, use **Settings → Fingerprint & devices** on macOS or **Devices** on PC and [revoke trust](RESOURCES.md#grant-and-revoke-access). To remove recognition in both directions, forget the device on both computers.
- To uninstall on macOS, remove any unwanted [private model copies](CLUSTER_MODELS.md) in the app, quit Ramo, then remove it from Applications. The local device identity remains in the OS credential store until you remove the Ramo peer item. Keep the separate release signing identity intact.

Notifications are local. **Review** opens the current request on macOS. **Decline** rejects it. A notification alone cannot grant access.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| No computer appears | Check network selections on both sides. On macOS, check **System Settings → Privacy & Security → Local Network**. Guest networks, firewalls or filtered multicast can prevent discovery. |
| Discovery is filtered | On the Mac use **Settings → Advanced → Enter address…** with the provider’s private or link-local IP and current port. An IPv6 zone must match the selected requester interface. Manual entry still requires verification and approval. |
| A peer is online but has no capacity | Finish its current job, check the desktop is unlocked and inspect the [live budget](RESOURCES.md#choose-a-limit). A busy or memory-constrained provider can advertise zero capacity. |
| Model files are present but the model is unavailable | **On this Mac** only checks the expected files and sizes. Choose **Enable… → Enable & verify**. Confirm that the same revision is enabled on both computers and that an extra 5 GiB is free. |
| An answer ran locally | Check the active group, mutual trust, model readiness and available capacity. Ramo usually measures the Mac first. [How it chooses](CLUSTER_MODELS.md#automatic-routing). |
| Generation stopped | Check memory pressure, model permission and link availability. After processing starts Ramo ends an interrupted request. You decide whether to send it again. |

## Updates

Use **Ramo → Check for Updates…** to check on demand. **Ramo → Settings…** offers three options for automatic updates.

1. Check for new versions daily while the app runs.
2. Automatically download and install available updates. Sparkle normally completes installation when the app quits.
3. Let Ramo restart once discovery, connection attempts and all sessions have stopped. If a restart is pending, quitting also lets installation proceed.

All three choices start off. Check and download settings are stored by Sparkle. The restart preference stays on this Mac. Checks contact GitHub over HTTPS. Discovery is independent of GitHub. Sparkle verifies the signed appcast and the signed update archive. The first download still requires a trusted source.

From 0.31.0, you can separately [allow a trusted computer to request a signed update](macOS/REMOTE_UPDATES.md). Enable **Allow signed updates and relaunch** on the receiving Mac. This stays off until you choose it. Only Ramo can restart. The other computer cannot choose an installer or interrupt an active job.

See the [release guide](macOS/RELEASING.md) to publish a new build or configure an independent fork.

Linux and Windows releases use [GitHub downloads](README.md#download). Quit the desktop app before replacing the entire extracted folder. On Debian, [upgrade with the package](linux-vulkan/README.md#install-on-the-pc).

## Build on a Mac

Install Xcode or its Command Line Tools, Rust, Go 1.26 or later and Python 3. Run these commands from the project folder on an Apple silicon Mac.

```sh
sh macOS/test.sh
sh macOS/build.sh
open dist/Ramo.app
```

The first build downloads the pinned [Sparkle](https://sparkle-project.org/) archive, the pinned MLX Metal 0.33.0 distribution and Go dependencies. The build verifies the archives and includes license notices. Use `sh macOS/dmg.sh` to package the existing app. Release artifacts go in `dist`. See [validation](VALIDATION.md) for loopback and opt-in multicast tests.

For PC builds, see [Run from source](desktop/README.md#run-from-source). For the offline Rust simulation and test commands, see [Contributing](CONTRIBUTING.md).

## Experiments

Use synthetic data and trusted computers. The following trials are separate from the built-in **Ask a question** flow.

### Try a second provider

Add both trusted computers to a cluster. The Linux and Windows RAM test can split one total across multiple providers. Each block must fit on its own provider. A single model answer currently uses the requesting Mac and one compatible member.

The [Python CLI](sdk/README.md) can keep both blocks open for a read-back check. First [enable SDK & benchmarks and pair the providers](sdk/README.md#use-one-computer-identity). Keep the requester app open and run these commands from the repository root with Python 3.10 or later.

```sh
cd sdk
python3 -m ramo --persistent info
python3 -m ramo demo --providers 2 --mib 256 --partial --hold
```

Select a trusted interface, choose two providers and compare the full fingerprints on both screens whenever prompted. At the repeat prompt, revoke the second grant on its provider and answer `yes`. The first 1 MiB test block should remain readable. The remaining grant is 256 MiB. Omit `--partial` to close the batch if any initial request fails.

### Try the CPU benchmark

On a Mac, open **Settings → Advanced**, choose **Request resources from…** for the target computer and select **CPU benchmark**. Request at least 16 MiB and select CPU and model use. The provider reviews the request unless a saved rule covers it. Enable **Allow adaptive placement** to test expert moves with an eligible provider. Expand **Session details** in the granted session, select 1–20 repetitions and choose **Run benchmark**. Each repetition replays the same 24 test prefixes. The result shows the number completed. The Linux and Windows [controls](desktop/README.md) use the same protocol.

From `sdk`, run a local prediction or a direct two-computer experiment. For the latter, [enable the integrated SDK](sdk/README.md#use-one-computer-identity) first.

```sh
python3 -m ramo local 1 2 3
python3 -m ramo demo --moe --adaptive --mib 16 --tokens 1 2 3 --repetitions 10
```

The first command asks for local CPU and model permission. The second runs a prediction on the provider and a benchmark on a separate, fixed sequence. The benchmark compares one pair at a time. Read [how measurements are collected](BENCHMARKS.md) before interpreting a result.

### Try the scheduler

1. Open **Settings → Advanced → CPU & memory** on macOS or **Diagnostics** on Linux and Windows. Information unavailable to the OS is labeled unknown. The built-in demo schedules CPU jobs. The SDK can also schedule real GGUF jobs on the CPU and GPU.
2. After an approved CPU request, select a goal and choose **Run scheduler**. The desktop assigns eight generated jobs between the local worker and that provider. Setup and batch timings are shown separately. Use the [Python client](sdk/README.md) to nominate several providers.
3. Review the measured links after the first operation. Storage favors payload rate. CPU calls favor a low median and p95 round-trip time. A manual link selection still limits the possible routes.

See [how placement works](SCHEDULING.md) for what each goal optimizes and how to reproduce a same-host test.

### Explore inference

| Goal | Experiment |
| --- | --- |
| Compare CPU and GPU execution | [Local GGUF comparison](sdk/HARDWARE.md) and [independent jobs](RESOURCES.md#benchmark-independent-generations) |
| Try a checkpoint of your own | [Local model window](MODELS.md#use-the-mac-window) with an optional [warm session](MODELS.md#keep-the-model-loaded) |
| Diagnose stalls | [Local expert cache](MODELS.md#share-a-local-expert-cache-across-layers), [profiling](examples/PROFILING.md) and [changing prompts](SWITCHING.md) |
| Move Qwen computation to another Mac | [One expert bank](MODELS.md#alternate-local-and-delegated-runs), [consecutive layers](MODELS.md#move-consecutive-layers-together) or [automatic sizing](MODELS.md#choose-a-stage-automatically) |
| Benchmark the 4-bit checkpoint | [Offline app benchmark](macOS/QWEN_BENCHMARK.md) or [paired experiment](macOS/PAIRED_BENCHMARK.md) with a separate development runner |

## Third-party software

Ramo uses the [MIT License](LICENSE). Sparkle and its bundled components retain their [upstream licenses](https://github.com/sparkle-project/Sparkle/blob/2.11.1/LICENSE). The Mac helper includes [MLX](https://github.com/ml-explore/mlx) and Metal C++ license notices. The desktop builds also include third-party dependency notices. Ramo distributes no model weights.
