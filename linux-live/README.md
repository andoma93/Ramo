# Ramo on a Debian Xfce PC

This is an unofficial desktop image based on [Debian Live](https://www.debian.org/CD/live/). Run a normal desktop, try Ramo from USB, or install the same desktop on an SSD. Firefox, LibreOffice, the graphical installer, Ethernet support, AMD graphics firmware and the Mesa Vulkan driver come from Debian. Ramo is an ordinary desktop application. The image includes no background Ramo service, model weights or preset peer identities. Review the selected networks when you open the app.

## Start the PC

1. Check the image against its companion SHA-256 file. On a Mac, run `shasum -a 256 -c *.iso.sha256` in the output directory. Use a separate **8 GB or larger USB drive** you can erase. Write the image with a USB imaging tool and verify the write. Double-check the target drive.
2. Connect the PC by Ethernet to the same LAN as your Mac. Connect the monitor to the Radeon. Select the USB drive from the firmware boot menu and choose the **Live** desktop.
3. Try Firefox, networking and **Applications → Ramo Hardware Check**. A software Vulkan device such as llvmpipe does not demonstrate Radeon compute. Check for an AMD hardware device and dedicated VRAM.
4. For a permanent PC, back up your data, then choose **Install Debian** from the running live desktop. This graphical installer copies the customized live filesystem. A separate standard Debian installer from the boot menu may omit Ramo. Review the SSD name, capacity and proposed partition changes before confirming. Erasing a disk deletes its contents. No automatic partition selection or unattended installation is included.
5. Restart from the SSD, sign in with your own account, install Debian updates and open **Ramo** in Applications. Unlock the desktop keyring if prompted. Check for a saved identity before setting up long-lived trust. A live session is temporary. Do your permanent pairing after installation.

## Join a cluster

Open **Settings** on the PC, keep only trusted local networks selected and click **Apply**. Selecting a network enables discovery and sharing. Follow the [desktop demo](../GUIDE.md#desktop-demo) to pair from the Mac, verify fingerprints and test a 1 MiB transfer. Choose **Stop** to release the grant. [Desktop instructions](../desktop/README.md) cover saved trust and revocation.

The PC can serve bounded RAM blocks and the synthetic CPU workload. Ramo 0.37 and later can also run [DeepSeek layers on a supported AMD GPU](../linux-vulkan/README.md). Install the Debian package to upgrade an older desktop image. The built-in Qwen3 8-bit model runs on one or two Apple silicon Macs. Never count 8 GB of VRAM as 8 GB of extra system RAM.

## Check storage after installing

Run `ramo-node-check` for a local summary. Run `ramo-node-check --ssd` as your normal desktop user to test reads from the filesystem containing your home folder. This optional test creates and removes a private 198 MiB synthetic file, keeps 5 GiB free and compares one reader with three. It attempts to discard the file's cached pages between trials. Filesystems, controllers and caches can affect the result. It never writes to a raw disk. It measures read cost, not model speed. [Why measure this](../TRANSPORT.md).

Keep free space for Debian, updates, personal files and future checkpoints. A 29.3 GiB checkpoint plus the 5 GiB download reserve alone needs 34.3 GiB. Keep hot data in RAM or VRAM whenever possible.

## Rebuild

Use a Mac or Linux machine with Docker, about 30 GiB of free space for the build and an empty output folder. The resulting image targets x86-64 PCs. Download the following into a single input directory.

- [Debian 13.8 Xfce live media](https://cdimage.debian.org/debian-cd/current-live/amd64/iso-hybrid/) named `debian-live-13.8.0-amd64-xfce.iso`, with the matching `SHA512SUMS` and `SHA512SUMS.sign`. If the current release has changed, use the corresponding [archive](https://cdimage.debian.org/mirror/cdimage/archive/). The script checks the Debian CD signing key and image hash before extraction.
- The Linux x64 tarball and `SHA256SUMS` from the [Ramo release](https://github.com/andoma93/Ramo/releases) for this source version. Download both from the trusted release. Its checksum detects corruption, while the signed Mac updater covers the Apple archive only.

From the repository root run `sh linux-live/build.sh input output`. The builder verifies the input, unpacks the live root, adds the released desktop under `/opt/ramo`, adds two launchers, updates the media integrity list, then replays the original boot layout. The custom ISO is not signed by Debian. Keep the companion checksum with your copy. Firmware and Secure Boot compatibility need testing on your actual PC. The machine is yours to use for other work and updates come from Debian. Replace the Ramo desktop separately when upgrading it.

The repository license covers Ramo. Debian packages, bundled desktop dependencies and firmware retain their respective licenses. Review source distribution and firmware obligations before redistributing a built image.
