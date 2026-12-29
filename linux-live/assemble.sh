#!/bin/bash
# Keep Debian's signed bootloaders, live system and graphical installer.
set -euo pipefail
export LC_ALL=C
umask 022
cd /work
base=debian-live-13.8.0-amd64-xfce.iso
pin=DF9B9C49EAA9298432589D76DA87E80D6294BE9B
version=${1:?Expected a Ramo version}
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
bundle=Ramo-$version-linux-x64.tar.gz
name=Ramo-$version-Debian-13.8-Xfce-amd64.iso
case ${2:-assemble} in
  prepare|assemble)
    test ! -e root
    gpgv --status-fd 1 --keyring /usr/share/keyrings/debian-role-keys.gpg \
      /input/SHA512SUMS.sign /input/SHA512SUMS >signature
    grep -q "^\[GNUPG:\] VALIDSIG $pin " signature
    awk -v file="$base" '$2==file {print $1"  /input/"file}' /input/SHA512SUMS | sha512sum -c -
    xorriso -osirrox on -indev "/input/$base" \
      -extract /live/filesystem.squashfs original.squashfs \
      -extract /md5sum.txt original.md5 -extract /boot/grub/grub.cfg grub.cfg
    unsquashfs -processors 4 -no-progress -dest root original.squashfs
    rm original.squashfs
    test -x root/usr/bin/calamares
    test -x root/usr/bin/vulkaninfo
    test -d root/usr/lib/firmware/amdgpu
    test -e root/usr/bin/xfce4-session
    grep -R -F 'filesystem.squashfs' root/etc/calamares/modules/ | head -5
    test ! -d root/opt/ramo
    touch prepared
    if [ "${2:-}" = prepare ]; then exit 0; fi
    ;;
  finish) test -f prepared ;;
  *) exit 2 ;;
esac
test -f prepared
# A caller supplies the published digest separately. Never extract into the host.
[[ ${BUNDLE_SHA256:-} =~ ^[0-9a-f]{64}$ ]]
printf '%s  /input/%s\n' "$BUNDLE_SHA256" "$bundle" | sha256sum -c -
mkdir -p root/opt
python3 - "/input/$bundle" <<'PY'
import sys, tarfile
with tarfile.open(sys.argv[1]) as archive:
    for m in archive:
        if m.name.split("/")[0] != "Ramo":
            raise ValueError("Unexpected bundle layout")
    archive.extractall("root/opt", filter="data")
PY
mv root/opt/Ramo root/opt/ramo
for f in Ramo _internal/ramo-agent _internal/ramo-worker _internal/ramo-vulkan; do
    test -x "root/opt/ramo/$f"
    file "root/opt/ramo/$f" | grep -q 'ELF 64-bit.*x86-64'
done
test -s root/opt/ramo/THIRD_PARTY.txt
install -Dm644 /recipe/Ramo.desktop root/usr/share/applications/ramo.desktop
install -Dm644 /recipe/RamoCheck.desktop root/usr/share/applications/ramo-check.desktop
install -Dm644 /mark.png root/usr/share/pixmaps/ramo.png
install -Dm755 /recipe/node_check.py root/usr/local/bin/ramo-node-check
install -Dm644 /recipe/README.md root/usr/share/doc/ramo/README.md
mkdir -p root/usr/local/bin
ln -s /opt/ramo/Ramo root/usr/local/bin/ramo
# Only a shortcut is installed. There is no system service and no automatic grant.
mksquashfs root filesystem.squashfs -noappend -comp zstd -Xcompression-level 9 \
    -b 1M -processors 4 -no-progress -no-recovery
python3 - <<'PY'
import hashlib, pathlib
p=pathlib.Path
with open('filesystem.squashfs','rb') as f:
    new=hashlib.file_digest(f,'md5').hexdigest()
lines=p("original.md5").read_text().splitlines(keepends=True)
hits=[i for i,l in enumerate(lines) if l.rstrip().endswith('/live/filesystem.squashfs')]
if len(hits)!=1:
    raise SystemExit("Missing or duplicate squashfs in the media integrity list")
i=hits[0]
lines[i]=new+lines[i][32:]
p("md5sum.txt").write_text(''.join(lines))
PY
# Replay both original boot methods. Leave the volume ID and the installer's
# live media path unchanged. Only the image's root filesystem is replaced.
xorriso -abort_on FAILURE -indev "/input/$base" -outdev "/output/$name" \
    -map filesystem.squashfs /live/filesystem.squashfs -map md5sum.txt /md5sum.txt \
    -boot_image any replay -commit -end
xorriso -indev "/output/$name" -report_el_torito plain -report_system_area plain >boot.txt
grep -q 'BIOS' boot.txt
grep -q 'UEFI' boot.txt
grep -q 'MBR' boot.txt
cd /output
sha256sum "$name" >"$name.sha256"
cat "$name.sha256"
