#!/bin/sh
# Package the verified Linux release archive after extraction on Debian 13.
# Usage: sh desktop/package-debian.sh DIRECTORY_CONTAINING_RAMO EMPTY_OUTPUT
set -eu
umask 022
[ "$#" = 2 ] || { echo 'Expected the extracted archive directory and an empty output directory.' >&2; exit 2; }
[ "$(dpkg --print-architecture)" = amd64 ] || { echo 'Build on Debian amd64.' >&2; exit 1; }

python3 -I - "$1" "$2" "$(dirname "$0")/.." <<'PY'
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib

source, output, repo = (Path(arg).resolve() for arg in sys.argv[1:])
bundle = source / "Ramo"
version = tomllib.loads((repo / "sdk/pyproject.toml").read_text())["project"]["version"]
if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
    sys.exit("Unexpected desktop version.")
if output.is_relative_to(bundle) or (output.exists() and any(output.iterdir())):
    sys.exit("Use an empty output directory outside the Ramo bundle.")
if bundle.is_symlink() or not bundle.is_dir() or (bundle / "_internal").is_symlink():
    sys.exit("Expected the Ramo release directory and its _internal folder.")
expected = {"Ramo", "_internal", "LICENSE", "README.md", "THIRD_PARTY.txt"}
if {item.name for item in bundle.iterdir()} != expected:
    sys.exit("Use a fresh extraction of the published Linux archive.")
for name in ("Ramo", "_internal/ramo-agent", "_internal/ramo-worker", "_internal/ramo-vulkan"):
    path = bundle / name
    if path.is_symlink() or not path.is_file() or not os.access(path, os.X_OK):
        sys.exit(f"Expected a regular executable at {name}.")
    with path.open("rb") as stream:
        header = stream.read(20)
    if header[:6] != b"\x7fELF\x02\x01" or header[18:] != b"\x3e\x00":
        sys.exit(f"Expected an x86-64 ELF at {name}.")

output.mkdir(parents=True, exist_ok=True)
target = output / f"ramo_{version}_amd64.deb"
with tempfile.TemporaryDirectory(dir=output) as temp:
    root = Path(temp) / "root"
    app = root / "opt/ramo"
    app.mkdir(parents=True)
    for path in sorted(bundle.rglob("*")):
        dest = app / path.relative_to(bundle)
        if path.is_symlink():
            link = path.readlink()
            if link.is_absolute() or not path.resolve(strict=True).is_relative_to(bundle):
                sys.exit("The archive contains an external link.")
            dest.symlink_to(link)
        elif path.is_dir():
            dest.mkdir()
        elif path.is_file():
            shutil.copyfile(path, dest)
            dest.chmod(0o755 if path.stat().st_mode & 0o111 else 0o644)
        else:
            sys.exit("Unexpected file type in the desktop archive.")

    # Use the image's launch path and desktop file ID. Its existing
    # /usr/local/bin/ramo shortcut continues to work without taking ownership.
    for src, name in ((repo / "linux-live/Ramo.desktop", "applications/ramo.desktop"),
                      (app / "_internal/brand/Mark.png", "pixmaps/ramo.png"),
                      (app / "LICENSE", "doc/ramo/copyright")):
        dest = root / "usr/share" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    (root / "usr/bin").mkdir()
    (root / "usr/bin/ramo").symlink_to("/opt/ramo/Ramo")
    size = int(subprocess.check_output(["du", "-sk", root]).split()[0])
    (root / "DEBIAN").mkdir()
    (root / "DEBIAN/control").write_text(f"""Package: ramo
Version: {version}
Architecture: amd64
Section: net
Priority: optional
Maintainer: Ramo contributors <andoma93@users.noreply.github.com>
Homepage: https://github.com/andoma93/Ramo
Installed-Size: {size}
Depends: libc6 (>= 2.41), libgcc-s1, libstdc++6, libssl3t64, libxcb1, libvulkan1, ca-certificates
Recommends: mesa-vulkan-drivers, gnome-keyring, libnotify-bin
Description: Share memory and run local inference with trusted computers
 Ramo is a desktop application for local peer discovery and resource sharing.
 Compatible AMD Vulkan devices can process part of DeepSeek V2 Lite.
 No model weights, background services or access grants are included.
""")
    package = Path(temp) / target.name
    subprocess.run(["dpkg-deb", "--build", "--root-owner-group", "-Zzstd", "-z9",
                    "--threads-max=2", root, package], check=True, stdout=subprocess.DEVNULL)
    package.rename(target)
    print(target.name)
PY
