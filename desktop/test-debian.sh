#!/bin/sh
# Inspect a package over a simulated old image tree. Never install on the host.
set -eu
[ "$#" = 1 ] || { echo 'Expected the directory containing the extracted Ramo archive.' >&2; exit 2; }
python3 -I - "$1" "$(dirname "$0")" <<'PY'
from pathlib import Path
from subprocess import check_call, check_output, run
import filecmp
import shutil
import sys
import tempfile

source, desktop = (Path(arg).resolve() for arg in sys.argv[1:])
with tempfile.TemporaryDirectory() as temp:
    work = Path(temp)
    out = work / "packages"
    cmd = ["sh", desktop / "package-debian.sh", source, out]
    check_call(cmd)
    package, = out.iterdir()
    assert check_output(["dpkg-deb", "-f", package, "Package"]).strip() == b"ramo"
    assert check_output(["dpkg-deb", "-f", package, "Architecture"]).strip() == b"amd64"
    lines = check_output(["dpkg-deb", "-c", package], text=True).splitlines()
    assert all(line.split()[1] == "root/root" for line in lines)
    assert not any("./usr/local/" in line for line in lines)
    root = work / "image"
    for name in ("usr/local/bin", "opt/ramo", "usr/share/applications"):
        (root / name).mkdir(parents=True)
    (root / "usr/local/bin/ramo").symlink_to("/opt/ramo/Ramo")
    (root / "opt/ramo/Ramo").write_text("previous version")
    (root / "opt/ramo/unrelated").write_text("keep")
    (root / "usr/share/applications/ramo.desktop").write_text("old launcher")
    check_call(["dpkg-deb", "--raw-extract", package, root])
    assert [f.name for f in (root / "DEBIAN").iterdir()] == ["control"]
    assert (root / "opt/ramo/unrelated").read_text() == "keep"
    assert (root / "usr/local/bin/ramo").readlink() == (root / "usr/bin/ramo").readlink() == Path("/opt/ramo/Ramo")
    assert "Exec=/opt/ramo/Ramo\n" in (root / "usr/share/applications/ramo.desktop").read_text()
    assert (root / "usr/share/pixmaps/ramo.png").is_file()
    for exe in ("Ramo", "_internal/ramo-agent", "_internal/ramo-worker", "_internal/ramo-vulkan"):
        f = root / "opt/ramo" / exe
        assert not f.is_symlink() and f.stat().st_mode & 0o777 == 0o755
        assert filecmp.cmp(source / "Ramo" / exe, f, shallow=False)
    assert run(cmd, capture_output=True).returncode != 0
    broken = work / "broken"
    shutil.copytree(source / "Ramo", broken / "Ramo", symlinks=True)
    helper = broken / "Ramo/_internal/ramo-vulkan"
    helper.unlink()
    helper.symlink_to("ramo-agent")
    assert run(cmd[:2] + [broken, work / "reject"], capture_output=True).returncode != 0
    print("Debian package contents, image upgrade paths and invalid inputs passed.")
PY
