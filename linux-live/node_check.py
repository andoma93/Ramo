#!/usr/bin/env python3
"""Read local Linux hardware information or measure synthetic expert reads."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


MIB = 1 << 20
GIB = 1 << 30
EXPERT = 33 * MIB // 2
# Two batches of six scattered expert reads, with the run order reversed.
BATCHES = ((8, 2, 11, 6, 0, 4), (3, 9, 5, 7, 10, 1))
RESERVE = 5 * GIB
LOCAL_FS = {"ext3", "ext4", "xfs", "btrfs", "f2fs", "zfs"}


def read(path):
    try:
        return path.read_text(errors="replace").strip()
    except OSError:
        return ""


def size(value):
    return f"{value / GIB:.1f} GiB" if value is not None else "unknown"


def label(value):
    # Only public model names belong in the report. Drop unexpected identifiers.
    value = " ".join(value.split())
    if not value or len(value) > 120 or re.search(
        r"(?i)uuid|serial|[a-f0-9]{8,}|[0-9a-f]{2}:[0-9a-f]{2}\.|[/\\=]", value
    ):
        return "unknown"
    return value


def drm_cards(drm):
    for card in sorted(drm.glob("card*")):
        if not re.fullmatch(r"card\d+", card.name):
            continue
        device = card / "device"
        vendor = {"0x1002": "AMD", "0x8086": "Intel", "0x10de": "NVIDIA"}.get(
            read(device / "vendor"), "Unknown vendor"
        )
        try:
            driver = label((device / "driver").readlink().name)
        except OSError:
            driver = "unknown"
        total = read(device / "mem_info_vram_total")
        capacity = size(int(total)) if total.isdecimal() else "unknown"
        yield f"{vendor} · driver {driver} · VRAM {capacity}"


def vulkan_devices():
    # Keep display connections, user layers and shader cache writes out of
    # this headless enumeration. Never forward diagnostics or raw output.
    env = {"LC_ALL": "C", "PATH": "/usr/bin:/bin", "MESA_SHADER_CACHE_DISABLE": "true"}
    try:
        result = subprocess.run(
            ["/usr/bin/vulkaninfo", "--summary"], timeout=12, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace"
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode:
        return []
    devices = []
    kinds = {"DISCRETE_GPU": "dedicated", "INTEGRATED_GPU": "integrated",
             "VIRTUAL_GPU": "virtual", "CPU": "software"}
    for block in re.split(r"(?m)^\s*GPU\d+\s*:\s*$", result.stdout)[1:]:
        kind = re.search(r"(?m)^\s*deviceType\s*=\s*PHYSICAL_DEVICE_TYPE_(\w+)", block)
        name = re.search(r"(?m)^\s*deviceName\s*=[ \t]*(.+)$", block)
        if name and kind:
            devices.append(f"{label(name[1])} ({kinds.get(kind[1], 'other')})")
    return devices


def filesystem(home, mountinfo):
    # Match the most specific mount, including spaces in directory names.
    best = -1
    kind = None
    for line in mountinfo.splitlines():
        left, _, right = line.partition(" - ")
        fields = left.split()
        if len(fields) < 5 or not right.split():
            continue
        point = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4]))
        if (point == home or point in home.parents) and len(point.parts) >= best:
            best, kind = len(point.parts), right.split()[0]
    return kind


def is_live(cmdline, live_dir):
    return live_dir.is_dir() or any(
        item in ("boot=live", "rd.live.image") or item.startswith("live-media=")
        for item in cmdline.split()
    )


def free_bytes(path_or_fd):
    fs = os.statvfs(path_or_fd)
    return fs.f_bavail * fs.f_frsize


def report(home, live, kind):
    cpu = re.search(r"(?m)^model name\s*:\s*(.+)$", read(Path("/proc/cpuinfo")))
    available = re.search(r"(?m)^MemAvailable:\s*(\d+) kB", read(Path("/proc/meminfo")))
    print("Ramo node check")
    print("Live boot ·", "Yes" if live else "Not detected")
    print("CPU ·", label(cpu[1]) if cpu else "unknown", "·", os.cpu_count() or "unknown", "logical cores")
    print("Available RAM ·", size(int(available[1]) * 1024 if available else None))
    print("Home free ·", size(free_bytes(home)) + (" (overlay)" if kind == "overlay" else ""))
    for card in list(drm_cards(Path("/sys/class/drm"))) or ["No DRM card detected"]:
        print("Graphics ·", card)
    for device in vulkan_devices() or ["No device reported"]:
        print("Vulkan ·", device)
    print("Device detection does not establish Ramo GPU support.")


class Unavailable(Exception):
    pass


def check_target(home, live, kind, overlay=False):
    if os.getuid() == 0 or os.geteuid() == 0:
        raise Unavailable("Use a regular user account.")
    if live or overlay or kind == "overlay":
        raise Unavailable("Run the storage test on an installed system, outside a live or overlay session.")
    if kind not in LOCAL_FS or home.stat().st_uid != os.geteuid():
        raise Unavailable("Use a home folder you own on a supported local filesystem.")


def read_expert(fd, start, length):
    end = start + length
    while start < end:
        count = len(os.pread(fd, min(MIB, end - start), start))
        if not count:
            raise OSError("Incomplete read")
        start += count


def request_eviction(fd):
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        return False
    return True


def measure(home, step=EXPERT):
    # The only writes are to an anonymous private file. Never probe a device,
    # open an existing data file or flush the machine's global page cache.
    remaining = 12 * step
    if not 0 < remaining <= 256 * MIB:
        raise Unavailable("Invalid test size.")
    with tempfile.TemporaryFile(dir=home) as fp:
        fd = fp.fileno()
        while remaining:
            if free_bytes(fd) < RESERVE + remaining:
                raise Unavailable("Keep 5 GiB free in addition to the test file.")
            written = os.write(fd, os.urandom(min(MIB, remaining)))
            if not written:
                raise OSError("Incomplete write")
            remaining -= written
        os.fsync(fd)
        elapsed = {1: 0.0, 3: 0.0}
        advised = True
        with ThreadPoolExecutor(max_workers=3) as pool:
            for batch, order in zip(BATCHES, ((1, 3), (3, 1))):
                for readers in order:
                    advised = request_eviction(fd) and advised
                    start = time.perf_counter()
                    if readers == 1:
                        for index in batch:
                            read_expert(fd, index * step, step)
                    else:
                        jobs = [pool.submit(read_expert, fd, index * step, step) for index in batch]
                        for job in jobs:
                            job.result()
                    elapsed[readers] += time.perf_counter() - start
    return elapsed, advised


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssd", action="store_true",
                        help="Measure the home filesystem with a private 198 MiB temporary file.")
    args = parser.parse_args()
    if sys.platform != "linux":
        print("Run this check on Linux.", file=sys.stderr)
        return 2
    try:
        home = Path.home().resolve(strict=True)
        live = is_live(read(Path("/proc/cmdline")), Path("/run/live/medium"))
        mounts = read(Path("/proc/self/mountinfo"))
        kind = filesystem(home, mounts)
        report(home, live, kind)
        if args.ssd:
            check_target(home, live, kind, overlay=filesystem(Path("/"), mounts) == "overlay")
            print("Reading synthetic 16.5 MiB experts from a 198 MiB temporary file…", flush=True)
            elapsed, advised = measure(home)
            for readers, seconds in elapsed.items():
                rate = 12 * EXPERT / MIB / seconds
                batch_ms = seconds * 1000 / len(BATCHES)
                mode = "Serial" if readers == 1 else "Parallel (3 readers)"
                print(f"{mode} · {rate:.1f} MiB/s · {batch_ms:.1f} ms per six experts")
            print("Cache eviction requested." if advised else "Cache eviction unavailable.")
            print("Reads may be cached. Model generation speed requires a separate test.")
        return 0
    except Unavailable as issue:
        print(f"Storage test skipped. {issue}", file=sys.stderr)
    except (OSError, RuntimeError):
        print("Check the home folder and available storage.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
