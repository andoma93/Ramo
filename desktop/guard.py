"""Desktop session and memory checks. No persistent state or network access."""

import ctypes
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

MIB = 1024 * 1024
MARGIN = 256 * MIB


def system_env():
    """Keep PyInstaller's bundled libraries away from system executables."""
    env = os.environ.copy()
    if getattr(sys, "frozen", False) and sys.platform == "linux":
        if "LD_LIBRARY_PATH_ORIG" in env:
            env["LD_LIBRARY_PATH"] = env["LD_LIBRARY_PATH_ORIG"]
        else:
            env.pop("LD_LIBRARY_PATH", None)
    return env


def linux_unlocked():
    session = os.environ.get("XDG_SESSION_ID") or "auto"
    result = subprocess.run(
        ["loginctl", "show-session", session, "-p", "LockedHint", "-p", "Active", "-p", "Remote"],
        capture_output=True, env=system_env(), timeout=0.8, check=True, text=True,
    )
    fields = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    return (fields.get("Active"), fields.get("LockedHint"), fields.get("Remote")) == ("yes", "no", "no")


def linux_available(proc=Path("/proc"), root=Path("/sys/fs/cgroup")):
    # memory.high may throttle a process before it hits memory.max. A parent
    # cgroup can impose a smaller budget than the current group.
    data = (proc / "meminfo").read_text().splitlines()
    available = int(next(row for row in data if row.startswith("MemAvailable:")).split()[1]) * 1024
    if not (root / "cgroup.controllers").exists():
        return available
    lines = (proc / "self/cgroup").read_text().splitlines()
    path = next(row[3:] for row in lines if row.startswith("0::"))
    group = root
    if ".." not in Path(path).parts:
        group = root / path.lstrip("/")
    while True:
        for field in ("memory.max", "memory.high"):
            limit = group / field
            if limit.exists():
                raw = limit.read_text().strip()
                if raw != "max":
                    left = int(raw) - int((group / "memory.current").read_text())
                    available = min(available, max(0, left))
        if group == root:
            return available
        group = group.parent


def windows_unlocked():
    # WTS_CURRENT_SESSION, WTSSessionInfoEx. The level-1 union is aligned
    # to 8 bytes on Windows x64, followed by session ID, state and lock flag.
    wts = ctypes.WinDLL("wtsapi32")
    data = ctypes.c_void_p()
    length = ctypes.c_uint32()
    if not wts.WTSQuerySessionInformationW(None, -1, 25, ctypes.byref(data), ctypes.byref(length)):
        return False
    try:
        if length.value < 20:
            return False
        fields = ctypes.cast(data, ctypes.POINTER(ctypes.c_uint32))
        return fields[0] == 1 and fields[3] == 0 and fields[4] == 1
    finally:
        wts.WTSFreeMemory(data)


def windows_available():
    # MEMORYSTATUSEX starts with two DWORDs and seven DWORDLONGs.
    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
            ("physical", ctypes.c_uint64), ("free", ctypes.c_uint64),
            ("commit", ctypes.c_uint64), ("commit_free", ctypes.c_uint64),
            ("unused", ctypes.c_uint64 * 3),
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("Memory information unavailable")
    return min(status.free, status.commit_free)


def sleep_time():
    """Seconds spent asleep since boot, including short suspends between polls."""
    if sys.platform == "linux":
        return time.clock_gettime(time.CLOCK_BOOTTIME) - time.monotonic()
    if sys.platform == "win32":
        kernel = ctypes.windll.kernel32
        kernel.GetTickCount64.restype = ctypes.c_uint64
        awake = ctypes.c_uint64()
        if kernel.QueryUnbiasedInterruptTime(ctypes.byref(awake)):
            return kernel.GetTickCount64() / 1000 - awake.value / 10_000_000
    return 0


class Guard:
    def __init__(self):
        self.last = time.time()
        self.asleep = sleep_time()

    def check(self, grant_mib=0, reserve_mib=0):
        """Return a reason to reset, or an empty string when work may proceed."""
        now, asleep = time.time(), sleep_time()
        gap, slept = now - self.last, asleep - self.asleep
        self.last, self.asleep = now, asleep
        if gap > 5 or gap < -1 or slept > 0.25:
            return "Sleep or a long pause was detected."
        try:
            if sys.platform == "linux":
                unlocked, free = linux_unlocked(), linux_available()
            elif sys.platform == "win32":
                unlocked, free = windows_unlocked(), windows_available()
            else:
                return "This desktop client requires Linux or Windows."
        except (OSError, ValueError, StopIteration, IndexError, subprocess.SubprocessError):
            return "Could not verify the desktop session or free memory."
        if not unlocked:
            return "An unlocked local desktop session is required."
        reserve = max(MARGIN, reserve_mib * MIB)
        if free < reserve + grant_mib * MIB:
            return f"Insufficient memory. Leave at least {reserve // MIB} MiB free after the grant."
        return ""


def _linux_alert():
    try:
        if shutil.which("notify-send"):
            subprocess.run(
                ["notify-send", "--app-name=Ramo", "Ramo", "Open Pending to review a resource request."],
                env=system_env(), timeout=3, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
    except (OSError, subprocess.SubprocessError):
        pass


def _windows_alert(hwnd):
    # Shell_NotifyIcon can display a local balloon without an app registration.
    # No callback is installed. Notification interaction cannot approve a lease.
    from ctypes import wintypes as w

    class Icon(ctypes.Structure):
        _fields_ = [
            ("size", w.DWORD), ("window", w.HWND), ("id", w.UINT), ("flags", w.UINT),
            ("callback", w.UINT), ("icon", w.HICON), ("tip", w.WCHAR * 128),
            ("state", w.DWORD), ("mask", w.DWORD), ("info", w.WCHAR * 256),
            ("timeout", w.UINT), ("title", w.WCHAR * 64), ("info_flags", w.DWORD),
            ("guid", ctypes.c_ubyte * 16), ("balloon", w.HICON),
        ]

    item = Icon()
    item.size, item.window, item.id = ctypes.sizeof(item), hwnd, 1
    user = ctypes.windll.user32
    user.LoadIconW.restype = w.HICON
    item.icon = user.LoadIconW(None, 32512)
    item.flags = 2  # NIF_ICON
    notify = ctypes.windll.shell32.Shell_NotifyIconW
    if not notify(0, ctypes.byref(item)):  # NIM_ADD
        return lambda: None
    item.flags = 0x10  # NIF_INFO
    item.info_flags = 0x81  # NIIF_INFO | NIIF_RESPECT_QUIET_TIME
    item.title = "Ramo"
    item.info = "Open Pending to review a resource request."
    notify(1, ctypes.byref(item))  # NIM_MODIFY
    return lambda: notify(2, ctypes.byref(item))  # NIM_DELETE


def alert(hwnd):
    if sys.platform == "linux":
        threading.Thread(target=_linux_alert, daemon=True).start()
    elif sys.platform == "win32":
        return _windows_alert(hwnd)
    return lambda: None
