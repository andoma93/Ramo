"""Optional benchmark counters. Sample inside the process doing the reads.

Darwin attributes disk I/O to this process, excluding children. File-backed
pages include all files on the host. Their size cannot identify model cache
hits or show how much of a particular checkpoint is resident. Pressure and
memory are sampled at the endpoints only. Unavailable measurements are None.
"""

import ctypes as c
import os
import sys
import time

try:
    import resource
except ImportError:
    resource = None


_LIB = c.CDLL(None) if sys.platform == "darwin" else None
_DISK = ("disk_read_bytes", "disk_write_bytes", "pageins")
_COUNTERS = ("cpu_ns", "minor_faults", "major_faults", *_DISK)
_GAUGES = ("rss_bytes", "footprint_bytes", "pressure_level", "system_file_backed_bytes",
           "available_bytes")


class _RUsageV2(c.Structure):
    # sys/resource.h, rusage_info_v2
    _fields_ = [
        ("_uuid", c.c_uint8 * 16), ("_cpu_wakeups", c.c_uint64 * 4),
        ("pageins", c.c_uint64), ("_wired", c.c_uint64),
        ("rss_bytes", c.c_uint64), ("footprint_bytes", c.c_uint64),
        ("_lifetime_children", c.c_uint64 * 8),
        ("disk_read_bytes", c.c_uint64), ("disk_write_bytes", c.c_uint64),
    ]


class _VMStats(c.Structure):
    # mach/vm_statistics.h, through HOST_VM_INFO64_REV1_COUNT
    _fields_ = [
        ("_pages", c.c_uint32 * 4), ("_counters", c.c_uint64 * 9),
        ("_reclaim", c.c_uint32 * 2), ("_swap", c.c_uint64 * 4),
        ("_compressor_throttled", c.c_uint32 * 2), ("external_pages", c.c_uint32),
        ("_internal", c.c_uint32), ("_uncompressed", c.c_uint64),
    ]


def _process(out):
    usage = _RUsageV2()
    if _LIB.proc_pid_rusage(os.getpid(), 2, c.byref(usage)) == 0:
        for key in (*_DISK, "rss_bytes", "footprint_bytes"):
            out[key] = getattr(usage, key)


def _pressure(out):
    level = c.c_uint32()
    size = c.c_size_t(c.sizeof(level))
    name = b"kern.memorystatus_vm_pressure_level"
    if _LIB.sysctlbyname(name, c.byref(level), c.byref(size), None, 0) == 0 and size.value == 4:
        out["pressure_level"] = level.value  # 1 normal, 2 warning, 4 critical


def _file_backed(out):
    task = c.c_uint32.in_dll(_LIB, "mach_task_self_").value
    release = _LIB.mach_port_deallocate
    host = _LIB.mach_host_self()
    if not host:
        return
    try:
        stats, page_size = _VMStats(), c.c_uint32()
        # HOST_VM_INFO64 (4) takes a count in 32-bit words.
        words = c.c_uint32(c.sizeof(stats) // 4)
        if (_LIB.host_page_size(host, c.byref(page_size)) == 0 and page_size.value
                and _LIB.host_statistics64(host, 4, c.byref(stats), c.byref(words)) == 0
                and words.value * 4 >= _VMStats.external_pages.offset + 4):
            out["system_file_backed_bytes"] = stats.external_pages * page_size.value
            # Match the Mac agent. Free includes speculative pages. Inactive
            # and file-backed counts overlap and must never be added together.
            out["available_bytes"] = (stats._pages[0] + min(stats._pages[2], stats.external_pages)) * page_size.value
    finally:
        release(task, host)


def snapshot():
    """Return cumulative counters and current gauges without launching a helper."""
    out = dict.fromkeys((*_COUNTERS, *_GAUGES))
    if _LIB is not None:
        for sample in (_file_backed, _pressure, _process):
            try:
                sample(out)
            except (AttributeError, OSError, ValueError):
                pass  # An unavailable Darwin API leaves only its own fields unset.
    if resource is not None:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        out.update(minor_faults=usage.ru_minflt, major_faults=usage.ru_majflt)
    out.update(cpu_ns=time.process_time_ns(), monotonic_ns=time.monotonic_ns())
    return out


def delta(before, after):
    """Compare two snapshots from the same process, preserving gauge endpoints."""
    result = {}
    for key in ("monotonic_ns", *_COUNTERS):
        a, b = before.get(key), after.get(key)
        name = "elapsed_ns" if key == "monotonic_ns" else key
        result[name] = b - a if a is not None and b is not None and 0 <= a <= b else None
    for key in _GAUGES:
        result[key + "_before"] = before.get(key)
        result[key + "_after"] = after.get(key)
    return result
