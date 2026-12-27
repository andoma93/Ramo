"""Batch advisory reads for already selected local rows on Apple silicon."""

import ctypes
import errno
import mmap
import os
import struct
import sys

try:
    import fcntl
except ImportError:
    fcntl = None


# Darwin 27 sys/fcntl.h. The kernel copies up to 64 (off_t, int)
# ranges from the caller during the call. Use ordinary flags only.
_COMMAND = 116  # F_RDADVISEV
_BATCH = 64
_RANGE = struct.Struct("@qi4x")
_VECTOR = struct.Struct("@IIP")


def supported():
    if sys.platform != "darwin" or fcntl is None:
        return False
    info = os.uname()
    major = info.release.partition(".")[0]
    return (info.machine == "arm64" and major.isdecimal() and int(major) >= 27
            and _VECTOR.size == _RANGE.size == 16)


def map_weights(path, advice):
    """Keep enough descriptors for the maps even near a process file limit."""
    for attempt in range(2):
        try:
            with path.open("rb") as source:
                data = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
                if advice is not None:
                    advice.register(data, source)
                return data
        except OSError as error:
            if attempt or error.errno != errno.EMFILE or not (advice and advice.files):
                raise
            advice.close()


class ReadAhead:
    """Best effort only. Copies from the validated maps remain authoritative."""

    def __init__(self):
        self.files = {}
        self.enabled = supported()
        self.submissions = 0

    def register(self, mapping, source):
        if self.enabled:
            try:
                # Retain exactly the opened file, even if its path is replaced.
                self.files[id(mapping)] = os.fdopen(os.dup(source.fileno()), "rb", buffering=0)
            except OSError:
                self.close()

    def submit(self, spans, selected):
        if not self.enabled:
            return
        by_file = {}
        for data, offset, length in spans:
            ranges = by_file.setdefault(id(data), [])
            for index in selected:
                ranges.append(_RANGE.pack(offset + length * index, length))
        try:
            for key, ranges in by_file.items():
                fd = self.files[key].fileno()
                for start in range(0, len(ranges), _BATCH):
                    group = ranges[start:start + _BATCH]
                    raw = ctypes.create_string_buffer(b"".join(group))
                    vector = _VECTOR.pack(0, len(group), ctypes.addressof(raw))
                    fcntl.fcntl(fd, _COMMAND, vector)
                    self.submissions += 1
        except OSError:
            # Unsupported volumes and older kernels just use regular paging.
            self.enabled = False

    def close(self):
        self.enabled = False
        for source in self.files.values():
            source.close()
        self.files.clear()
