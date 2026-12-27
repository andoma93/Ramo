"""CPU-only checks of local read hints using small, synthetic mappings."""

import ctypes
import errno
import mmap
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import _read_ahead as ahead


class ReadAheadTests(unittest.TestCase):
    def reader(self):
        with patch.object(ahead, "supported", return_value=True):
            reader = ahead.ReadAhead()
        self.addCleanup(reader.close)
        return reader

    def mapping(self, reader, byte):
        with tempfile.TemporaryFile() as source:
            source.write(byte * 65536)
            source.flush()
            data = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
            self.addCleanup(data.close)
            reader.register(data, source)
        return data

    def test_unsupported_never_touches_files_or_ranges(self):
        for system, machine, release in (("linux", "arm64", "27.0"), ("darwin", "arm64", "26.5"),
                                         ("darwin", "x86_64", "27.0"), ("darwin", "arm64", "?")):
            info = SimpleNamespace(machine=machine, release=release)
            with (self.subTest(system=system, machine=machine, release=release),
                  patch.object(ahead.sys, "platform", system),
                  patch.object(ahead.os, "uname", create=True, return_value=info),
                  patch.object(ahead, "fcntl", object())):
                reader = ahead.ReadAhead()
                self.assertFalse(reader.enabled)
                reader.register(None, None)
                reader.submit(None, None)
                reader.close()
                self.assertEqual(reader.submissions, 0)

    def test_only_selected_rows_grouped_per_mapping_in_batches_of_64(self):
        reader = self.reader()
        a = self.mapping(reader, b"a")
        b = self.mapping(reader, b"b")
        spans = [(a, 4096 * i + 32, 16 + i) for i in range(9)]
        spans.insert(1, (b, 2048, 24))
        spans.insert(4, (b, 8192, 12))
        selected = dict.fromkeys([127, 5, 96, 0, 45, 17, 63, 101])
        calls = []
        buffers = {}
        allocate = ctypes.create_string_buffer

        def capture(raw):
            buf = allocate(raw)
            buffers[ctypes.addressof(buf)] = raw
            return buf

        def advise(fd, command, vector):
            self.assertEqual(command, 116)
            flags, count, pointer = struct.unpack("@IIP", vector)
            self.assertEqual(flags, 0)
            self.assertTrue(1 <= count <= 64)
            raw = buffers.pop(pointer)
            self.assertEqual(len(raw), 16 * count)
            calls.append((fd, list(struct.iter_unpack("@qi4x", raw))))

        with (patch.object(ahead, "fcntl", SimpleNamespace(fcntl=advise)),
              patch.object(ahead.ctypes, "create_string_buffer", capture)):
            reader.submit(spans, {})
            self.assertEqual(calls, [])
            reader.submit(spans, selected)
        self.assertEqual(reader.submissions, 3)
        self.assertFalse(buffers)
        for data, sizes in ((a, [64, 8]), (b, [16])):
            source = reader.files[id(data)]
            source.seek(0)
            self.assertEqual(source.read(1), data[:1])
            groups = [ranges for fd, ranges in calls if fd == source.fileno()]
            self.assertEqual([len(group) for group in groups], sizes)
            self.assertEqual([row for group in groups for row in group],
                             [(base + index * width, width) for file, base, width in spans
                              if file is data for index in selected])

    def test_dup_failure_disables_registration_and_submissions(self):
        reader = self.reader()
        data = self.mapping(reader, b"z")
        previous = reader.files[id(data)]
        with patch.object(ahead.os, "dup", side_effect=OSError):
            reader.register(object(), Mock())
        self.assertTrue(previous.closed)
        self.assertFalse(reader.enabled)
        reader.register(None, None)
        reader.submit(None, None)
        self.assertFalse(reader.files)

    def test_map_releases_optional_descriptors_and_retries_file_limit_once(self):
        reader = self.reader()
        data = self.mapping(reader, b"z")
        previous = reader.files[id(data)]
        path = Mock()
        path.open.side_effect = [OSError(errno.EMFILE, "File limit"), Path(__file__).open("rb")]
        mapped = ahead.map_weights(path, reader)
        self.addCleanup(mapped.close)
        self.assertEqual(mapped[:12], Path(__file__).read_bytes()[:12])
        self.assertTrue(previous.closed)
        self.assertFalse(reader.enabled)
        self.assertEqual(data[0], ord("z"))
        path.open.side_effect = OSError(errno.EMFILE, "File limit")
        with self.assertRaises(OSError):
            ahead.map_weights(path, reader)
        self.assertEqual(path.open.call_count, 3)

    def test_advice_failure_is_permanent_and_close_releases_only_duplicates(self):
        reader = self.reader()
        data = self.mapping(reader, b"x")
        duplicate = reader.files[id(data)]
        advise = Mock(side_effect=[0, OSError("Unsupported volume")])
        with patch.object(ahead, "fcntl", SimpleNamespace(fcntl=advise)):
            reader.submit([(data, 0, 128)], range(129))
            self.assertFalse(reader.enabled)
            reader.submit(None, None)
            reader.register(None, None)
        self.assertEqual(advise.call_count, 2)
        self.assertEqual(reader.submissions, 1)
        reader.close()
        reader.close()
        self.assertTrue(duplicate.closed)
        self.assertFalse(reader.files)
        self.assertEqual(data[128:132], b"xxxx")

    @unittest.skipUnless(ahead.supported(), "Requires Darwin 27+ on Apple silicon")
    def test_native_advice_on_temporary_file(self):
        reader = ahead.ReadAhead()
        self.addCleanup(reader.close)
        data = self.mapping(reader, b"t")
        reader.submit([(data, 0, 4096)], [1, 4, 9])
        self.assertEqual(reader.submissions, 1)
        self.assertTrue(reader.enabled)
        reader.close()
        reader.submit(None, None)
        self.assertEqual(data[4096:4100], b"tttt")


if __name__ == "__main__":
    unittest.main()
