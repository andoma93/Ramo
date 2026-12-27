"""Benchmark sampler checks, including a read-only smoke test on Darwin."""

import ctypes
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import _macos_io as io


class SamplerTests(unittest.TestCase):
    def test_native_layouts(self):
        self.assertEqual(ctypes.sizeof(io._RUsageV2), 160)
        self.assertEqual(io._RUsageV2.pageins.offset, 48)
        self.assertEqual(io._RUsageV2.footprint_bytes.offset, 72)
        self.assertEqual(io._RUsageV2.disk_read_bytes.offset, 144)
        self.assertEqual(ctypes.sizeof(io._VMStats), 152)
        self.assertEqual(io._VMStats.external_pages.offset, 136)

    def test_counters_and_endpoints(self):
        a = dict(monotonic_ns=20, cpu_ns=10, disk_read_bytes=1234, disk_write_bytes=0,
                 minor_faults=9, major_faults=2, pressure_level=1, system_file_backed_bytes=900)
        b = dict(monotonic_ns=80, cpu_ns=30, disk_read_bytes=5330, disk_write_bytes=0,
                 minor_faults=10, major_faults=1, pressure_level=2, system_file_backed_bytes=500,
                 pageins=2)
        d = io.delta(a, b)
        self.assertEqual(d["elapsed_ns"], 60)
        self.assertEqual(d["cpu_ns"], 20)
        self.assertEqual(d["disk_read_bytes"], 4096)
        self.assertEqual(d["disk_write_bytes"], 0)
        self.assertEqual(d["minor_faults"], 1)
        self.assertIsNone(d["major_faults"])  # Counter reset.
        self.assertIsNone(d["pageins"])  # Missing baseline.
        self.assertEqual(d["pressure_level_before"], 1)
        self.assertEqual(d["pressure_level_after"], 2)
        self.assertEqual(d["system_file_backed_bytes_before"], 900)
        self.assertEqual(d["system_file_backed_bytes_after"], 500)

    def test_portable_clocks_without_darwin_or_resource(self):
        with patch.object(io, "_LIB", None), patch.object(io, "resource", None):
            d = io.delta(io.snapshot(), io.snapshot())
        self.assertGreaterEqual(d.pop("elapsed_ns"), 0)
        self.assertGreaterEqual(d.pop("cpu_ns"), 0)
        self.assertTrue(all(v is None for v in d.values()))

    def test_unavailable_apis_are_independent(self):
        with (patch.object(io, "_LIB", object()),
              patch.object(io, "_file_backed", side_effect=OSError),
              patch.object(io, "_pressure", lambda out: out.update(pressure_level=1))):
            sample = io.snapshot()
        self.assertEqual(sample["pressure_level"], 1)
        self.assertIsNone(sample["system_file_backed_bytes"])
        self.assertIsNone(sample["disk_read_bytes"])

    @unittest.skipUnless(sys.platform == "darwin", "Darwin kernel counters")
    def test_self_snapshot(self):
        a, b = io.snapshot(), io.snapshot()
        d = io.delta(a, b)
        json.dumps(d, allow_nan=False)
        for key in ("elapsed_ns", "cpu_ns", "disk_read_bytes", "disk_write_bytes", "pageins"):
            self.assertGreaterEqual(d[key], 0, key)
        for key in ("rss_bytes", "footprint_bytes", "system_file_backed_bytes"):
            self.assertGreater(a[key], 0, key)
        self.assertIn(a["pressure_level"], (1, 2, 4))


if __name__ == "__main__":
    unittest.main()
