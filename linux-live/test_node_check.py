import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import node_check as node


class NodeCheckTests(unittest.TestCase):
    def test_device_names_only(self):
        summary = """
driverUUID = private-driver-id
GPU0:
    deviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
    deviceName = AMD Radeon RX 580 Series (RADV POLARIS10)
    deviceUUID = private-card-id
    driverInfo = private-info
GPU1:
    deviceType = PHYSICAL_DEVICE_TYPE_CPU
    deviceName = llvmpipe (LLVM 19, 256 bits)
    pipelineCacheUUID = private-cache-id
"""
        result = subprocess.CompletedProcess([], 0, stdout=summary)
        with patch.object(subprocess, "run", return_value=result) as run:
            self.assertEqual(node.vulkan_devices(), [
                "AMD Radeon RX 580 Series (RADV POLARIS10) (dedicated)",
                "llvmpipe (LLVM 19, 256 bits) (software)",
            ])
            self.assertEqual(run.call_args.args[0], ["/usr/bin/vulkaninfo", "--summary"])
            self.assertNotIn("DISPLAY", run.call_args.kwargs["env"])
        for value in ("Serial 123", "card 0000:01:00.0", "uuid-deadbeef", "AABB112233DD"):
            self.assertEqual(node.label(value), "unknown")
        with patch.object(subprocess, "run", side_effect=FileNotFoundError):
            self.assertEqual(node.vulkan_devices(), [])
        with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("test", 1)):
            self.assertEqual(node.vulkan_devices(), [])

    def test_drm_no_identifiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            drm = Path(tmp)
            device = drm / "card0/device"
            device.mkdir(parents=True)
            (device / "vendor").write_text("0x1002\n")
            (device / "driver").symlink_to("../drivers/amdgpu")
            (device / "mem_info_vram_total").write_text(str(8 * node.GIB))
            (drm / "card0-DP-1").mkdir()
            (drm / "renderD128").mkdir()
            self.assertEqual(list(node.drm_cards(drm)), ["AMD · driver amdgpu · VRAM 8.0 GiB"])

    def test_live_and_filesystems(self):
        mounts = (
            "13 0 0:7 / / ro - overlay overlay rw\n"
            "16 0 0:8 / /home rw - ext4 local rw\n"
            "17 0 0:9 / /home/a\\040b rw - tmpfs tmpfs rw\n"
        )
        self.assertEqual(node.filesystem(Path("/"), mounts), "overlay")
        self.assertEqual(node.filesystem(Path("/home/test"), mounts), "ext4")
        self.assertEqual(node.filesystem(Path("/home/a b"), mounts), "tmpfs")
        self.assertIsNone(node.filesystem(Path("/home"), ""))
        with tempfile.TemporaryDirectory() as tmp:
            medium = Path(tmp) / "medium"
            self.assertFalse(node.is_live("quiet", medium))
            self.assertTrue(node.is_live("quiet boot=live", medium))
            medium.mkdir()
            self.assertTrue(node.is_live("", medium))

    def test_target_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with patch.object(os, "geteuid", return_value=0):
                self.assertRaises(node.Unavailable, node.check_target, home, False, "ext4")
            with patch.object(os, "geteuid", return_value=1000), patch.object(os, "getuid", return_value=1000):
                for kind in (None, "overlay", "tmpfs", "nfs", "smb3"):
                    self.assertRaises(node.Unavailable, node.check_target, home, False, kind)
                self.assertRaises(node.Unavailable, node.check_target, home, True, "ext4")
                self.assertRaises(node.Unavailable, node.check_target, home, False, "ext4", True)
                with patch.object(Path, "stat") as stat:
                    stat.return_value.st_uid = 1000
                    node.check_target(home, False, "ext4")
                    stat.return_value.st_uid = 1001
                    self.assertRaises(node.Unavailable, node.check_target, home, False, "ext4")

    def test_read_only_default(self):
        with patch.object(node.sys, "platform", "linux"), patch.object(node.sys, "argv", ["ramo-node-check"]), \
                patch.object(node, "report") as report, patch.object(node, "measure") as measure:
            self.assertEqual(node.main(), 0)
            report.assert_called_once()
            measure.assert_not_called()

    def test_small_synthetic_reads(self):
        self.assertEqual(node.EXPERT * 12, 198 * node.MIB)
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            reads = []
            pread = os.pread

            def observe(fd, length, offset):
                self.assertEqual(os.fstat(fd).st_mode & 0o077, 0)
                reads.append(offset)
                return pread(fd, length, offset)

            with patch.object(node, "free_bytes", return_value=6 * node.GIB), \
                    patch.object(os, "pread", side_effect=observe), \
                    patch.object(os, "posix_fadvise", side_effect=OSError, create=True):
                elapsed, advised = node.measure(home, step=4096)
            self.assertEqual(set(elapsed), {1, 3})
            self.assertFalse(advised)
            self.assertEqual(sorted(reads), [i * 4096 for i in range(12) for _ in range(2)])
            self.assertEqual(list(home.iterdir()), [])

    def test_protect_storage_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            self.assertRaises(node.Unavailable, node.measure, home, 32 * node.MIB)
            with patch.object(node, "free_bytes", return_value=node.RESERVE), patch.object(os, "write") as write:
                self.assertRaises(node.Unavailable, node.measure, home)
                write.assert_not_called()
            with patch.object(node, "free_bytes", return_value=6 * node.GIB), patch.object(os, "pread", return_value=b""):
                self.assertRaises(OSError, node.measure, home, 4096)
            self.assertEqual(list(home.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
