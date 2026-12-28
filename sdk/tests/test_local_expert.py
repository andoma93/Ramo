"""Offline local adapter tests. Only the synthetic framed child runs."""

import base64
from contextlib import contextmanager
import os
from pathlib import Path
import struct
import subprocess
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sdk"))
sys.path.insert(0, str(ROOT / "examples"))
import local_expert as ipc

from ramo import ProtocolError, Unavailable


HELPER = Path("RamoExpert.app/Contents/MacOS/ramo-expert").absolute()
INIT = b"\x01\x02"
RELEASE = b"\x04"
READY = "import sys, time, struct\noutput = sys.stdout.buffer\noutput.write(b'\\x01')\noutput.flush()\n"
FIXTURE = READY + r"""
source = sys.stdin.buffer
for op in (1, 2, 2, 3, 3, 4):
    marker, n = struct.unpack(">BI", source.read(5))
    body = source.read(n)
    assert marker == 167 and len(body) == n and body[0] == op
    if op == 2:
        assert body[1:] == bytes(n - 1)
    result = b"\x01"
    if op == 3:
        result += b"x" * (4096 * body[1])
    output.write(struct.pack(">BI", 167, len(result)) + result)
    output.flush()
"""


def call(lease, body):
    encoded = base64.b64encode(body).decode("ascii")
    reply = lease._call("expert", data=encoded)
    return base64.b64decode(reply["data"], validate=True)


class TransitionTests(unittest.TestCase):
    def test_exact_catalog_and_shapes(self):
        size = 324 * 2**20
        self.assertEqual(ipc._plan(None, INIT), (size, 1))
        self.assertEqual(ipc._plan(size, b"\x02" + bytes(ipc.CHUNK)), (size - ipc.CHUNK, 1))
        self.assertEqual(ipc._plan(0, RELEASE), (None, 1))
        for op in (3, 7):
            for rows in (1, 32):
                data = bytes((op, rows)) + bytes(rows * 4120)
                self.assertEqual(ipc._plan(0, data), (0, 1 + 4096 * rows))
                with self.assertRaises(ProtocolError):
                    ipc._plan(0, data[:-1])
        for state, body in ((None, b"\x01\x01"), (None, b"\x05\x01"), (None, b""),
                            (size, INIT), (size, RELEASE), (1, b"\x02"), (0, b"\x02\x01"),
                            (0, b"\x07\0"), (0, b"\x03\x21" + bytes(33 * 4120)),
                            (0, b"\x06"), (0, RELEASE * 2)):
            with self.assertRaises(ProtocolError):
                ipc._plan(state, body)

    @patch.object(subprocess, "Popen")
    def test_no_helper_search(self, start):
        with self.assertRaises(Unavailable), ipc.LocalExpert(sys.executable):
            self.fail()
        start.assert_not_called()


@unittest.skipUnless(os.name == "posix", "Local helper uses POSIX pipes.")
class FramingTests(unittest.TestCase):
    @contextmanager
    def child(self, program):
        launch = subprocess.Popen
        children = []

        def start(args, **kwargs):
            self.assertEqual(args, [str(HELPER)])
            self.assertEqual(kwargs["env"], {})
            self.assertEqual(kwargs["cwd"], "/")
            child = launch([sys.executable, "-I", "-B", "-c", program], **kwargs)
            children.append(child)
            return child

        with (patch.object(Path, "is_file", return_value=True),
              patch.object(Path, "resolve", return_value=HELPER),
              patch.object(os, "access", return_value=True),
              patch.object(ipc.subprocess, "Popen", side_effect=start)):
            try:
                yield ipc.LocalExpert(HELPER)
            finally:
                self.assertEqual(len(children), 1)
                self.assertIsNotNone(children[0].poll())
                self.assertTrue(children[0].stdin.closed and children[0].stdout.closed)

    def test_framing_timing_release_and_idempotent_cleanup(self):
        with self.child(FIXTURE) as lease, patch.object(ipc, "_BANK_BYTES", ipc.CHUNK + 1):
            with lease:
                self.assertEqual(lease.status()["used"], 0)
                for data in ("?", "A" * 400000, b"A"):
                    with self.assertRaises(ProtocolError):
                        lease._call("expert", data=data)
                with self.assertRaises(ProtocolError):
                    lease._call("other", data="AQI=")
                self.assertEqual(call(lease, INIT), b"\x01")
                self.assertEqual(lease.status()["used"], ipc.CHUNK + 1)
                for size in (ipc.CHUNK, 1):
                    self.assertEqual(call(lease, b"\x02" + bytes(size)), b"\x01")
                self.assertEqual(call(lease, b"\x03\x01" + bytes(4120)), b"\x01" + b"x" * 4096)
                reply = call(lease, b"\x07\x20" + bytes(32 * 4120))
                success, first, second = struct.unpack(">BQQ", reply[:17])
                self.assertEqual(success, 1)
                self.assertEqual(first, second)
                self.assertTrue(0 < first <= ipc._STEP_NS)
                self.assertEqual(reply[17:], b"x" * (32 * 4096))
                self.assertEqual(call(lease, RELEASE), b"\x01")
                self.assertEqual(lease.status()["used"], 0)
            lease.close()
            with self.assertRaises(Unavailable):
                call(lease, INIT)

    def test_malformed_reply_does_not_commit_a_charge(self):
        for frame in (b"\x00\0\0\0\1\1", b"\xa7\xff\xff\xff\xff", b"\xa7\0\0\0\1\0"):
            with self.subTest(frame=frame), self.child(READY + f"output.write({frame!r})\noutput.flush()\n"
                                                      "sys.stdin.buffer.read()") as lease:
                with lease, self.assertRaises(ProtocolError):
                    call(lease, INIT)
                self.assertEqual(lease.status()["used"], 0)

    def test_startup_error_and_expired_deadline_reap_the_child(self):
        with self.child("import sys; sys.stdout.buffer.write(b'!')") as lease:
            with self.assertRaises(ProtocolError), lease:
                self.fail()
        with self.child(READY + "sys.stdin.buffer.read()") as lease:
            with lease, patch.object(ipc, "_STEP_NS", 0), self.assertRaises(Unavailable):
                call(lease, INIT)


if __name__ == "__main__":
    unittest.main()
