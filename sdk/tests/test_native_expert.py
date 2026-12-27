"""Opt in with RAMO_TEST_EXPERT pointing to the built macOS helper."""

import os
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_expert_worker as fixture

from ramo._expert_wire import CHUNK, LAYOUTS

WORKER = os.environ.get("RAMO_TEST_EXPERT")
READY = b"\x01"
ACK = fixture.frame(READY)
BEGIN = fixture.frame(b"\x01\x01")
RELEASE = fixture.frame(b"\x04")


@unittest.skipUnless(WORKER, "Set RAMO_TEST_EXPERT to the native expert helper.")
class NativeExpertTest(unittest.TestCase):
    def execute(self, payload, expected_status=0):
        # Match the desktop agent. No working tree, Python or environment lookup.
        path = Path(WORKER).resolve(strict=True)
        result = subprocess.run([path], cwd="/", env={}, input=payload, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, expected_status)
        return result.stdout

    def test_wire_parity_for_decode_sorted_prefill_and_reload(self):
        fixture.ExpertWorkerTest.setUpClass()
        case = fixture.ExpertWorkerTest()
        requests = bytearray()
        expected = bytearray(READY)
        for rows in ((1, 31, 32, 1), (32, 1)):
            requests.extend(BEGIN + fixture.frame(case.upload))
            expected.extend(ACK * 2)
            for count in rows:
                body, result = case.vectors(count)
                self.assertTrue(any(result[1:]))
                requests.extend(fixture.frame(body))
                expected.extend(fixture.frame(result))
            requests.extend(RELEASE)
            expected.extend(ACK)

        reference = subprocess.run(
            [sys.executable, "-B", "-m", "ramo._expert_worker"], cwd=fixture.SDK,
            env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
            input=requests, capture_output=True, timeout=30,
        )
        self.assertEqual(reference.returncode, 0)
        self.assertEqual(reference.stdout, bytes(expected))
        self.assertEqual(self.execute(requests), reference.stdout)

    def test_rejects_bad_frames_and_uploads_without_reply(self):
        short_large_bank = fixture.frame(b"\x01\x02") + fixture.frame(b"\x02" + bytes(CHUNK - 1))
        for name, request, replies in (
            ("header", b"\xa7", 0), ("bad marker", b"\0" + BEGIN[1:], 0),
            ("empty", fixture.frame(b""), 0), ("oversize", fixture.frame(bytes(CHUNK + 2)), 0),
            ("truncated", BEGIN[:-1], 0), ("unknown layout", fixture.frame(b"\x01\x03"), 0),
            ("unloaded", RELEASE, 0), ("duplicate", BEGIN + BEGIN, 1),
            ("incomplete", BEGIN + RELEASE, 1), ("short large bank", short_large_bank, 1),
        ):
            with self.subTest(name=name):
                self.assertEqual(self.execute(request, 1), READY + ACK * replies)

    def test_rejects_corruption_invalid_routes_and_reuse_after_release(self):
        layout = LAYOUTS[1]
        bank = bytearray(layout.bank_bytes)
        loaded = BEGIN + fixture.frame(b"\x02" + bank)
        # One BF16 row of ones, distinct IDs, probabilities 0.25 and 0.75.
        row = b"\x03\x01" + b"\x80\x3f" * layout.width
        scores = b"\x80\x3e\x40\x3f"
        valid = row + b"\x07\0" + scores
        # A host without Python MLX can still exercise a real native forward.
        zero = fixture.frame(b"\x01" + bytes(layout.width * 2))
        self.assertEqual(self.execute(loaded + fixture.frame(valid) + RELEASE), READY + ACK * 2 + zero + ACK)
        for name, body in (
            ("zero rows", b"\x03\0"), ("too many rows", b"\x03\x21" + bytes(layout.request_bytes(33))),
            ("short input", valid[:-1]), ("NaN", valid[:2] + b"\xc0\x7f" + valid[4:]),
            ("duplicate expert", row + b"\x01\x01" + scores), ("invalid expert", row + b"\x08\0" + scores),
            ("invalid sum", valid[:-4] + bytes(4)), ("infinite score", valid[:-4] + b"\x80\x7f\0\0"),
            ("negative score", valid[:-4] + b"\x80\xbf\0\x40"),
        ):
            with self.subTest(name=name):
                self.assertEqual(self.execute(loaded + fixture.frame(body), 1), READY + ACK * 2)
        self.assertEqual(self.execute(loaded + RELEASE + fixture.frame(valid), 1), READY + ACK * 3)
        offset = 0
        for _, name, _, size in layout.tensors():
            if name != "weight":
                bank[offset:offset + 2] = b"\x80\x7f"
                with self.subTest(field=offset):
                    self.assertEqual(self.execute(BEGIN + fixture.frame(b"\x02" + bank), 1), READY + ACK)
                bank[offset:offset + 2] = bytes(2)
            offset += size
        # Finite BF16 scales can overflow the computation. Never emit a nonfinite row.
        extreme = b"".join((b"\xff" if name == "weight" else b"\x7f") * size
                           for _, name, _, size in layout.tensors())
        payload = BEGIN + fixture.frame(b"\x02" + extreme) + fixture.frame(valid)
        self.assertEqual(self.execute(payload, 1), READY + ACK * 2)


if __name__ == "__main__":
    unittest.main()
