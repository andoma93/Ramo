"""Set RAMO_TEST_EXPERT to the helper. RAMO_TEST_STAGE=1 also uploads a 334 MiB layer."""

import os
import struct
import subprocess
import sys
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_expert_worker as fixture

from ramo._expert_wire import CHUNK, LAYOUTS

WORKER = os.environ.get("RAMO_TEST_EXPERT")
READY = b"\x01"
ACK = fixture.frame(READY)
BEGIN = fixture.frame(b"\x01\x01")
RELEASE = fixture.frame(b"\x04")
STAGE = fixture.frame(b"\x05\x01")


def stage_chunks():
    """Uniform causal attention and a zero MoE. Never materialize the whole bank."""
    # Input RMS scale one. Zero queries/keys make attention average its prefix.
    # V and O have constant affine offsets 1/2048 and 1/4096. On a row of
    # +/-1 they reproduce its sign. The residual adds the original input.
    fields = [(4096, 0x3f80), (4096 + 512, 0)]
    for inputs, outputs, bias in ((2048, 4096, 0), (2048, 512, 0), (2048, 512, 0x3a00),
                                  (4096, 2048, 0x3980), (2048, 128, 0)):
        size = inputs * outputs
        fields.extend(((size // 2, 0), (size // 32, 0), (size // 32, bias)))
    fields.append((LAYOUTS[2].bank_bytes, 0))
    data = bytearray()
    for size, bits in fields:
        while size:
            length = min(CHUNK - len(data), size)
            data.extend(struct.pack("<H", bits) * (length // 2))
            size -= length
            if len(data) == CHUNK:
                yield bytes(data)
                data.clear()
    if data:
        yield bytes(data)


def stage_frame(position, *rows):
    data = b"".join(struct.pack("<H", bits) * 2048 for bits in rows)
    return fixture.frame(struct.pack(">BBH", 6, len(rows), position) + data)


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

    def test_stage_rejects_invalid_headers_and_incomplete_uploads(self):
        for body in (b"\x05", b"\x05\0", b"\x05\x05", b"\x05\x01\0", b"\x06\x01\0\0"):
            self.assertEqual(self.execute(fixture.frame(body), 1), READY)
        bad_norm = fixture.frame(b"\x02\x80\x7f" + bytes(CHUNK - 2))
        for bad in (STAGE, BEGIN, RELEASE, stage_frame(0, 0), fixture.frame(b"\x02" + bytes(CHUNK - 1)), bad_norm):
            self.assertEqual(self.execute(STAGE + bad, 1), READY + ACK)
        self.assertEqual(self.execute(fixture.frame(b"\x05\x04")), READY + ACK)
        bank = BEGIN + fixture.frame(b"\x02" + bytes(LAYOUTS[1].bank_bytes))
        self.assertEqual(self.execute(bank + stage_frame(0, 0), 1), READY + 2 * ACK)

    @contextmanager
    def stage_worker(self):
        path = Path(WORKER).resolve(strict=True)
        with subprocess.Popen([path], cwd="/", env={}, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL) as child:
            timeout = threading.Timer(60, child.kill)
            timeout.start()
            try:
                def exchange(request, expected=ACK):
                    child.stdin.write(request)
                    child.stdin.flush()
                    if expected is None:
                        self.assertEqual(child.stdout.read(1), b"")
                        self.assertEqual(child.wait(timeout=5), 1)
                    else:
                        self.assertEqual(child.stdout.read(len(expected)), expected)

                self.assertEqual(child.stdout.read(1), READY)
                exchange(STAGE)
                uploaded = 0
                for data in stage_chunks():
                    exchange(fixture.frame(b"\x02" + data))
                    uploaded += len(data)
                self.assertEqual(uploaded, 350511616)
                yield exchange
                child.stdin.close()
                if child.returncode is None:
                    self.assertEqual(child.wait(timeout=5), 0)
                    self.assertEqual(child.stdout.read(), b"")
            finally:
                timeout.cancel()
                timeout.join()
                if child.poll() is None:
                    child.kill()

    @unittest.skipUnless(os.environ.get("RAMO_TEST_STAGE") == "1", "Set RAMO_TEST_STAGE=1 for layer uploads.")
    def test_stage_causal_prefix_reset_and_release(self):
        plus, minus = 0x3f80, 0xbf80

        def result(*values):
            return fixture.frame(READY + b"".join(struct.pack("<H", v) * 2048 for v in values))

        with self.stage_worker() as exchange:
            # First output is +2. The second sees both signs, giving -1.
            exchange(stage_frame(0, plus, minus), result(0x4000, minus))
            exchange(stage_frame(0, minus), result(0xc000))
            exchange(stage_frame(1, plus), result(plus))
            # Exercise the maximum row count and a two-byte position.
            for pos in range(0, 288, 32):
                exchange(stage_frame(pos, *([plus] * 32)), result(*([0x4000] * 32)))
            exchange(RELEASE)
            exchange(BEGIN)
            exchange(fixture.frame(b"\x02" + bytes(LAYOUTS[1].bank_bytes)))
            exchange(RELEASE)

    @unittest.skipUnless(os.environ.get("RAMO_TEST_STAGE") == "1", "Set RAMO_TEST_STAGE=1 for layer uploads.")
    def test_stage_rejects_invalid_activations_and_positions(self):
        for name, request in (
            ("skipped position", stage_frame(2, 0)), ("over context", stage_frame(4096, 0)),
            ("nonfinite", stage_frame(0, 0x7f80)), ("too many rows", stage_frame(0, *([0] * 33))),
            ("short row", fixture.frame(b"\x06\x01\0\0")), ("bank operation", fixture.frame(b"\x03\x01")),
        ):
            with self.subTest(name=name), self.stage_worker() as exchange:
                exchange(request, None)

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
