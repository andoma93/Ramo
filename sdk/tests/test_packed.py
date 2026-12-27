"""CPU-only synthetic tests for the lossless local expert pack."""

import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import _mixed, _packed
from ramo._expert_wire import Layout


class PackedGeometryTests(unittest.TestCase):
    def test_qwen3_layout(self):
        self.assertEqual(_packed._row_bytes(), 2_654_208)
        self.assertEqual(_packed._payload_bytes(), 48 * 128 * 2_654_208)
        self.assertEqual(_packed._row_bytes() % 16_384, 0)
        self.assertEqual(_packed._HEADER, 16_384)


class PackedTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.model = self.root / "source"
        self.model.mkdir()
        self.output = self.root / "experts.ramopack"
        shape = Layout(4, 128, 64, 2)
        tiny = patch.multiple(_mixed, _LAYERS=2, _SHAPE=shape)
        tiny.start()
        self.addCleanup(tiny.stop)
        self.config = self.model / "config.json"
        config = dict(model_type="qwen3_moe", num_hidden_layers=2, num_experts=4,
                      num_experts_per_tok=2, hidden_size=128, moe_intermediate_size=64,
                      quantization=dict(bits=4, group_size=64, mode="affine"),
                      extra="private-metadata")
        self.config.write_text(json.dumps(config), encoding="utf-8")
        # Spread each expert over two shards and reverse their tensor order.
        # Row contents distinguish the field, expert, layer and byte position.
        self.fields, self.payload = [{}, {}], [bytearray(), bytearray()]
        self.expected = [[bytearray() for _ in range(4)] for _ in range(2)]
        planes = []
        for layer in range(2):
            for j, (proj, key, dims, total) in enumerate(shape.tensors()):
                rows = []
                for expert in range(4):
                    seed = 36 * layer + 9 * expert + j
                    block = bytes((seed + 11 * k) & 255 for k in range(64))
                    row = block * (total // (4 * len(block)))
                    self.expected[layer][expert].extend(row)
                    rows.append(row)
                name = f"model.layers.{layer}.mlp.switch_mlp.{proj}.{key}"
                planes.append((j % 2, name, list(dims), "U32" if key == "weight" else "BF16", rows))
        for i, name, dims, dtype, rows in reversed(planes):
            start = len(self.payload[i])
            self.payload[i].extend(b"".join(rows))
            self.fields[i][name] = dict(shape=dims, dtype=dtype,
                                        data_offsets=[start, len(self.payload[i])])
        self.save_shards()

    def save_shards(self):
        for i in range(2):
            header = json.dumps(self.fields[i]).encode()
            (self.model / f"model-{i}.safetensors").write_bytes(
                struct.pack("<Q", len(header)) + header + self.payload[i])

    def build(self):
        return _packed.prepare_packed(self.model, self.output, cpu=True)

    def test_exact_order_integrity_and_read_only_registration(self):
        originals = {p: p.read_bytes() for p in self.model.iterdir()}
        length = self.build()
        data = self.output.read_bytes()
        self.assertEqual(length, len(data))
        self.assertEqual(data[-32:], hashlib.sha256(data[:-32]).digest())
        self.assertNotIn(b"private-metadata", data[:_packed._HEADER])
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(self.output.stat().st_mode) & 0o077, 0)
        registered = []

        def register(mapping, f):
            self.assertFalse(f.closed)
            registered.append(mapping)

        pack = _packed.Packed(self.output, self.model, SimpleNamespace(register=register))
        self.addCleanup(pack.close)
        self.assertEqual(registered, [pack.data])
        self.assertEqual(pack.source_digest, _mixed._source(self.model)[0])
        self.assertEqual(pack.size, len(self.expected[0][0]))
        self.assertEqual(length, pack.offset + pack.size * 8 + 32)
        with self.assertRaises(TypeError):
            pack.data[0] = 0
        for layer in (1, 0):
            for expert in (3, 0, 2, 1):
                offset = pack.offset + (layer * 4 + expert) * pack.size
                self.assertEqual(pack.data[offset:offset + pack.size], self.expected[layer][expert])
        pack.close()
        self.assertTrue(pack.data.closed)
        self.assertEqual(originals, {p: p.read_bytes() for p in self.model.iterdir()})

    def test_cpu_consent_and_destination_checked_before_source(self):
        with patch.object(_mixed, "_source", side_effect=AssertionError("Unexpected read")):
            for kw in ({}, {"cpu": False}, {"cpu": 1}, {"cpu": "yes"}):
                with self.assertRaisesRegex(ValueError, "CPU"):
                    _packed.prepare_packed(self.model, self.output, **kw)
            with self.assertRaises(ValueError):
                _packed.prepare_packed(self.model, self.model / "model-other.safetensors", cpu=True)
            with patch.object(_packed.shutil, "disk_usage", return_value=SimpleNamespace(free=1)):
                with self.assertRaisesRegex(OSError, "space"):
                    self.build()
        self.assertFalse(self.output.exists())

    def test_existing_file_and_simultaneous_writer_are_preserved(self):
        def publish(_temporary, dest):
            Path(dest).write_bytes(b"other writer")
            raise FileExistsError

        with patch.object(_packed.os, "link", side_effect=publish):
            with self.assertRaises(FileExistsError):
                self.build()
        with self.assertRaises(FileExistsError):
            self.build()
        self.assertEqual(self.output.read_bytes(), b"other writer")
        self.assertEqual(set(self.root.iterdir()), {self.model, self.output})

    @unittest.skipUnless(os.name == "posix", "Requires local symlinks")
    def test_dangling_output_link_is_not_followed(self):
        target = self.root / "missing"
        self.output.symlink_to(target)
        with self.assertRaises(FileExistsError):
            self.build()
        self.assertFalse(target.exists())
        self.assertTrue(self.output.is_symlink())

    def test_invalid_source_layout_and_interrupted_publish(self):
        first = next(iter(self.fields[0].values()))
        with patch.dict(first, dtype="F32"):
            self.save_shards()
            with self.assertRaisesRegex(ValueError, "layout"):
                self.build()
        self.save_shards()
        with patch.object(_packed.os, "fsync", side_effect=OSError("Write failed")):
            with self.assertRaisesRegex(OSError, "Write failed"):
                self.build()
        self.assertEqual(list(self.root.iterdir()), [self.model])

    def test_rejects_bad_geometry_padding_truncation_and_checksum(self):
        self.build()
        raw = self.output.read_bytes()
        for idx in (0, 8, 20, 22, _packed._HEADER - 1):
            # Even a valid trailer must not allow arbitrary header fields.
            body = bytearray(raw[:-32])
            body[idx] ^= 1
            self.output.write_bytes(body + hashlib.sha256(body).digest())
            with self.assertRaisesRegex(ValueError, "format"):
                _packed.Packed(self.output, self.model)
        for invalid in (raw[:16], raw[:-1], raw + b"x"):
            self.output.write_bytes(invalid)
            with self.assertRaisesRegex(ValueError, "length"):
                _packed.Packed(self.output, self.model)
        for idx in (_packed._HEADER, len(raw) - 33, len(raw) - 1):
            corrupted = bytearray(raw)
            corrupted[idx] ^= 1
            self.output.write_bytes(corrupted)
            with self.assertRaisesRegex(ValueError, "checksum"):
                _packed.Packed(self.output, self.model)

    def test_source_hash_covers_configuration_and_both_shards(self):
        self.build()
        original = self.config.read_bytes()
        self.config.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "different source"):
            _packed.Packed(self.output, self.model)
        self.config.write_bytes(original)
        for shard in self.payload:
            shard[-1] ^= 1
            self.save_shards()
            with self.assertRaisesRegex(ValueError, "different source"):
                _packed.Packed(self.output, self.model)
            shard[-1] ^= 1

    def test_failed_registration_closes_mapping(self):
        self.build()
        seen = []

        def register(mapping, _file):
            seen.append(mapping)
            raise RuntimeError("Not registered")

        with self.assertRaisesRegex(RuntimeError, "Not registered"):
            _packed.Packed(self.output, self.model, SimpleNamespace(register=register))
        self.assertTrue(seen[0].closed)


if __name__ == "__main__":
    unittest.main()
