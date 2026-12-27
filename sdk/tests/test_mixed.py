"""Small local files only. Numerical checks use the optional MLX CPU stream."""

import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import _mixed as mixed
from ramo._expert_wire import Layout


class MixedTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.model = self.root / "source"
        self.model.mkdir()
        self.output = self.root / "experts.ramo"
        self.calibration = self.root / "counts.json"
        tiny = patch.multiple(mixed, _LAYERS=2, _SHAPE=Layout(8, 128, 128, 2), _BATCH=3)
        tiny.start()
        self.addCleanup(tiny.stop)
        self.freq = [[0, 7, 7, 0, 5, 0, 0, 0], [1, 0, 0, 0, 0, 0, 1, 3]]
        self.calibration.write_text(json.dumps(self.freq))
        self.config = self.model / "config.json"
        self.settings = dict(model_type="qwen3_moe", num_hidden_layers=2, num_experts=8,
                             num_experts_per_tok=2, hidden_size=128, moe_intermediate_size=128,
                             quantization=dict(bits=4, group_size=64, mode="affine"))
        self.config.write_text(json.dumps(self.settings))
        self.shard = self.model / "model.safetensors"
        self.fields, self.payload = {}, bytearray()
        for layer in range(2):
            for proj, key, shape, length in mixed._SHAPE.tensors():
                start = len(self.payload)
                if key == "weight":
                    for i in range(8):
                        # Make row IDs and projection order visible after conversion.
                        seed = i + layer * 8 + mixed._PROJECTIONS.index(proj) * 16
                        block = bytes((seed + j * 13) & 255 for j in range(128))
                        self.payload.extend(block * (length // (8 * len(block))))
                else:
                    value = 0x3E00 if key == "scales" else 0xBF80
                    self.payload.extend(struct.pack("<H", value) * (length // 2))
                name = f"model.layers.{layer}.mlp.switch_mlp.{proj}.{key}"
                self.fields[name] = dict(shape=list(shape), dtype="U32" if key == "weight" else "BF16",
                                         data_offsets=[start, len(self.payload)])
        self.save_source()

    def save_source(self):
        header = json.dumps(self.fields).encode()
        self.shard.write_bytes(struct.pack("<Q", len(header)) + header + self.payload)

    def fake_sidecar(self):
        digest, _ = mixed._source(self.model)
        header = mixed._header(3, 2, mixed._select(self.freq, 2), digest)
        data = header + bytes(12 * sum(field[-1] for field in mixed._fields(3)))
        return data + hashlib.sha256(data).digest()

    def test_hot_ties_and_lookup_preserve_global_ids(self):
        self.assertEqual(mixed._select(self.freq, 2), [[1, 2], [0, 7]])
        self.output.write_bytes(self.fake_sidecar())
        result = mixed.Mixed(self.output, self.model)
        self.addCleanup(result.close)
        self.assertEqual((result.hot, result.cold, result.bits), (2, 6, 3))
        self.assertEqual(result.lookup, [[0, -1, -1, 1, 2, 3, 4, 5], [-1, 0, 1, 2, 3, 4, 5, -1]])
        cursor = mixed._HEADER
        for layer in result.spans:
            self.assertEqual(len(layer), 9)
            for i, (data, pos, n) in enumerate(layer):
                self.assertIs(data, result.data)
                self.assertEqual(pos, cursor)
                self.assertEqual(n, 128 * (48 if i % 3 == 0 else 4))
                cursor += n * result.cold
        self.assertEqual(cursor + 32, len(result.data))
        with self.assertRaises(TypeError):
            result.data[0] = 0

    def test_consent_calibration_and_limits(self):
        for kwargs in ({}, dict(cpu=True), dict(gpu=True), dict(cpu=True, gpu=1)):
            with self.assertRaises(ValueError):
                mixed.prepare_mixed(self.model, self.calibration, self.output, hot=2, **kwargs)
        for bits, hot in ((4, 3), (2.0, 4), (True, 1), (2, 0), (3, 8), (2, False)):
            with self.assertRaises(ValueError):
                mixed._options(bits, hot)
        for bad in (None, [], self.freq[:1], [[0], [1]], *([row, [0] * 8] for row in
                    ([0] * 7 + [-1], [1.0] * 8, [True] * 8, ["1"] * 8))):
            with self.assertRaises(ValueError):
                mixed._select(bad, 2)
        self.assertFalse(self.output.exists())

    def test_source_geometry_offsets_and_dtype(self):
        for key, value in (("bits", 3), ("mode", "mxfp4"), ("group_size", 32)):
            settings = self.settings | dict(quantization=self.settings["quantization"] | {key: value})
            self.config.write_text(json.dumps(settings))
            with self.assertRaises(ValueError):
                mixed._source(self.model)
        self.config.write_text(json.dumps(self.settings))
        first = next(iter(self.fields.values()))
        for key, value in (("shape", [8, 64, 32]), ("dtype", "BF16"), ("data_offsets", [False, 1]),
                           ("data_offsets", [0, 2]), ("data_offsets", [-1, 1])):
            with patch.dict(first, {key: value}):
                self.save_source()
                with self.assertRaises(ValueError):
                    index = {}
                    mixed._index(self.shard.read_bytes(), index)
                    mixed._validate(index)

    def test_reject_corruption_truncation_wrong_source_and_forged_ids(self):
        blob = self.fake_sidecar()
        for offset, value in ((0, 0), (8, 1), (18, 32), (20, 4), (22, 8),
                              (mixed._PREFIX.size, 2), (mixed._PREFIX.size, 8), (mixed._HEADER - 1, 1)):
            altered = bytearray(blob[:-32])
            altered[offset] = value
            self.output.write_bytes(altered + hashlib.sha256(altered).digest())
            with self.assertRaises(ValueError):
                mixed.Mixed(self.output, self.model)
        for invalid in (blob[:10], blob[:-1], blob + b"x",
                        blob[:mixed._HEADER] + b"x" + blob[mixed._HEADER + 1:]):
            self.output.write_bytes(invalid)
            with self.assertRaises(ValueError):
                mixed.Mixed(self.output, self.model)
        self.output.write_bytes(blob)
        self.payload[0] ^= 1
        self.save_source()
        with self.assertRaisesRegex(ValueError, "different source"):
            mixed.Mixed(self.output, self.model)

    def test_cpu_conversion_matches_mlx_and_leaves_original_unchanged(self):
        try:
            import mlx.core as mx
            import numpy as np
        except ImportError:
            self.skipTest("Optional MLX dependencies unavailable.")
        original = self.shard.read_bytes()
        with mx.stream(mx.cpu):
            for bits in (2, 3):
                with self.subTest(bits=bits):
                    path = self.output.with_suffix(f".q{bits}")
                    size = mixed.prepare_mixed(self.model, self.calibration, path, bits=bits,
                                               hot=2, cpu=True, gpu=True)
                    self.assertEqual(size, path.stat().st_size)
                    with self.assertRaises(FileExistsError):
                        mixed.prepare_mixed(self.model, self.calibration, path, hot=2, cpu=True, gpu=True)
                    result = mixed.Mixed(path, self.model)
                    try:
                        for layer, spans in enumerate(result.spans):
                            ids = [i for i, pos in enumerate(result.lookup[layer]) if pos >= 0]
                            for j, proj in enumerate(("gate_proj", "up_proj", "down_proj")):
                                original_planes = []
                                for key in ("weight", "scales", "biases"):
                                    info = self.fields[f"model.layers.{layer}.mlp.switch_mlp.{proj}.{key}"]
                                    raw = np.ndarray(info["shape"], dtype="<u4" if key == "weight" else "<u2",
                                                     buffer=self.payload, offset=info["data_offsets"][0])
                                    val = mx.array(raw[ids])
                                    original_planes.append(val if key == "weight" else val.view(mx.bfloat16))
                                values = mx.dequantize(*original_planes, bits=4, group_size=64)
                                expected = mx.quantize(values, bits=bits, group_size=64)
                                for k, plane in enumerate(expected):
                                    data, offset, n = spans[3 * j + k]
                                    self.assertEqual(data[offset:offset + 6 * n],
                                                     np.asarray(plane.view(mx.uint8)).tobytes())
                    finally:
                        result.close()
        self.assertEqual(self.shard.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
