"""Offline checks for bounded native reads. Run in the installed MLX environment."""

import importlib.util
import sys
import unittest
from pathlib import Path


if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class NativeReadsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not importlib.util.find_spec("ramo") or not importlib.util.find_spec("ramo._ramo_native"):
            raise unittest.SkipTest("Build the installed SDK's optional C++ extension first.")
        import mlx.core as mx
        import numpy as np
        from ramo import _native

        cls.native = _native._load()
        cls.tables, cls.tensors = [], []
        for field in range(9):
            outputs, inputs = (768, 2048) if field < 6 else (2048, 768)
            dtype = mx.bfloat16 if field % 3 else mx.uint32
            columns = inputs // (64 if field % 3 else 8)
            table = np.zeros((6, outputs * columns * dtype.size), np.uint8)
            cls.tables.append(table)
            cls.tensors.append(mx.from_dlpack(table).view(dtype).reshape(6, outputs, columns))
        mx.eval(cls.tensors)

    def bank(self, packed):
        # Include a nonzero offset in both layouts and a different sentinel for
        # each field of each expert. The sixth destination is never selected.
        prefix = b"fixture"

        def data(field, expert):
            return bytes([field * 10 + expert]) * self.tables[field].shape[1]

        if packed:
            stride = sum(t.shape[1] for t in self.tables)
            blob = b"".join(data(field, expert) for expert in range(5) for field in range(9))
            source = (prefix + blob, len(prefix), stride)
        else:
            source = [(prefix + b"".join(data(field, expert) for expert in range(5)),
                       len(prefix), table.shape[1]) for field, table in enumerate(self.tables)]
        return self.native.Bank(source, self.tables, self.tensors, 5)

    def check_reads(self, **options):
        for packed in (False, True):
            bank = self.bank(packed)
            for readers in (1, 2, 4):
                for measure in (False, True):
                    for fresh in ({}, {4: 2}, {4: 2, 2: 3, 0: 4, 3: 0, 1: 1}):
                        with self.subTest(packed=packed, readers=readers, measure=measure, fresh=fresh, **options):
                            for table in self.tables:
                                table.fill(255)
                            result = bank.read(fresh, readers=readers, measure=measure, **options)
                            if measure:
                                self.assertIsInstance(result, list)
                                self.assertEqual(len(result), len(fresh))
                                self.assertTrue(all(type(ns) is int and ns > 0 for ns in result))
                            else:
                                self.assertIsNone(result)
                            expected = {slot: expert for expert, slot in fresh.items()}
                            for field, table in enumerate(self.tables):
                                for slot, row in enumerate(table):
                                    value = field * 10 + expected[slot] if slot in expected else 255
                                    self.assertTrue((row == value).all())

    def test_bounded_reads_complete_before_returning(self):
        self.check_reads()

    def test_parallel_projections_still_return_one_timing_per_expert(self):
        # Include the single-reader and multi-row fallbacks as well as both
        # projection widths. Every selected slot must contain all nine fields.
        self.check_reads(projections=True)

    def test_rejects_bad_options_and_assignments_before_copy(self):
        for packed in (False, True):
            bank = self.bank(packed)
            for table in self.tables:
                table.fill(255)
            for readers in (True, False, 0, -1, 3, 5, 2.0, "4", None):
                with self.assertRaises((ValueError, TypeError, OverflowError)):
                    bank.read({0: 0}, readers, False)
            for flag in (0, 1, "yes", None):
                with self.assertRaises((ValueError, TypeError)):
                    bank.read({0: 0}, 4, flag)
                with self.assertRaises((ValueError, TypeError)):
                    bank.read({0: 0}, 4, False, flag)
            for invalid in ({1: 2, 0: 2}, {1: 2, 5: 1}, {1: 2, 0: 6}, {1: 2, 0: False}):
                with self.assertRaises(ValueError):
                    bank.read(invalid, 4, True)
            for table in self.tables:
                self.assertTrue((table == 255).all())


if __name__ == "__main__":
    unittest.main()
