"""Portable checks of recent expert read hints. No model or system I/O."""

from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch
import weakref

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import _read_ahead as ahead


class RecentReadsTests(unittest.TestCase):
    def test_suppress_hints_only_and_preserve_order(self):
        tracker = ahead.RecentReads(3)
        fresh = {5: 7, 2: 8, 4: 9}
        self.assertIs(tracker.select(0, fresh)[0], fresh)
        # Even the oldest covered row is recent at the start of this batch.
        second = {6: 0, 5: 1, 0: 2, 4: 3}
        advised, recent = tracker.select(0, second)
        self.assertEqual(list(advised.items()), [(6, 0), (0, 2)])
        self.assertEqual(recent, 2)
        self.assertEqual(list(second.items()), [(6, 0), (5, 1), (0, 2), (4, 3)])
        self.assertEqual(tracker.select(0, {6: 8, 5: 9, 0: 4, 4: 5}), ({6: 8}, 3))

    def test_backoff_expires_by_loaded_rows_including_repeats(self):
        tracker = ahead.RecentReads(3)
        tracker.select(0, {1: 0, 2: 1})
        self.assertEqual(tracker.select(0, {1: 7}), ({}, 1))
        self.assertEqual(tracker.select(0, {}), ({}, 0))
        tracker.select(1, {7: 2, 8: 3})
        # The second load of row one survives expiry of its first load.
        self.assertEqual(tracker.select(0, {1: 4, 2: 5}), ({2: 5}, 1))
        tracker.select(1, {6: 8, 7: 9})
        self.assertEqual(tracker.select(0, {1: 8}), ({1: 8}, 0))

    def test_separate_layers_and_workers_and_clear_after_read_failure(self):
        tracker = ahead.RecentReads(4)
        one = {3: 0}
        self.assertEqual(tracker.select(7, one), (one, 0))
        self.assertEqual(tracker.select(8, one), (one, 0))
        self.assertEqual(tracker.select(7, one), ({}, 1))
        self.assertEqual(ahead.RecentReads(4).select(7, one), (one, 0))
        tracker.clear()
        self.assertEqual(tracker.select(7, one), (one, 0))
        self.assertEqual(tracker.select(8, one), (one, 0))

    def test_zero_window_tracks_reuse_but_never_skips(self):
        normal = ahead.RecentReads(0)
        longer = ahead.RecentReads(0, history=4096)
        probe = {1: 0}
        for tracker in (normal, longer):
            tracker.select(0, probe)
            for layer in range(1, 17):
                tracker.select(layer, {i: i for i in range(128)})
        self.assertEqual(normal.select(0, probe), (probe, 0))
        advised, recent = longer.select(0, probe)
        self.assertIs(advised, probe)
        self.assertEqual(recent, 1)
        self.assertEqual(normal.select(0, probe), (probe, 1))

    def test_no_slot_references_and_bounded_history(self):
        tracker = ahead.RecentReads(2)
        slot = Mock()
        ref = weakref.ref(slot)
        tracker.select(1, {3: slot})
        del slot
        self.assertIsNone(ref())
        for layer in range(50):
            tracker.select(layer, {i: i for i in range(8)})
        self.assertEqual(len(tracker._rows), 2)
        self.assertEqual(len(tracker._counts), 2)

    def test_advice_failure_leaves_demand_rows_available(self):
        tracker = ahead.RecentReads(4)
        tracker.select(0, {3: 8})
        fresh = {3: 0, 2: 1}
        selected, _ = tracker.select(0, fresh)
        reader = ahead.ReadAhead()
        self.addCleanup(reader.close)
        reader.enabled = True
        source = b"abcde"
        reader.files[id(source)] = Mock()
        with patch.object(ahead, "fcntl", Mock(fcntl=Mock(side_effect=OSError))):
            reader.submit([(source, 0, 1)], selected)
        self.assertFalse(reader.enabled)
        self.assertEqual(reader.submissions, 0)
        self.assertEqual([source[i] for i in fresh], [ord("d"), ord("c")])

    def test_bounded_integer_options(self):
        for invalid in (False, True, 1.0, -1, ahead.MAX_RECENT_ROWS + 1):
            with self.assertRaises(ValueError):
                ahead.RecentReads(invalid)
            with self.assertRaises(ValueError):
                ahead.RecentReads(0, history=invalid)
        with self.assertRaises(ValueError):
            ahead.RecentReads(0, history=0)


if __name__ == "__main__":
    unittest.main()
