"""Exercise the advisory capacity reading without opening sockets or real grants."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "sdk"), str(ROOT / "examples")]

import peer_capacity
from ramo import Client, ProtocolError, RamoError, Target, Unavailable


class CapacityTests(unittest.TestCase):
    def setUp(self):
        sender = patch.object(Client, "_send")
        self.send = sender.start()
        self.addCleanup(sender.stop)
        with patch("ramo.client.Pipe"), patch.object(Client, "refresh", self.refresh):
            self.client = Client(persistent=True, reconnect=True)
        self.addCleanup(self.client.close)
        self.target = Target("Peer", ("link",), self.client._scope, "A" * 32, compatible=True)
        self.data = dict(availableMiB=6187, reserveMiB=2048, maximumMiB=4139, limitMiB=4082, pressure=False)
        self.send.return_value = {"capacity": self.data}

    @staticmethod
    def refresh(client):
        client._screen = dict(fingerprint="C"*64, sdkComputer=True, supportsReconnect=True)
        client._selected = ("link",)

    def read(self, target=None):
        return self.client.capacity_snapshot(target or self.target, link="link", fingerprint="b" * 64)

    def test_exact_request_and_independent_quota(self):
        data = self.read()
        self.assertEqual(self.data, data)
        self.send.assert_called_once_with("capacitySnapshot", link="link", fingerprint="B"*64, peer="A"*32)
        self.assertEqual(self.client.total_mib, 0)
        self.assertEqual(peer_capacity.benchmark(data),
                         dict(limitShortfallMiB=14, memoryShortfallMiB=0, memoryCheckPassed=False))
        self.assertTrue(peer_capacity.benchmark(dict(data, limitMiB=4096))["memoryCheckPassed"])
        self.assertEqual(peer_capacity.benchmark(dict(data, availableMiB=6143))["memoryShortfallMiB"], 1)
        self.assertEqual(peer_capacity.benchmark(dict(data, availableMiB=4096, reserveMiB=1024))
                         ["memoryShortfallMiB"], 2048)
        self.data.update(pressure=True, maximumMiB=0, limitMiB=4096)
        self.assertFalse(peer_capacity.benchmark(self.read())["memoryCheckPassed"])

    def test_no_fallback_to_grants_or_unconfirmed_endpoints(self):
        for fields in (dict(_scope=object()), dict(compatible=False), dict(_peer=""), dict(links=("other",))):
            with self.assertRaises(ValueError):
                self.read(replace(self.target, **fields))
        with patch.object(self.client, "_reconnect", False), self.assertRaises(Unavailable):
            self.read()
        self.send.assert_not_called()
        self.send.return_value = {}
        with self.assertRaises(Unavailable):
            self.read()
        self.send.side_effect = RamoError("Unavailable")
        with self.assertRaises(RamoError):
            self.read()
        self.assertEqual([x.args[0] for x in self.send.call_args_list], ["capacitySnapshot"]*2)

    def test_do_not_return_unrecognized_or_inconsistent_fields(self):
        for item in (dict(pressure=0), dict(pressure=True), dict(availableMiB=True), dict(limitMiB=0),
                     dict(reserveMiB=-1), dict(maximumMiB=4095), dict(limitMiB=65537), dict(hostname="extra")):
            self.send.return_value = dict(capacity=self.data | item)
            with self.subTest(item=item), self.assertRaises(ProtocolError):
                self.read()
