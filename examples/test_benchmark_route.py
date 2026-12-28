"""Network classification uses the active device and its OS topology."""

from types import SimpleNamespace
import unittest

import benchmark_route as route


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.addr = "192.0.2.1"
        self.config = "inet 192.0.2.1 netmask 0xffffff00\nstatus: active\n"
        self.ports = "Hardware Port: Thunderbolt Bridge\nDevice: bridge7\nHardware Port: Thunderbolt 2\nDevice: en4\n"

    def test_require_physical_members_not_just_bridge_name(self):
        def probe(config, ports):
            return route.classify("bridge7", self.addr, config, ports, "")
        self.assertEqual(probe(self.config, self.ports)["transport"], "unknown")
        full = self.config + "member: en4 flags\n"
        self.assertEqual(probe(full, self.ports), dict(ip=True, active=True, transport="thunderbolt"))
        self.assertEqual(probe(full + "member: en9 flags\n", self.ports)["transport"], "unknown")
        self.assertFalse(probe(full.replace("active", "inactive"), self.ports)["active"])
        self.assertFalse(probe(full.replace(self.addr, "192.0.2.10"), self.ports)["ip"])

    def test_usb_driver_and_same_live_route(self):
        tree = "+-o AppleUSBNCMData  <class AppleUSBNCMData, active>\n   +-o en7  <class IOEthernetInterface, active>"
        config = route.classify("en7", self.addr, self.config, self.ports, tree)
        self.assertEqual(config["transport"], "usb")
        self.assertEqual(route.classify("en8", self.addr, self.config, self.ports, tree)["transport"], "unknown")
        lease = SimpleNamespace(metrics=[dict(link="en7", samples=21, selected=True, rttMs=1, p95Ms=2, mibPerSec=25)])
        proof = route.evidence(config, config, lease, "en7")
        self.assertTrue(proof["verified"])
        self.assertNotIn("en7", str(proof))
        self.assertFalse(route.evidence(config, config, lease, "en8")["verified"])
        self.assertFalse(route.evidence(config, dict(config, active=False), lease, "en7")["verified"])


if __name__ == "__main__":
    unittest.main()
