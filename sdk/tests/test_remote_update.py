"""Check trusted OTA requests with an in-memory SDK transport."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "sdk"), str(ROOT / "examples")]

import peer_update
from ramo import Client, ProtocolError, RamoError, Unavailable


class RemoteUpdateTests(unittest.TestCase):
    def setUp(self):
        pipe = patch("ramo.client.Pipe")
        self.pipe = pipe.start()
        self.addCleanup(pipe.stop)
        self.exchange = self.pipe.return_value.exchange
        self.exchange.side_effect = self.reply
        self.answer = {"updateStatus": "accepted"}
        self.peer = dict(id="A" * 32, name="Private peer", links=["link"], available=True, compatible=True)
        self.peers = [self.peer]
        self.env = dict(LINK="link", PEER_FP="b" * 32 + " " + "b" * 32,
                        REQUESTER_FP="c" * 64, RAMO_AGENT="private-agent")

    def reply(self, command):
        screen = dict(fingerprint="C" * 64, sdkComputer=True, supportsReconnect=True, callerPersistent=True,
                      persistent=False, offer=False, incoming=None, known=[], outgoings=[], browse=True,
                      links=[dict(id="link", title="Private link", address="private-address", enabled=True)],
                      peers=self.peers)
        result = dict(seq=command["seq"], screen=screen)
        if command["op"] == "requestUpdate":
            result.update(self.answer)
        return result

    def connect(self):
        self.client = Client(persistent=True, reconnect=True)
        self.addCleanup(self.client.close)
        self.client.select(["link"], browse=True)
        self.target, = self.client.discover(0)
        self.exchange.reset_mock()

    def request(self, target=None, link="link", pin="b" * 64):
        return self.client.request_update(target or self.target, link=link, fingerprint=pin)

    def test_exact_command_and_status_only(self):
        self.connect()
        for status in ("accepted", "busy", "cooldown"):
            self.answer = dict(updateStatus=status, extra="private")
            self.assertEqual(self.request(), status)
            self.exchange.assert_called_once_with(dict(op="requestUpdate", seq=self.client._seq,
                                                       peer="A" * 32, link="link", fingerprint="B" * 64))
            self.exchange.reset_mock()

    def test_reject_unverified_or_manual_targets_before_sending(self):
        self.connect()
        for fields in (dict(_scope=object()), dict(compatible=False), dict(_peer=""),
                       dict(links=("other",)), dict(_address="manual"), dict(_port=1)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.request(replace(self.target, **fields))
        with self.assertRaises(ValueError):
            self.request(link="other")
        with self.assertRaises(ValueError):
            self.request(pin="c" * 64)
        with self.assertRaises(ProtocolError):
            self.request(pin="bad")
        for field in ("_persistent", "_reconnect", "_requesting"):
            with patch.object(self.client, field, field == "_requesting"), self.assertRaises(Unavailable):
                self.request()
        self.exchange.assert_not_called()

    def test_no_retry_or_fallback_on_missing_denied_or_malformed_status(self):
        self.connect()
        for response, error in (({}, Unavailable), ({"error": "denied"}, RamoError),
                                ({"updateStatus": "installed"}, ProtocolError),
                                ({"updateStatus": ["accepted"]}, ProtocolError)):
            self.answer = response
            with self.subTest(response=response), self.assertRaises(error):
                self.request()
        self.assertEqual([call.args[0]["op"] for call in self.exchange.call_args_list], ["requestUpdate"] * 4)

    def run_cli(self, *args):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err), patch("ramo.client.time.sleep"):
            code = peer_update.main(list(args), self.env)
        return code, out.getvalue(), err.getvalue()

    def test_cli_requires_exact_explicit_action(self):
        for args in ((), ("--update",), ("--update-and-relaunch", "private-argument")):
            code, out, err = self.run_cli(*args)
            self.assertEqual((code, out), (2, ""))
            self.assertNotIn("private-argument", err)
        self.pipe.assert_not_called()

    def test_cli_refuses_wrong_requester_or_ambiguous_network(self):
        with patch.dict(self.env, REQUESTER_FP="d" * 64):
            self.assertEqual(self.run_cli("--update-and-relaunch")[0], 1)
        for self.peers in ([], [self.peer, self.peer], [dict(self.peer, links=["other"])]):
            self.assertEqual(self.run_cli("--update-and-relaunch")[0], 1)
        self.assertNotIn("requestUpdate", [call.args[0]["op"] for call in self.exchange.call_args_list])

    def test_cli_only_prints_status_and_redacts_errors(self):
        for status in ("accepted", "busy", "cooldown"):
            self.answer = dict(updateStatus=status)
            code, out, err = self.run_cli("--update-and-relaunch")
            self.assertEqual((code, json.loads(out), err), (0 if status == "accepted" else 1, self.answer, ""))
            self.pipe.assert_called_with("private-agent", persistent=True)
            self.assertEqual(self.exchange.call_args.args[0]["fingerprint"], "B" * 64)
        self.answer = dict(error="private-address")
        code, out, err = self.run_cli("--update-and-relaunch")
        self.assertEqual((code, out), (1, ""))
        self.assertNotIn("private", err)
