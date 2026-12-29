"""Desktop cluster controls, without a display or network."""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import tkinter
except ImportError as exc:
    raise unittest.SkipTest("The desktop requires Python with Tk.") from exc

from groups import (ClusterPanel, borrowable, can_edit, capacity, enrolled, name_value,
                    node_label, save_command)


class ClusterControls(unittest.TestCase):
    def setUp(self):
        self.one, self.two = "ab" * 32, "cd" * 32
        self.group = dict(id="1" * 32, name="Office", members=[self.one])
        self.cluster = dict(activeID=self.group["id"], groups=[self.group], managed=True,
                            capacityMiB=0, risk="medium-high", nodeName="Studio", nodes=[
                                dict(fingerprint=self.one, name="Compute", online=False),
                                dict(fingerprint=self.two, name="Compute", online=True)])
        self.state = dict(cluster=self.cluster, browse=True, limit=1, persistent=True,
                          fingerprint="ef" * 32, known=[dict(fingerprint=k, blocked=False, access=dict(trusted=True))
                                                      for k in (self.one, self.two)])
        self.app = Mock(state=self.state, blocked="", awaiting="", access_error="", ended=False)
        self.panel = ClusterPanel.__new__(ClusterPanel)
        self.panel.app = self.app
        self.panel.amount = Mock()
        self.panel.amount.get.return_value = "70000"

    def test_capacity_preserves_zero_when_the_wire_limit_is_positive(self):
        self.assertEqual(capacity(self.state), 0)
        self.assertEqual(capacity(dict(limit=128)), 128)

    def test_offline_members_are_retained_and_labels_are_not_keys(self):
        members = [self.two, self.one]
        nodes = enrolled(self.state)
        self.assertNotEqual(node_label(self.one, nodes), node_label(self.two, nodes))
        expected = dict(op="saveCluster", clusterName="Office", clusterID=self.group["id"],
                        members=[self.one, self.two])
        self.assertEqual(save_command(self.state, self.group, "Office", members), expected)
        self.assertEqual(save_command(self.state, None, "Lab", members),
                         dict(expected, clusterID="", clusterName="Lab"))

    def test_name_and_membership_bounds(self):
        self.assertEqual(name_value("  Home laptop  "), "Home laptop")
        self.assertEqual(name_value("É" * 32), "É" * 32)
        for value in (" ", "AB\nCD", "\u202eRTL", "a" * 33, "x\ufffd"):
            with self.assertRaises(ValueError):
                name_value(value)
        for members in ([], [self.one] * 2, ["a" * 64], ["0" * 64] * 9):
            with self.assertRaises(ValueError):
                save_command(self.state, None, "Lab", members)
        with self.assertRaises(ValueError):
            save_command(self.state, dict(self.group, name="Stale"), "Lab", [self.one])

    def test_trust_is_required_on_save_and_borrow_even_after_render(self):
        self.cluster["activeID"] = ""
        for change in (dict(blocked=True), dict(access={}), dict(access=dict(trusted=False))):
            state = dict(self.state, known=[self.state["known"][0], dict(self.state["known"][1], **change)])
            self.assertNotIn(self.two, enrolled(state))
            self.assertFalse(borrowable(state))
            with self.assertRaises(ValueError):
                save_command(state, None, "Office", [self.two])

    def test_selection_restricts_requests_and_missing_groups_never_expand_scope(self):
        self.assertFalse(borrowable(self.state))
        self.cluster["activeID"] = "missing"
        self.assertFalse(borrowable(self.state))
        self.cluster["activeID"] = ""
        self.assertTrue(borrowable(self.state))
        for change in (dict(connecting=True), dict(browse=False), dict(outgoings=[dict(fingerprint=self.two)])):
            self.assertFalse(borrowable(dict(self.state, **change)))
        self.panel.request()
        self.app.send.assert_called_once_with(dict(op="borrowCluster", clusterID="", mib=70000))

    def test_only_confirmed_cluster_grants_run_once(self):
        self.cluster["activeID"] = ""
        self.panel.tested = set()
        session = dict(id="one", clusterBorrow=True, fingerprint=self.two, trusted=True, known=True,
                       route="demo", unlimited=True, state="active", workload="", result="")
        self.state.update(links=[dict(id="demo", enabled=True)])
        for change in (dict(clusterBorrow=None), dict(clusterBorrow=False), dict(trusted=False),
                       dict(known=False), dict(state="testing"), dict(state="waiting"),
                       dict(workload="moe"), dict(result="complete"), dict(route="other"),
                       dict(unlimited=False), dict(fingerprint="ab90" * 16)):
            self.state["outgoings"] = [dict(session, **change)]
            self.panel.test_loans()
        self.state["outgoings"] = [session, dict(session, id="two", state="waiting")]
        self.panel.test_loans()
        self.state["outgoings"] = [session]
        self.app.blocked = "Locked"
        self.panel.test_loans()
        self.app.send.assert_not_called()
        self.app.blocked = ""
        self.panel.test_loans()
        self.panel.test_loans()
        self.app.send.assert_called_once_with(dict(op="test", id="one"))

    def test_guard_and_stale_dialog_never_send(self):
        self.assertTrue(can_edit(self.app))
        for flag in ("ended", "awaiting", "blocked", "access_error"):
            setattr(self.app, flag, True)
            self.assertFalse(can_edit(self.app))
            self.panel.rename_node()
            self.panel.remove()
            with self.assertRaises(ValueError):
                self.panel.request()
            setattr(self.app, flag, False)
        self.app.send.assert_not_called()

        def change(*_, **kwargs):
            self.cluster["activeID"] = ""
            return True

        with patch("groups.messagebox.askyesno", side_effect=change), self.assertRaises(ValueError):
            self.panel.remove()
        self.app.send.assert_not_called()

    def test_rename_rechecks_owner_after_modal(self):
        with patch("groups.simpledialog.askstring", return_value="Lab node"):
            self.panel.rename_node()
        self.app.send.assert_called_once_with(dict(op="setNodeName", nodeName="Lab node"))
        self.app.send.reset_mock()

        def change(*_, **kwargs):
            self.state["fingerprint"] = "12" * 32
            return "Renamed"

        with patch("groups.simpledialog.askstring", side_effect=change), self.assertRaises(ValueError):
            self.panel.rename_node()
        self.app.send.assert_not_called()
