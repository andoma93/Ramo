import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from radeon import DEEPSEEK, RadeonCard, action, summary
except ImportError as exc:
    raise unittest.SkipTest("The desktop requires Python with Tk.") from exc


class RadeonTest(unittest.TestCase):
    def setUp(self):
        self.entry = dict(id=DEEPSEEK, state="idle", enabled=False)
        self.state = dict(clusterModels=[self.entry], persistent=True, fingerprint="a"*64, vulkan="ready")
        self.card = RadeonCard.__new__(RadeonCard)
        self.card.app = Mock(state=self.state)

    def test_enable_requires_both_explicit_permissions(self):
        with patch("radeon.messagebox.askyesno", return_value=False):
            self.card.run("enableAndPrepare")
        self.card.app.send.assert_not_called()
        with patch("radeon.messagebox.askyesno", return_value=True):
            self.card.run("enableAndPrepare")
        self.card.app.send.assert_called_once_with(dict(
            op="enableAndPrepare", catalogID=DEEPSEEK, fingerprint="a"*64, gpu=True, modelEnabled=True))

    def test_requires_saved_identity_and_positive_probe(self):
        for change in (dict(persistent=False), dict(vulkan="checking"), dict(vulkan="unavailable"),
                       dict(clusterModels=[])):
            self.assertIsNone(action(dict(self.state, **change), "enableAndPrepare"))
        def expired(*args, **kwargs):
            self.state["fingerprint"] = "b"*64
            return True
        with patch("radeon.messagebox.askyesno", side_effect=expired):
            self.card.run("enableAndPrepare")
        self.card.app.send.assert_not_called()

    def test_disable_stays_available_after_driver_failure(self):
        self.entry.update(enabled=True, state="preparing")
        self.state.update(vulkan="unavailable")
        self.assertIsNotNone(action(self.state, "cancelClusterModel"))
        self.assertFalse(action(self.state, "setClusterModel")["modelEnabled"])
        self.assertIsNone(action(self.state, "removeClusterModel"))
        self.assertIsNone(action(self.state, "prepareClusterModel"))

    def test_setup_next_action(self):
        self.entry.update(enabled=True, state="ready")
        self.assertIn("2048", summary(self.state, self.entry))
        self.assertIn("trusted network", summary(dict(self.state, limit=2048), self.entry))
        self.assertIn("trusted", summary(dict(self.state, limit=2048, offer=True), self.entry))
