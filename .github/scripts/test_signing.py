"""Packaging must stop before accessing a signing key on invalid inputs."""
import os
from pathlib import Path
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[2]


class Signing(unittest.TestCase):
    def shell(self, command, **settings):
        env = dict(PATH=os.environ["PATH"], **{"RAMO_" + k: v for k, v in settings.items()})
        return subprocess.run(["sh", "-ec", command], cwd=ROOT, env=env, text=True, capture_output=True)

    def test_development_build_cannot_publish(self):
        mode = self.shell('. macOS/signing.sh; configure_signing; echo "$signing_mode"')
        self.assertEqual((mode.returncode, mode.stdout), (0, "adhoc\n"))
        result = self.shell("sh macOS/appcast.sh")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Only notarized", result.stderr)

    def test_wrong_team_or_certificate_stops_before_signing(self):
        for name in ("Apple Distribution: Example (ABCDEFGHIJ)",
                     "Developer ID Installer: Example (ABCDEFGHIJ)",
                     "Developer ID Application: Example (0123456789)"):
            result = self.shell(". macOS/signing.sh; configure_signing", TEAM_ID="ABCDEFGHIJ",
                                DEVELOPER_ID=name, NOTARY_PROFILE="test")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Developer ID Application", result.stderr)

    def test_incomplete_or_conflicting_modes(self):
        for config in (dict(TEAM_ID="ABCDEFGHIJ"), dict(NOTARY_PROFILE="test", SIGN_ONLY="1"),
                       dict(NOTARY_PROFILE="test", TEAM_ID="short"), dict(SIGN_ONLY=""),
                       dict(SIGN_ONLY="yes")):
            result = self.shell(". macOS/signing.sh; configure_signing", **config)
            self.assertNotEqual(result.returncode, 0)

    def test_only_accepted_submissions_reach_stapling(self):
        script = """
        . macOS/signing.sh
        stage=$(mktemp -d)
        trap 'rm -f "$stage/notary-result.plist"; rmdir "$stage"' EXIT
        signing_mode=release
        xcrun() {
            if [ "$1" = notarytool ]; then
                echo "$RAMO_REPLY"
                return "$RAMO_EXIT"
            fi
            echo "$1 $2"
        }
        plutil() {
            case "$2" in
                id) echo test-request ;;
                status) cat "$stage/notary-result.plist" ;;
            esac
        }
        notarize submission.zip Example.app
        """
        for reply, code in (("Invalid", "0"), ("Accepted", "1"), ("", "0"), ("Accepted", "0")):
            result = self.shell(script, REPLY=reply, EXIT=code, NOTARY_PROFILE="test")
            success = reply == "Accepted" and code == "0"
            self.assertEqual(result.returncode == 0, success, result.stderr)
            for verb in ("staple", "validate"):
                self.assertEqual("stapler " + verb in result.stdout, success)
