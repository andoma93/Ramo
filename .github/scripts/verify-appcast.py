"""Verify the checked-in Sparkle feed on Linux without downloading the app."""

import base64
from pathlib import Path
import plistlib
import re
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET


info = plistlib.loads(Path("macOS/Info.plist").read_bytes())
key = base64.b64decode(info["SUPublicEDKey"], validate=True)
feed = Path("updates/appcast.xml").read_bytes()
body, separator, trailer = feed.rpartition(b"<!-- sparkle-signatures:\n")
match = re.fullmatch(rb"edSignature: (\S+)\nlength: (\d+)\n-->\n?", trailer)
if not separator or not match or int(match[2]) != len(body) or len(key) != 32:
    raise SystemExit("Invalid Sparkle signature envelope or public key.")

with TemporaryDirectory() as tmp:
    directory = Path(tmp)
    # RFC 8410 SubjectPublicKeyInfo header for a raw Ed25519 public key.
    (directory / "key.der").write_bytes(bytes.fromhex("302a300506032b6570032100") + key)
    (directory / "signature").write_bytes(base64.b64decode(match[1], validate=True))
    (directory / "feed").write_bytes(body)
    subprocess.run(["openssl", "pkeyutl", "-verify", "-rawin", "-pubin", "-keyform", "DER",
                    "-inkey", "key.der", "-sigfile", "signature", "-in", "feed"],
                   cwd=directory, check=True)

ns = {"s": "http://www.andymatuschak.org/xml-namespaces/sparkle"}
channel = ET.fromstring(body).find("channel")
if channel is None or channel.findtext("s:bundleIdentifier", namespaces=ns) != info["CFBundleIdentifier"]:
    raise SystemExit("The signed feed targets a different application.")
for field, key in (("version", "CFBundleVersion"), ("shortVersionString", "CFBundleShortVersionString")):
    if channel.findtext(f"item/s:{field}", namespaces=ns) != info[key]:
        raise SystemExit(f"The signed feed does not match {key}.")
print("Verified the signed feed and application version.")
