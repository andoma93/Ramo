"""Ask one trusted provider to update Ramo. An accepted request is only queued."""

import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sdk"))
from ramo import Client, RamoError


def main(argv, env):
    if argv != ["--update-and-relaunch"]:
        print("Usage: python3 examples/peer_update.py --update-and-relaunch", file=sys.stderr)
        return 2
    try:
        link = env["LINK"]
        provider = "".join(env["PEER_FP"].split()).upper()
        requester = "".join(env["REQUESTER_FP"].split()).upper()
        with Client(agent=env["RAMO_AGENT"], persistent=True, reconnect=True) as client:
            if client.fingerprint.upper() != requester:
                raise ValueError("Check the local computer identity.")
            client.select([link], browse=True)
            peers = client.discover(3)
            if len(peers) != 1 or peers[0].links != (link,):
                raise ValueError("Select one compatible provider on the chosen network.")
            status = client.request_update(peers[0], link=link, fingerprint=provider)
    except (KeyError, OSError, RamoError, ValueError):
        print("No confirmation. Check the link, paired identities, SDK and update permission.", file=sys.stderr)
        return 1
    print(json.dumps({"updateStatus": status}))
    return 0 if status == "accepted" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], os.environ))
