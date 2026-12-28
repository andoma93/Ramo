"""Read one trusted provider's opted-in memory diagnostics without requesting a grant."""

import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sdk"))
from ramo import Client, RamoError

BUDGET = 4096


def benchmark(snapshot):
    """Report separate blockers. A positive estimate is never a reservation."""
    reserve = max(2048, snapshot["reserveMiB"])
    short_limit = max(0, BUDGET - snapshot["limitMiB"])
    short_memory = max(0, BUDGET + reserve - snapshot["availableMiB"])
    return dict(limitShortfallMiB=short_limit, memoryShortfallMiB=short_memory,
                memoryCheckPassed=not (short_limit or short_memory or snapshot["pressure"]))


def read(env):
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
        data = client.capacity_snapshot(peers[0], link=link, fingerprint=provider)
    return dict(capacity=data, qwenBenchmark=benchmark(data))


if __name__ == "__main__":
    try:
        print(json.dumps(read(os.environ), sort_keys=True))
    except (KeyError, OSError, RamoError, ValueError):
        sys.exit("No reading. Check the link, paired identities, Ramo versions, SDK and memory diagnostics.")
