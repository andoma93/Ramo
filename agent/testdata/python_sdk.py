"""Public SDK integration with ephemeral loopback peers owned by the Go test."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sdk"))
from ramo import CHUNK, Client, LeaseEnded, Terms


def main(agent, first_pin, second_pin):
    requested = Terms(mib=256, seconds=120)
    reduced = Terms(mib=128, seconds=120)
    verified = []
    offers = []

    with Client(agent=agent) as client:
        print("identity", client.fingerprint)
        client.select(["test"], browse=True)
        targets = {target.name: target for target in client.discover(seconds=0)}
        assert set(targets) == {"B", "C"}

        def verify(local, remote):
            assert local == client.fingerprint
            assert remote == (first_pin, second_pin)[len(verified)]
            verified.append(remote)
            return True

        def accept(original, offer):
            assert verified == [first_pin, second_pin]
            assert original == requested and offer == reduced
            offers.append(offer)
            return True

        grants = client.request_many(
            [targets["B"], targets["C"]], requested, verify=verify, accept=accept
        )
        assert verified == [first_pin, second_pin] and offers == [reduced]
        assert not grants.failures and grants.total_mib == client.total_mib == 384
        first, second = grants.leases
        assert first.terms == requested and second.terms == reduced

        size = 2 * CHUNK + 97
        payload = (bytes(range(251)) * (size // 251 + 1))[:size]
        with first.allocate(size) as b, second.allocate(size) as c:
            b.write(payload)
            c.write(payload[::-1])
            assert b.read() == payload and c.read() == payload[::-1]
            assert b.read(CHUNK - 13, 37) == payload[CHUNK - 13:CHUNK + 24]
            assert first.status()["used"] == second.status()["used"] == size
            print("revoke C")
            deadline = time.monotonic() + 10
            while client.total_mib != 256:
                if time.monotonic() >= deadline:
                    raise TimeoutError("The revoked lease remained available")
                time.sleep(0.02)
            assert grants.total_mib == 256 and client.refresh() == (first,)
            try:
                c.read()
            except LeaseEnded:
                pass
            else:
                raise AssertionError("A revoked block remained readable")
            assert b.read() == payload
        assert first.status()["used"] == 0
        grants.close()
        assert client.total_mib == 0
        print("survived B")


if __name__ == "__main__":
    main(*sys.argv[1:])
