"""Request 1 MiB for 60 seconds and verify 4 KiB of generated data."""

from ramo import Client, Terms


def compare(local, remote):
    print("Show your fingerprint to the other owner", local)
    print("Compare with the provider's screen", remote)
    return input("Verified all 64 characters? Type yes to proceed. ").strip() == "yes"


def main():
    with Client() as client:
        for link in client.links:
            print(link.id, link.title)
        link = input("Trusted link ID: ").strip()
        client.select([link])
        target = client.manual(link, input("Provider IP: ").strip(), int(input("Port: ")))
        lease = client.request(target, Terms(1, 60), verify=compare)
        try:
            data = bytes(range(256)) * 16
            with lease.allocate(len(data)) as block:
                block.write(data)
                if block.read() != data:
                    raise RuntimeError("Read-back mismatch")
                print("Verified", len(data), "bytes")
        finally:
            lease.close()


if __name__ == "__main__":
    main()
