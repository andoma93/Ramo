"""Guided, operator-verified Ramo 0.37.0 memory trial on a trusted local link."""

import argparse
import json
import random
import sys
import time
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

from ._pipe import ComputerUnavailable
from .client import CHUNK, MIB, Client, LeaseEnded, RamoError, Terms, Unavailable

TERMS = Terms(4, 180, "blocks")
SIZE = TERMS.mib * MIB
_BUDGET = ("totalMiB", "availableMiB", "reserveMiB", "lowMiB", "recommendedMiB", "maximumMiB")
_METRIC = ("selected", "samples", "rttMs", "p95Ms", "mibPerSec")


class TrialStopped(Exception):
    """Only operator-facing messages with no identities or endpoint details."""


def _confirm(question):
    if input(question + " [yes/no] ").strip().lower() != "yes":
        raise TrialStopped("Confirmation withheld.")


def _choose(items, describe):
    if not items:
        raise TrialStopped("No choices available. Check the trusted link or try --manual.")
    for number, item in enumerate(items, 1):
        label = "".join(c for c in describe(item) if c.isprintable())[:100]
        print(f"  {number}. {label}")
    choice = input("Choose a number: ").strip()
    if not choice.isdecimal() or not 1 <= int(choice) <= len(items):
        raise TrialStopped("Invalid selection.")
    return items[int(choice) - 1]


def _fingerprint(value):
    return " ".join(value[i:i + 4] for i in range(0, 64, 4))


def _measure(action):
    start = time.perf_counter_ns()
    result = action()
    return result, max(1, time.perf_counter_ns() - start)


class Trial:
    def __init__(self, client, args):
        self.client, self.args = client, args
        self.primary = None
        self.link = args.link
        self.report = dict(version="0.37.0", grantMiB=TERMS.mib, seconds=TERMS.seconds,
                           measurements=[], operatorConfirmed=[])

    def witness(self, key, question):
        _confirm(question)
        self.report["operatorConfirmed"].append(key)

    def target(self):
        if self.args.manual:
            address = input("Current numeric provider address: ").strip()
            port = int(input("Current provider port: ").strip())
            return self.client.manual(self.link, address, port)
        print("Select a provider. Display names are unverified.")
        return _choose(self.client.discover(3), lambda target: target.name)

    def request(self, stage):
        verified = False

        def verify(local, remote):
            nonlocal verified
            if stage == "survivor":
                if remote == self.primary:
                    raise TrialStopped("The second provider needs a distinct fingerprint.")
            elif self.primary is not None and remote != self.primary:
                raise TrialStopped("The main provider fingerprint changed.")
            print("Requester fingerprint\n" + _fingerprint(local))
            print("Provider fingerprint\n" + _fingerprint(remote))
            _confirm("Did you match all 64 provider characters against its own screen?")
            if self.primary is None:
                self.primary = remote
            verified = True
            print("Provider owner, compare the requester fingerprint with this terminal.")
            return True

        try:
            lease = self.client.request(self.target(), TERMS, verify=verify, link=self.link)
        except Unavailable as exc:
            # A busy peer, a missing route or a timeout is not a successful decline.
            if stage != "decline" or not verified or str(exc) != "The other peer declined or stopped sharing.":
                raise
            self.client.refresh()
            self.witness("pendingDeclined", "Did the owner see a fresh pending request and click Decline?")
            self.report["peerClosedFinalRequest"] = True
            return
        if lease.trusted:
            lease.close()
            raise TrialStopped("The provider already trusts this computer. Use a separate test pair without saved rules.")
        if stage == "decline":
            lease.close()
            raise TrialStopped("Unexpected grant after revocation. Check the saved permission on the provider.")
        return lease

    @contextmanager
    def checked(self, stage, source):
        instructions = {
            "once": "Main provider · compare fingerprints and choose Allow once.",
            "save": "Main provider · confirm the same limits and choose Allow until revoked.",
            "survivor": "Second provider · use a DIFFERENT computer and choose Allow once.",
            "restart": "Main provider · expect automatic approval. Do not approve manually.",
        }
        print("\n" + instructions[stage])
        with closing(self.request(stage)) as lease:
            question = {
                "once": "Did the owner verify your fingerprint and grant this request once?",
                "save": "Did the owner verify a new prompt and the saved permission for this link and terms?",
                "survivor": "Did the second owner verify your fingerprint and grant this request once?",
                "restart": "Does the provider show automatic approval with no manual grant?",
            }
            self.witness(stage, question[stage])
            block, allocation = _measure(lambda: lease.allocate(SIZE))
            with block:
                _, write = _measure(lambda: block.write(source))
                data, read = _measure(block.read)
                if data != source or lease.status()["used"] != SIZE:
                    raise TrialStopped("The returned bytes or provider allocation did not match.")
                profile = lease.hardware
                # Only allowlisted numeric values and fixed stage labels enter the report.
                metrics = [{k: row[k] for k in _METRIC} for row in lease.metrics]
                measurement = dict(stage=stage, verifiedBytes=SIZE, allocationMs=allocation / 1e6,
                                   writeMs=write / 1e6, readMs=read / 1e6,
                                   writeMiBPerSec=SIZE / MIB * 1e9 / write, readMiBPerSec=SIZE / MIB * 1e9 / read,
                                   providerRAMTierMiB=profile.get("totalMiB"), routes=metrics)
                self.report["measurements"].append(measurement)
                print("Verified 4 MiB. Allocation including setup %.1f ms. Write %.2f MiB/s. Read %.2f MiB/s."
                      % (measurement["allocationMs"], measurement["writeMiBPerSec"], measurement["readMiBPerSec"]))
                for row in metrics:
                    print("Route RTT %.2f ms median, %.2f ms p95. Combined %.2f MiB/s."
                          % (row["rttMs"], row["p95Ms"], row["mibPerSec"]))
                yield lease, block
            if stage != "restart":
                if lease.status()["used"] != 0:
                    raise TrialStopped("Provider did not confirm release.")
                measurement["released"] = True

    def interrupt(self, lease, block, source):
        print("Open the main provider's saved permission. Keep offering and leave the app running.")
        _confirm("Ready to choose Revoke access when TRANSFER ACTIVE appears?")
        start = time.monotonic()
        if lease.status()["remaining"] < 60 or block.read(0, CHUNK) != source[:CHUNK]:
            raise TrialStopped("Insufficient time or invalid first chunk. Revocation test incomplete.")
        print("TRANSFER ACTIVE · Main provider, choose Revoke access now.", flush=True)
        for count in range(1, 81):
            time.sleep(0.5)
            if time.monotonic() - start > 45:
                break
            offset = count * CHUNK % SIZE
            try:
                chunk = block.read(offset, CHUNK)
            except LeaseEnded:
                elapsed = time.monotonic() - start
                if elapsed >= 55 or lease in self.client.refresh():
                    raise TrialStopped("Loss of access was too close to expiry or remained unconfirmed.")
                try:
                    block.read(0, 1)
                except LeaseEnded:
                    self.report["interruption"] = dict(verifiedReadBytes=count * CHUNK,
                                                       secondsFromStart=round(elapsed, 3), staleReadRejected=True)
                    print("Lease ended during reads. The stale block refused another read.")
                    return
                raise TrialStopped("A stale block was still readable.")
            if chunk != source[offset:offset + CHUNK]:
                raise TrialStopped("Read verification failed during transfer.")
        raise TrialStopped("No interruption observed in the test window.")

    def run(self):
        budget = self.client.budget
        self.report["requesterBudgetMiB"] = {key: budget[key] for key in _BUDGET}
        print("Requester memory in MiB", json.dumps(self.report["requesterBudgetMiB"]))
        print("Check the provider's separate live budget on its own screen.")
        if self.link is None:
            print("Select one trusted requester interface.")
            links = [link for link in self.client.links if link.address]
            self.link = _choose(links, lambda link: f"{link.title} ({link.id})").id
        self.client.select([self.link], browse=not self.args.manual)
        source = random.Random(22).randbytes(SIZE)
        for stage in ("once", "save"):
            with self.checked(stage, source):
                pass
            time.sleep(3.1)  # The provider spaces incoming review requests.
        print("\nQuit and reopen the main provider app. Keep this requester running.")
        print("Check the saved rule, the restored link and Offer memory on the provider.")
        self.witness("providerRestarted", "Did the provider restore the same link, offering and the saved rule?")
        self.client.select([self.link], browse=not self.args.manual)  # Discard stale discovery entries.
        with ExitStack() as stack:
            if self.args.survivor:
                _, survivor = stack.enter_context(self.checked("survivor", source))
            with self.checked("restart", source) as (lease, block):
                self.interrupt(lease, block, source)
                if self.args.survivor:
                    if survivor.read() != source:
                        raise TrialStopped("The surviving provider returned different data.")
                    self.report["survivingReadVerifiedBytes"] = SIZE
                    print("The other provider still returned all 4 MiB.")
        self.witness("revoked", "Did the owner revoke access and confirm the rule disappeared without a save error?")
        print("\nMain provider · keep offering. Click Decline on the next request.")
        time.sleep(3.1)
        self.request("decline")
        return self.report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m ramo.peer_trial", description=__doc__)
    parser.add_argument("--agent", help="Path to a trusted Ramo 0.37.0 agent")
    parser.add_argument("--link", help="One trusted requester interface ID")
    parser.add_argument("--manual", action="store_true", help="Prompt for each endpoint instead of discovery")
    parser.add_argument("--persistent", action="store_true", default=True,
                        help="Use this computer's Ramo identity (required for the saved permission trial)")
    parser.add_argument("--survivor", action="store_true", help="Check a second independent provider after revocation")
    parser.add_argument("--report", type=Path, help="Create a new local JSON file after a completed trial")
    args = parser.parse_args(argv)
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("Use an interactive terminal. Keep fingerprint comparisons private.", file=sys.stderr)
        return 2
    try:
        if args.report and args.report.exists():
            raise TrialStopped("Choose a new report file.")
        print("SDK application data · 4 MiB for 180 seconds per grant · synthetic bytes only.")
        print("Use paired computers without saved permissions. The trial creates and revokes a limited rule.")
        print("If interrupted, remove that rule on the provider and check for saving errors.")
        if args.persistent:
            print("Keep Ramo open with SDK & benchmarks and Browse nearby enabled on your selected network.")
            _confirm("Use this computer's Ramo identity from the OS credential store for the trial?")
        _confirm("Are both owners ready to run the trial on a trusted private network?")
        # This guided exercise explicitly checks manual comparison and revocation.
        # Its survivor and restart checks must always see the current fingerprint.
        with Client(args.agent, persistent=args.persistent) as client:
            report = Trial(client, args).run()
        if args.report:
            with args.report.open("x", encoding="utf-8") as output:
                json.dump(report, output, allow_nan=False, indent=2)
                output.write("\n")
        print("Trial complete. Check the provider's permissions and restore your offering settings.")
        return 0
    except ComputerUnavailable as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except TrialStopped as exc:
        print(str(exc), file=sys.stderr)
    except (KeyboardInterrupt, EOFError):
        print("Trial interrupted.", file=sys.stderr)
    except (RamoError, OSError, ValueError):
        print("Trial incomplete. Check matching agents, the link, terms, approval and report destination.", file=sys.stderr)
    print("Remove only rules created during this trial. Leave existing trust unchanged.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
