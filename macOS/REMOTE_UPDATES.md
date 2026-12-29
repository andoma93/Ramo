# Update Ramo from a trusted Mac

Install **Ramo 0.31.0 or later on both Macs** before the first request. Use **Check for Updates…** locally for that first upgrade. Keep both apps open and select the same network. The **requester** sends a peer-to-peer request. The **provider** checks its own signed Sparkle feed on GitHub and needs internet access to download an update.

## Set up the two Macs

1. [Pair the Macs](../sdk/README.md#use-one-computer-identity) and compare both full fingerprints in **Fingerprint & devices**. On the provider, verify that the requester appears as a **Trusted computer**. **Allow once** and limited access do not qualify. Review the scope before choosing **Trust…** because trust also covers other supported workloads.
2. On the provider, select the trusted network under **Settings → Networks**. Open **Ramo → Settings… → Trusted computers** and enable **Allow signed updates and relaunch**. This switch is off by default. It persists across launches and applies to all trusted computers on enabled networks.
3. On the requester, select the same network and enable **Settings → Fingerprint & devices → SDK & benchmarks**. Programs running under your account can then use the paired computer identity. On 0.38 and later, [discovery and sharing](../RESOURCES.md#saved-network-settings) run together on selected networks.

Update requests work independently of memory grants, diagnostics and cluster models. To stop remote update requests for everyone, turn off the provider switch. To remove one computer's broader access, choose **Revoke trust** in **Fingerprint & devices**.

## Send one request

Use Python 3.10 or later and the matching source checkout on the requester. Set these environment variables locally. Keep fingerprints and paths out of shared logs.

| Variable | Value |
| --- | --- |
| `RAMO_AGENT` | Full path to `Ramo.app/Contents/MacOS/ramo-agent` on the requester |
| `LINK` | Selected interface ID from `client.links` or the SDK's `--persistent info` output |
| `REQUESTER_FP` | Verified requester fingerprint, all 64 hexadecimal characters |
| `PEER_FP` | Verified provider fingerprint, all 64 hexadecimal characters |

Run the [example](../examples/peer_update.py) from the repository root with exactly one compatible provider visible on that link.

```sh
python3 -I -B examples/peer_update.py --update-and-relaunch
```

In Python, open `Client(agent=agent, persistent=True, reconnect=True)`, verify `client.fingerprint` against the requester's fingerprint, call `client.select([link], browse=True)` and choose a fresh target from `client.discover(3)`. Then call `client.request_update(target, link=link, fingerprint=provider_pin)` using the provider's verified fingerprint without spaces. The SDK returns a string. The example prints it as `updateStatus` in JSON.

| Status | Meaning | CLI exit |
| --- | --- | --- |
| `accepted` | The provider queued one update check. Installation and relaunch remain unconfirmed. | 0 |
| `busy` | No request queued. Let current work or an existing update finish. | 1 |
| `cooldown` | No request queued. Wait at least one minute from the last accepted request. | 1 |

A missing confirmation leaves the outcome unknown. Check the provider before retrying. The command never retries, switches networks, uses a manual address or requests a grant.

## Verify the result

The provider selects the latest eligible signed release. The requester cannot supply a URL, executable, version or shell command. The request leaves automatic update preferences unchanged. Only Ramo relaunches, and only when an eligible update is available. macOS may still require local authorization.

Keep the provider idle through installation. Pending or active sessions, connected SDK clients and model preparation can block the update. A running paired benchmark is an active session. From 0.32.0, stopping the job frees the session and leaves computer trust intact. The provider rechecks trust, permission, the offering link and activity before committing to relaunch.

After relaunch, refresh **Nearby** or run `client.discover(3)` again. Discard the old target. The new `target.app_version` is an unverified discovery hint. Confirm the installed version in **About Ramo** on the provider before relying on it.
