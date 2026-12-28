"""Check the selected macOS IP interface without retaining network identifiers."""

import ipaddress
import re
import subprocess
import sys


def _command(*args):
    try:
        return subprocess.check_output(args, timeout=5, stderr=subprocess.DEVNULL, text=True)
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return ""


def classify(device, address, config, ports, tree):
    """Use OS device topology. Link rate, a bridge name or USB-C alone is ambiguous."""
    active = bool(re.search(r"^\s*status: active\s*$", config, re.M))
    addresses = re.findall(r"^\s*inet6?\s+([^%\s]+)", config, re.M)
    ip = address.split("%")[0] in addresses
    if ip:
        value = ipaddress.ip_address(address.split("%")[0])
        ip = not (value.is_loopback or value.is_unspecified or value.is_multicast)
    interfaces = {dev: port for port, dev in re.findall(r"^Hardware Port: (.+)\nDevice: (\S+)", ports, re.M)}
    port = interfaces.get(device, "")
    members = re.findall(r"^\s*member: (\S+)", config, re.M)
    transport = "unknown"
    if (port == "Thunderbolt Bridge" and members
            and all(interfaces.get(dev, "").startswith("Thunderbolt ") for dev in members)):
        transport = "thunderbolt"
    elif port == "Wi-Fi":
        transport = "wifi"
    elif re.search(r"<class AppleUSBNCMData,[^\n]*\n[^\n]*\+-o " + re.escape(device) + r"  <class ", tree):
        transport = "usb"
    return dict(transport=transport, active=active, ip=ip)


def inspect(client, lease, link):
    """Called on the SDK thread before upload and after release on the same grant."""
    current = [item for item in client.links if item.id == link]
    if (len(current) != 1 or client._selected != (link,) or lease.status()["route"] != link
            or not re.fullmatch(r"[a-zA-Z]+[0-9]+", link) or sys.platform != "darwin"):
        raise ValueError("Check the selected Mac network and the active route.")
    return classify(link, current[0].address, _command("/sbin/ifconfig", link),
                    _command("/usr/sbin/networksetup", "-listallhardwareports"),
                    _command("/usr/sbin/ioreg", "-p", "IOService", "-w0"))


def evidence(before, after, lease, link):
    """Require a selected probe on the same link as the live grant."""
    metrics = [m for m in lease.metrics if m["selected"]]
    selected = len(metrics) == 1 and metrics[0]["link"] == link
    verified = selected and before == after and before["ip"] and before["active"] and before["transport"] != "unknown"
    result = dict(before, selected=selected, verified=verified)
    if selected:
        result.update({k: metrics[0][k] for k in ("samples", "rttMs", "p95Ms", "mibPerSec")})
    return result
