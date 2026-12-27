"""Offline Tk smoke test included in the packaged application."""

import sys
from tkinter import ttk

from engine import binaries


def run(root, desktop):
    class Stub:
        def __init__(self):
            self.commands = []

        def send(self, command):
            self.commands.append(command)

        def check(self, grant_mib=0):
            return ""

    def check(value):
        if not value:
            raise RuntimeError("Desktop smoke test failed")

    def widgets(parent):
        for child in parent.winfo_children():
            yield child
            yield from widgets(child)

    def approve(page, label):
        next(w for w in widgets(page) if isinstance(w, ttk.Checkbutton)).invoke()
        next(w for w in widgets(page) if isinstance(w, ttk.Button) and w.cget("text") == label).invoke()

    if getattr(sys, "frozen", False):
        check(all(path.is_file() for path in binaries()))
    stub = Stub()
    app = desktop(root, stub, stub)
    state = dict(
        alias="Ramo Demo", fingerprint="12AB" * 16, persistent=False,
        browse=False, offer=False, limit=1024, notice="",
        hardware=dict(os="linux", arch="amd64", threads=8, totalMiB=8192,
                      availableMiB=2048, cpu="Demo CPU", gpu="Demo GPU"),
        links=[dict(id="demo", title="Demo", enabled=False, address="192.0.2.1", port=0)],
        peers=[], known=[], incoming=None, outgoing=None,
    )
    app.render(state)
    root.update_idletasks()
    check(not stub.commands)
    check("8 GiB" in app.hardware.cget("text"))
    app.show_diagnostics()
    diagnostics = app.diagnostics
    check("Demo CPU" in diagnostics.labels.cget("text") and "Demo GPU" in diagnostics.labels.cget("text"))
    check("2 GiB" in diagnostics.local.cget("text"))
    check(not diagnostics.routes.get_children())
    app.links.selection_set("demo")
    app.toggle()
    app.browse.set(True)
    app.offer.set(True)
    app.configure()
    check(stub.commands[-1] == dict(op="configure", browse=True, offer=True, limit=1024, links=["demo"]))
    session = dict(
        id="one", state="verify", fingerprint="34CD" * 16, known=False, mib=16,
        seconds=60, remaining=40, used=0, progress=0, route="demo", reason="", result="",
    )
    state["links"] = [dict(state["links"][0], enabled=True, port=1234)]
    state.update(browse=True, offer=True, peers=[
        dict(id="peer", name="Ramo Sample", links=["demo"], compatible=True, available=True)
    ])
    app.render(state)
    app.peers.selection_set("peer")
    app.request(False)
    check(stub.commands[-1]["op"] == "request")
    app.route.current(1)
    app.address.set("192.0.2.2")
    app.port.set("1234")
    app.request(True)
    check(stub.commands[-1]["op"] == "manual")
    app.alert_id = "two"  # Exercise the pending view without sending a real notification.
    state["incoming"] = dict(session, id="two", state="pending")
    state["known"] = [dict(fingerprint="AE01" * 16, blocked=True)]
    for phase in ("verify", "waiting", "offer", "active", "testing"):
        state["outgoing"] = dict(session, state=phase)
        app.render(state)
        root.update_idletasks()
        check(app.tabs.tab(1, "text") == "Pending (1)")
        if phase == "verify":
            check(len(stub.commands) == 3)
            check(any("Approval shares" in w.cget("text") for w in widgets(app.pages[1])
                      if isinstance(w, ttk.Label)))
            approve(app.pages[2], "Confirm and request")
            check(stub.commands[-1] == dict(op="confirm", id="one"))
            approve(app.pages[1], "Allow once")
            check(stub.commands[-1] == dict(op="allow", id="two", mib=16, seconds=60))
    check(len(stub.commands) == 5)
    compute = dict(session, id="three", state="verify", workload="moe", adaptive=True)
    state["outgoings"] = [dict(session, state="active"), compute]
    app.render(state)
    check(app.selection.current() == 1 and "16 MiB" in app.tabs.tab(2, "text"))
    for widget in widgets(app.pages[2]):
        if isinstance(widget, ttk.Checkbutton):
            widget.invoke()
    next(w for w in widgets(app.pages[2]) if isinstance(w, ttk.Button) and
         w.cget("text") == "Confirm and request").invoke()
    check(stub.commands[-1] == dict(op="confirm", id="three", workload="moe",
                                    model=True, cpu=True, adaptive=True))
    state["outgoings"][1] = dict(compute, state="active")
    app.render(state)
    check("unavailable" in diagnostics.remote.cget("text"))
    # Peer hardware can arrive in a later snapshot without a state transition.
    state["outgoings"][1].update(
        hardware=dict(os="darwin", arch="arm64", threads=10, totalMiB=16384),
        metrics=[
            dict(link="demo", rttMs=0.5, p95Ms=1.5, mibPerSec=300, samples=21, selected=True),
            dict(link="other", rttMs=2.3, p95Ms=4.5, mibPerSec=120, samples=3, selected=False),
        ],
        reason="Lower latency · 0.50 ms median RTT · 1.50 ms p95 · 21 samples",
        result="speed · 6 local, 2 on provider · 0.80 ms setup · 1.50 ms batch",
    )
    app.render(state)
    root.update_idletasks()
    check("16 GiB" in diagnostics.remote.cget("text"))
    check("arm64" in app.outgoing.provider.cget("text"))
    check("6 local" in app.outgoing.note.cget("text"))
    check(diagnostics.routes.get_children() == ("demo", "other"))
    check(diagnostics.routes.set("demo", "Selected") == "Yes")
    check(diagnostics.routes.set("demo", "Jitter ms") == "1.00")
    app.outgoing.goal.set("Throughput")
    next(w for w in widgets(app.pages[2]) if isinstance(w, ttk.Button) and
         w.cget("text") == "Run scheduler").invoke()
    check(stub.commands[-1] == dict(op="schedule", id="three", goal="throughput", workload="moe",
                                    model=True, cpu=True, adaptive=True))
    state["outgoings"][1]["state"] = "testing"
    app.render(state)
    check(not any(w.cget("text") == "Run scheduler" for w in widgets(app.pages[2])
                  if isinstance(w, ttk.Button)))
    state["outgoings"] = [state["outgoings"][0]]
    app.render(state)
    check(app.selection.current() == 0)
    check(not diagnostics.routes.get_children() and "arm64" not in diagnostics.remote.cget("text"))
    check(not any(w.cget("text") == "Run scheduler" for w in widgets(app.pages[2])
                  if isinstance(w, ttk.Button)))
    diagnostics.destroy()
    state["outgoings"] = []
    stub.check = lambda grant=0: "Locked"
    check(not app.send(dict(op="test", id="one")))
    check(stub.commands[-1] == dict(op="reset"))
    app.render(dict(state, incoming=None, outgoing=None))
    check(app.tabs.tab(1, "text") == "Pending")
