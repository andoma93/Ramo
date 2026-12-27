"""Offline Tk smoke test included in the packaged application."""

import sys
from tkinter import messagebox, ttk

from engine import binaries


def run(root, desktop):
    class Stub:
        def __init__(self):
            self.commands = []

        def send(self, command):
            self.commands.append(command)

        def check(self, grant_mib=0, reserve_mib=0):
            self.latest_check = (grant_mib, reserve_mib)
            return ""

        def close(self):
            self.closed = True

    def check(value):
        if not value:
            raise RuntimeError("Desktop smoke test failed")

    def widgets(parent):
        for child in parent.winfo_children():
            yield child
            yield from widgets(child)

    def approve(page, label):
        next(w for w in widgets(page) if isinstance(w, ttk.Checkbutton)).invoke()
        action(page, label).invoke()

    def action(page, label):
        return next(w for w in widgets(page) if isinstance(w, ttk.Button) and w.cget("text") == label)

    if getattr(sys, "frozen", False):
        check(all(path.is_file() for path in binaries()))
    stub = Stub()
    app = desktop(root, stub, stub)
    state = dict(
        alias="Ramo Demo", fingerprint="12AB" * 16, persistent=False,
        browse=False, offer=False, limit=1024, notice="",
        hardware=dict(os="linux", arch="amd64", threads=8, totalMiB=8192,
                      availableMiB=2048, cpu="Demo CPU", gpu="Demo GPU"),
        budget=dict(availableMiB=2048, totalMiB=8192, maximumMiB=1024, reserveMiB=1024,
                    lowMiB=409, recommendedMiB=716),
        links=[dict(id="demo", title="Demo", enabled=False, address="192.0.2.1", port=0)],
        peers=[], known=[], incoming=None, outgoing=None,
    )
    app.render(state)
    root.update_idletasks()
    check(not stub.commands)
    check("8 GiB" in app.hardware.cget("text"))
    check("High risk" in app.sharing.risk.cget("text"))
    check("Host reserve 1024" in app.sharing.details.cget("text"))
    app.sharing.suggest.invoke()
    check(app.limit.get() == "716" and "Moderate risk" in app.sharing.risk.cget("text"))
    app.sharing.slider.set(200)
    check(app.limit.get() == "200" and "Low risk" in app.sharing.risk.cget("text"))
    app.limit.set("1024")
    check(app.sharing.slider.get() == 1024)
    app.show_diagnostics()
    diagnostics = app.diagnostics
    check("Demo CPU" in diagnostics.labels.cget("text") and "Demo GPU" in diagnostics.labels.cget("text"))
    check("OS labels" in diagnostics.labels.cget("text"))
    check("CPU budget available" in diagnostics.labels.cget("text"))
    check("2 GiB" in diagnostics.local.cget("text"))
    check(not diagnostics.routes.get_children())
    app.links.selection_set("demo")
    app.toggle()
    app.browse.set(True)
    app.offer.set(True)
    app.configure()
    check(stub.commands[-1] == dict(op="configure", configID=1, browse=True, offer=True, limit=1024, links=["demo"]))
    app.render(state)
    app.configure()
    check(app.awaiting == "configure" and all(c.instate(["disabled"]) for c in app.settings))
    check(len(stub.commands) == 1)
    session = dict(
        id="one", state="verify", fingerprint="34CD" * 16, known=False, mib=16,
        seconds=60, remaining=40, used=0, progress=0, route="demo", reason="", result="",
    )
    state["links"] = [dict(state["links"][0], enabled=True, port=1234)]
    state.update(configID=1, browse=True, offer=True, peers=[
        dict(id="peer", name="Ramo Sample", links=["demo"], compatible=True, available=True)
    ])
    app.render(state)
    check(not app.awaiting and all(c.instate(["!disabled"]) for c in app.settings))
    app.peers.selection_set("peer")
    app.request_amount.slider.set(65536)
    app.request(False)
    check(stub.commands[-1]["op"] == "request" and stub.commands[-1]["mib"] == 65536)
    app.mib.set("256")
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
            check(action(app.pages[1], "Allow until revoked").instate(["disabled"]))
            smaller = dict(state["budget"], maximumMiB=10, recommendedMiB=7, lowMiB=4)
            app.render(dict(state, budget=smaller))
            check(app.incoming.amount.value.get() == "16")
            check("Over budget" in app.incoming.amount.risk.cget("text"))
            check("need at least 16 MiB" in diagnostics.labels.cget("text"))
            check(action(app.pages[1], "Allow once").instate(["disabled"]))
            app.render(dict(state, budget={}))
            check(action(app.pages[1], "Allow once").instate(["disabled"]))
            app.render(state)
            approve(app.pages[1], "Allow once")
            check(stub.commands[-1] == dict(op="allow", id="two", mib=16, seconds=60))
            check(stub.latest_check == (16, 1024))
    check(len(stub.commands) == 5)
    state["persistent"] = True
    app.render(state)
    app.incoming.amount.value.set("12")
    app.incoming.amount.seconds.set("50")
    confirm = messagebox.askyesno
    try:
        messagebox.askyesno = lambda title, message, **kw: False
        approve(app.pages[1], "Allow until revoked")
        check(len(stub.commands) == 5)
        messagebox.askyesno = lambda title, message, **kw: kw["default"] == messagebox.NO and "12 MiB" in message
        action(app.pages[1], "Allow until revoked").invoke()
        check(stub.commands[-1] == dict(op="allow", id="two", mib=12, seconds=50, remember=True))
    finally:
        messagebox.askyesno = confirm
    device = session["fingerprint"]
    state["known"] = [dict(fingerprint=device, blocked=False, access=dict(
        workload="", adaptive=False, link="demo", mib=12, seconds=50))]
    state["incoming"] = dict(session, id="automatic", state="active", automatic=True, known=True, mib=12)
    app.render(state)
    check(any("Approved by saved permission" in w.cget("text") for w in widgets(app.pages[1])
              if isinstance(w, ttk.Label)))
    app.known.selection_set(device)
    app.show_identity()
    check("12 MiB" in app.access.cget("text") and "demo" in app.access.cget("text"))
    check("Until revoked" == app.known.set(device, "State"))
    app.revoke.invoke()
    check(stub.commands[-1] == dict(op="revokeAccess", fingerprint=device))
    problem = dict(state, accessError="Could not save.", retryAccess=True, notice="Ignored.", incoming=None)
    app.render(problem)
    check("Could not save." in app.notice.cget("text") and "Ignored." not in app.notice.cget("text"))
    check("Suspended" == app.known.set(device, "State"))
    check(app.retry.winfo_manager() == "pack")
    app.render(dict(problem, known=[]))
    app.retry.invoke()
    check(stub.commands[-1] == dict(op="retryAccess"))
    state["known"] = [dict(fingerprint=device, blocked=False)]
    state["incoming"] = None
    app.render(state)
    check(not app.retry.winfo_manager() and "Could not save." not in app.notice.cget("text"))
    check(app.revoke.instate(["disabled"]) and "12 MiB" not in app.access.cget("text"))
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
    check(stub.commands[-1] == dict(op="reset", configID=2))
    check(not app.offer.get() and not app.browse.get() and not app.checked)
    stub.check = lambda grant=0: ""
    check(app.check())
    # A queued pre-lock snapshot cannot enable offers after the guard clears.
    app.render(dict(state, incoming=None, outgoing=None))
    check(app.awaiting == "reset" and not app.offer.get() and not app.checked)
    check(not app.send(dict(op="test", id="one")))
    off = dict(state, configID=2, incoming=None, outgoing=None, browse=False, offer=False,
               links=[dict(state["links"][0], enabled=False, port=0)])
    app.render(off)
    app.render(state)
    check(not app.awaiting and not app.offer.get() and not app.checked)
    check(app.tabs.tab(1, "text") == "Pending")
    check(all(c.instate(["!disabled"]) for c in app.settings))

    def broken(_):
        raise BrokenPipeError

    stub.send = broken
    app.links.selection_set("demo")
    app.toggle()
    app.offer.set(True)
    app.configure()
    app.render(dict(state, configID=3))
    check(app.ended and stub.closed and not app.offer.get())
    check(all(c.instate(["disabled"]) for c in app.settings))
