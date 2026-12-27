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
        links=[dict(id="demo", title="Demo", enabled=False, address="192.0.2.1", port=0)],
        peers=[], known=[], incoming=None, outgoing=None,
    )
    app.render(state)
    root.update_idletasks()
    check(not stub.commands)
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
    state["outgoings"] = [state["outgoings"][0]]
    app.render(state)
    check(app.selection.current() == 0)
    state["outgoings"] = []
    stub.check = lambda grant=0: "Locked"
    check(not app.send(dict(op="test", id="one")))
    check(stub.commands[-1] == dict(op="reset"))
    app.render(dict(state, incoming=None, outgoing=None))
    check(app.tabs.tab(1, "text") == "Pending")
