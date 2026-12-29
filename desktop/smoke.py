"""Offline Tk smoke test included in the packaged application."""

import sys
from tkinter import messagebox, ttk

from engine import binaries
from groups import ClusterEditor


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
    check(app.mark.width() == app.mark.height() == 32)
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
    check(not app.radeon.box.winfo_manager())
    amd = dict(state, vulkan="ready", persistent=True, clusterModels=[
        dict(id="deepseek-v2-lite-chat-bf16", enabled=False, state="idle")])
    app.render(amd)
    check(app.radeon.buttons["enableAndPrepare"].winfo_manager())
    amd["clusterModels"][0].update(enabled=True, state="preparing", done=10, bytes=20)
    app.render(amd)
    check(app.radeon.buttons["cancelClusterModel"].winfo_manager())
    check("50%" in app.radeon.note.cget("text"))
    app.render(state)
    check(not stub.commands and not app.radeon.box.winfo_manager())
    check(app.tabs.tab(1, "state") == app.tabs.tab(2, "state") == "hidden")
    check(not app.options.winfo_manager() and not app.manual.winfo_manager())
    app.edit_settings.invoke()
    check(app.tabs.select() == app.tabs.tabs()[4] and not stub.commands)
    app.tabs.select(0)
    check(app.add_local.instate(["disabled"]))
    chosen = dict(state["links"][0], auto=True)
    app.render(dict(state, links=[chosen, dict(chosen, id="other", auto=False)]))
    app.add_local.invoke()
    check(app.checked == {"demo"} and not stub.commands)
    app.render(state)
    check(not app.checked)
    check("unavailable" in app.preference_hint.cget("text"))
    check("8 GiB" in app.hardware.cget("text"))
    check(app.groups.risk.instate(["disabled"]) and app.groups.new.instate(["disabled"]))
    check("Host reserve 1,024" in app.capacity_note.cget("text"))
    app.show_cluster()
    cluster = app.cluster
    app.show_cluster()
    check(cluster is app.cluster and not stub.commands)
    check("0 active grants" in cluster.connections.cget("text"))
    check("No active grants" in cluster.empty.cget("text"))
    check(cluster.meters[0][1].cget("value") == 75)
    check("Demo GPU" in cluster.compute.cget("text") and "utilization unavailable" in cluster.compute.cget("text"))
    app.show_diagnostics()
    diagnostics = app.diagnostics
    check("Demo CPU" in diagnostics.labels.cget("text") and "Demo GPU" in diagnostics.labels.cget("text"))
    check("OS labels" in diagnostics.labels.cget("text"))
    check("CPU budget available" in diagnostics.labels.cget("text"))
    check("2 GiB" in diagnostics.local.cget("text"))
    check(not diagnostics.routes.get_children())
    app.links.selection_set("demo")
    app.toggle()
    app.configure()
    check(stub.commands[-1] == dict(op="configure", configID=1, saveSettings=True, browse=True, offer=True,
                                    limit=1024, links=["demo"]))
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
    check(app.request_button.instate(["disabled"]) and app.peers.set("peer", "Ramo") == "—")
    check("1,024 MiB available" in app.capacity.cget("text"))
    app.manual_button.invoke()
    check(app.options.winfo_manager() and app.manual.winfo_manager())
    check(app.move.instate(["disabled"]))
    app.compute.set(True)
    app.adaptive.set(True)
    check("Adaptive" in app.request_overview.cget("text"))
    app.options_button.invoke()
    check(not app.options.winfo_manager() and not app.manual.winfo_manager())
    app.compute.set(False)
    check(not app.adaptive.get() and app.move.instate(["disabled"]) and len(stub.commands) == 1)
    app.peers.selection_set("peer")
    current = dict(state["peers"][0], appVersion="0.22.0", os="Linux", osVersion="6.8", protocolVersion="3")
    app.render(dict(state, peers=[dict(current, protocolVersion="2", compatible=False)]))
    check(app.peers.set("peer", "Protocol") == "v2 · Incompatible")
    check(app.request_button.instate(["disabled"]))
    app.request_button.invoke()
    check(len(stub.commands) == 1)
    state["peers"] = [current]
    app.render(state)
    check(app.peers.set("peer", "System") == "Linux 6.8" and app.peers.set("peer", "Ramo") == "0.22.0")
    check(app.peers.set("peer", "Protocol") == "v3 · Compatible" and app.request_button.instate(["!disabled"]))
    app.request_amount.slider.set(65536)
    app.request(False)
    check(stub.commands[-1]["op"] == "request" and stub.commands[-1]["mib"] == 65536)
    check(stub.commands[-1]["unlimited"] and stub.commands[-1]["seconds"] == 600)
    app.unlimited.set(False)
    app.mib.set("256")
    app.route.current(1)
    app.address.set("192.0.2.2")
    app.port.set("1234")
    app.request(True)
    check(stub.commands[-1]["op"] == "manual" and not stub.commands[-1].get("unlimited"))
    app.alert_id = "two"  # Exercise the pending view without sending a real notification.
    state["incoming"] = dict(session, id="two", state="pending", requestedUnlimited=True)
    state["known"] = [dict(fingerprint="AE01" * 16, blocked=True)]
    for phase in ("verify", "waiting", "offer", "active", "testing"):
        state["outgoing"] = dict(session, state=phase)
        app.render(state)
        root.update_idletasks()
        check(app.tabs.tab(1, "text") == "Pending (1)")
        if phase == "verify":
            check(app.tabs.tab(1, "state") == app.tabs.tab(2, "state") == "normal")
            check(app.review.winfo_manager() and "40 s to review" in app.incoming.status.cget("text"))
            app.review.invoke()
            check(app.tabs.select() == app.tabs.tabs()[1])
            check(len(stub.commands) == 3)
            check(any("Approval shares" in w.cget("text") for w in widgets(app.pages[1])
                      if isinstance(w, ttk.Label)))
            approve(app.pages[2], "Confirm and request")
            check(stub.commands[-1] == dict(op="confirm", id="one"))
            check(action(app.pages[1], "Save limits…").instate(["disabled"]))
            check(action(app.pages[1], "Trust computer…").instate(["disabled"]))
            check("No time limit if trusted" in app.incoming.status.cget("text"))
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
    app.render(dict(state, incoming=dict(state["incoming"], caller="temporary")))
    check("automatic sharing" in app.preference_hint.cget("text"))
    check(action(app.pages[1], "Save limits…").instate(["disabled"]))
    check(action(app.pages[1], "Trust computer…").instate(["disabled"]))
    check(action(app.pages[1], "Allow once").instate(["!disabled"]))
    check("No time limit" not in app.incoming.status.cget("text"))
    state["incoming"]["caller"] = "sdk"
    app.render(state)
    app.incoming.amount.value.set("12")
    app.incoming.amount.seconds.set("50")
    confirm = messagebox.askyesno
    try:
        messagebox.askyesno = lambda title, message, **kw: False
        approve(app.pages[1], "Save limits…")
        action(app.pages[1], "Trust computer…").invoke()
        check(len(stub.commands) == 5)
        messagebox.askyesno = lambda title, message, **kw: kw["default"] == messagebox.NO and "12 MiB" in message
        action(app.pages[1], "Save limits…").invoke()
        check(stub.commands[-1] == dict(op="allow", id="two", mib=12, seconds=50, remember=True))
        messagebox.askyesno = lambda title, message, **kw: (
            kw["default"] == messagebox.NO and "No time limit" in message and "every link" in message)
        action(app.pages[1], "Trust computer…").invoke()
        check(stub.commands[-1] == dict(op="allow", id="two", mib=12, seconds=50, remember=True, trust=True))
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
    check("Saved limits" == app.known.set(device, "State"))
    try:
        count = len(stub.commands)
        messagebox.askyesno = lambda title, message, **kw: False
        app.trust.invoke()
        check(len(stub.commands) == count)
        messagebox.askyesno = lambda title, message, **kw: (
            kw["default"] == messagebox.NO and "CPU" in message and "survives restarts" in message)
        app.trust.invoke()
        check(stub.commands[-1] == dict(op="trust", fingerprint=device))
    finally:
        messagebox.askyesno = confirm
    state["known"] = [dict(fingerprint=device, blocked=False, access=dict(
        trusted=True, workload="blocks", link="", adaptive=False, mib=0, seconds=0))]
    state["incoming"] = dict(state["incoming"], trusted=True, unlimited=True, remaining=0)
    app.render(state)
    check(app.known.set(device, "State") == "Trusted" and app.trust.instate(["disabled"]))
    check("Trusted until revoked" in app.access.cget("text"))
    check("No time limit" in app.incoming.status.cget("text") and "s left" not in app.incoming.status.cget("text"))
    check(app.sdk.instate(["disabled"]))  # Older agent without SDK integration.
    app.render(dict(state, sdkEnabled=False))
    check(app.sdk.instate(["!disabled"]) and app.sdk_status.cget("text") == "Off")
    try:
        # The offline smoke window is withdrawn. Simulate an active main window.
        app.sdk_foreground = lambda: True
        messagebox.askyesno = lambda title, message, **kw: False
        count = len(stub.commands)
        app.sdk.invoke()
        check(len(stub.commands) == count)
        messagebox.askyesno = lambda title, message, **kw: kw["default"] == messagebox.NO
        app.sdk.invoke()
        check(stub.commands[-1] == dict(op="setSDK", fingerprint=state["fingerprint"], sdkEnabled=True))
        check(app.sdk_status.cget("text") == "Off")
        # A saved choice does not prove that the local SDK bridge is listening.
        app.render(dict(state, sdkEnabled=True))
        check(app.sdk_status.cget("text") == "On · Paused")
        app.render(dict(state, sdkEnabled=True, sdkActive=False))
        check(app.sdk_status.cget("text") == "On · Paused")
        app.render(dict(state, sdkEnabled=True, sdkActive=True))
        check(app.sdk_status.cget("text") == "On")
        app.render(dict(state, sdkEnabled=True, browse=False))
        check("Disconnected" in app.sdk_status.cget("text"))
        app.sdk.invoke()
        check(stub.commands[-1] == dict(op="setSDK", fingerprint=state["fingerprint"], sdkEnabled=False))
    finally:
        del app.sdk_foreground
        messagebox.askyesno = confirm
    for phase in ("offer", "active"):
        trusted = dict(session, state=phase, trusted=True, requestedUnlimited=True,
                       unlimited=True, remaining=30 if phase == "offer" else 0)
        app.render(dict(state, outgoing=trusted))
        check("No time limit" in app.outgoing.status.cget("text"))
        if phase == "offer":
            check("30 s to review" in app.outgoing.status.cget("text"))
    check("2 active grants" in cluster.connections.cget("text") and "1 peer" in cluster.connections.cget("text"))
    check(cluster.sessions.get_children() == ("out-one", "in-automatic"))
    check(not cluster.empty.winfo_manager())
    occupied = dict(trusted, used=8 * 1024 * 1024)
    cluster.sessions.selection_set("out-one")
    app.render(dict(state, outgoing=occupied))
    check(cluster.sessions.selection() == ("out-one",))
    check(cluster.meters[1][1].cget("value") == 50 and cluster.meters[2][1].cget("value") == 0)
    check(cluster.sessions.set("out-one", "Used MiB") == "8")
    app.render(dict(state, outgoing=dict(trusted, requestedUnlimited=False, unlimited=False, remaining=21)))
    check("21 s left" in app.outgoing.status.cget("text"))
    app.revoke.invoke()
    check(stub.commands[-1] == dict(op="revokeAccess", fingerprint=device))
    problem = dict(state, accessError="Could not save.", retryAccess=True, notice="Ignored.", incoming=None)
    app.render(problem)
    check("Could not save." in app.notice.cget("text") and "Ignored." not in app.notice.cget("text"))
    check("Suspended" == app.known.set(device, "State"))
    check(app.trust.instate(["disabled"]))
    check(app.retry.winfo_manager() == "pack")
    app.render(dict(problem, known=[]))
    app.retry.invoke()
    check(stub.commands[-1] == dict(op="retryAccess"))
    state["known"] = [dict(fingerprint=device, blocked=False)]
    state["incoming"] = None
    app.render(state)
    check(not app.retry.winfo_manager() and "Could not save." not in app.notice.cget("text"))
    check(app.revoke.instate(["disabled"]) and "12 MiB" not in app.access.cget("text"))
    app.known.selection_set(device)
    app.show_identity()
    check(app.trust.instate(["!disabled"]))
    app.render(dict(state, known=[dict(fingerprint=device, blocked=True)]))
    check(app.trust.instate(["disabled"]))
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
    check(cluster.sessions.set("out-three", "RTT ms") == "0.50")
    check(cluster.sessions.set("out-three", "MiB/s") == "300.0")
    check(cluster.sessions.set("out-three", "Used MiB") == "—")
    check("Mini MoE CPU  1" in cluster.workloads.cget("text"))
    app.outgoing.goal.set("Throughput")
    next(w for w in widgets(app.pages[2]) if isinstance(w, ttk.Button) and
         w.cget("text") == "Run scheduler").invoke()
    check(stub.commands[-1] == dict(op="schedule", id="three", goal="throughput", workload="moe",
                                    model=True, cpu=True, adaptive=True))

    def repetition_choice():
        return next(w for w in widgets(app.pages[2]) if isinstance(w, ttk.Combobox)
                    and len(w.cget("values")) == 20)

    check(repetition_choice().get() == "3")
    repetition_choice().current(9)
    action(app.pages[2], "Run benchmark").invoke()
    check(stub.commands[-1] == dict(op="test", id="three", repetitions=10))
    state["outgoings"][1]["state"] = "testing"
    app.render(state)
    check(not any(w.cget("text") == "Run scheduler" for w in widgets(app.pages[2])
                  if isinstance(w, ttk.Button)))
    state["outgoings"][1]["state"] = "active"
    app.render(state)
    check(repetition_choice().get() == "10")
    app.selection.current(0)
    app.show_provider()
    action(app.pages[2], "Test memory").invoke()
    check(stub.commands[-1] == dict(op="test", id="one"))
    app.selection.current(1)
    app.show_provider()
    check(repetition_choice().get() == "10")
    action(app.pages[2], "Run benchmark").invoke()
    check(stub.commands[-1] == dict(op="test", id="three", repetitions=10))
    state["outgoings"] = [state["outgoings"][0]]
    app.render(state)
    check(not app.repetitions)
    check(app.selection.current() == 0)
    check(cluster.sessions.get_children() == ("out-one",))
    check(cluster.sessions.set("out-one", "RTT ms") == "—")
    check(not diagnostics.routes.get_children() and "arm64" not in diagnostics.remote.cget("text"))
    check(not any(w.cget("text") == "Run scheduler" for w in widgets(app.pages[2])
                  if isinstance(w, ttk.Button)))
    diagnostics.destroy()
    state["outgoings"] = []
    app.render(state)
    # A single fresh user request can automatically confirm its own trusted review once.
    app.request(False)
    pending = stub.commands[-1]
    check(pending["op"] == "request" and len(pending["id"]) == 32)
    review = dict(session, id="review", known=True, requestID=pending["id"], peer="peer",
                  reconnect=True, mib=pending["mib"], seconds=pending["seconds"])
    count = len(stub.commands)
    app.render(dict(state, outgoings=[review]))
    app.render(dict(state, outgoings=[review]))
    check(len(stub.commands) == count + 1 and stub.commands[-1] == dict(op="confirm", id="review"))
    check(not any(w.cget("text") == "Confirm and request" for w in widgets(app.pages[2])
                  if isinstance(w, ttk.Button)))
    app.render(state)
    app.request(True)
    pending = stub.commands[-1]
    check(pending["op"] == "manual" and pending["id"] != review["requestID"])
    changed = dict(review, id="changed", requestID=pending["id"], mib=pending["mib"] - 1)
    app.render(dict(state, outgoings=[changed]))
    app.render(dict(state, outgoings=[dict(changed, mib=pending["mib"])]))
    check(stub.commands[-1] == pending)
    check(action(app.pages[2], "Confirm and request").instate(["!disabled"]))
    app.render(state)
    # Automatic sharing and cluster actions use the same guard as one-off requests.
    second = "ed12" * 16
    group = dict(id="1" * 32, name="Office", members=[device, second])
    profile = dict(nodeName="Desk", risk="medium-high", capacityMiB=768, activeID=group["id"],
                   managed=True, groups=[group], nodes=[
                       dict(fingerprint=device, name="Studio", online=True, capacityMiB=96, gpu=True, os="Linux"),
                       dict(fingerprint=second, name="Laptop", online=False, capacityMiB=0)])
    managed = dict(state, cluster=profile, limit=768, known=[
        dict(fingerprint=k, blocked=False, access=dict(trusted=True)) for k in group["members"]])
    app.render(managed)
    panel = app.groups
    check(app.pair_more.winfo_manager() and not app.nearby.winfo_manager())
    app.pair_more.invoke()
    check(app.nearby.winfo_manager())
    check(panel.choice.get() == "Office" and app.alias.cget("text") == "Desk")
    check(panel.risk.get() == "Medium-high" and panel.risk.instate(["readonly", "!disabled"]))
    check("Studio" in panel.info.cget("text") and "Offline" in panel.info.cget("text"))
    check(app.known.set(device, "Computer") == "Studio" and "768 MiB" in app.capacity.cget("text"))
    check(not any(w.cget("text") == "Offer memory" for w in widgets(root)
                  if isinstance(w, (ttk.Checkbutton, ttk.Button))))
    app.links.selection_set("demo")
    app.toggle()
    app.render(dict(managed, limit=256, cluster=dict(profile, capacityMiB=256)))
    check(not app.checked and "256 MiB" in app.capacity.cget("text"))
    app.toggle()
    panel.risk.current(0)
    panel.set_risk()
    check(stub.commands[-1] == dict(op="setRisk", risk="low"))
    panel.choice.current(0)
    panel.select()
    check(stub.commands[-1] == dict(op="selectCluster", clusterID=""))
    app.render(managed)
    for existing in (None, group):
        editor = ClusterEditor.__new__(ClusterEditor)
        editor.app, editor.group, editor.owner = app, existing, managed["fingerprint"]
        body = ttk.Frame(root)
        editor.body(body)
        if not existing:
            editor.name.insert(0, "Office")
            editor.list.selection_set(0, "end")
        editor.show_identity(None)
        check(editor.validate())
        check(stub.commands[-1] == dict(op="saveCluster", clusterID=group["id"] if existing else "",
                                         clusterName="Office", members=sorted(group["members"])))
        body.destroy()
    panel.amount.set("64")
    panel.borrow.invoke()
    check(stub.commands[-1] == dict(op="borrowCluster", clusterID=group["id"], mib=64))
    loan = dict(session, state="active", clusterBorrow=True, known=True, trusted=True, unlimited=True,
                workload="", mib=32)
    other_loan = dict(loan, id="three", fingerprint=second)
    count = len(stub.commands)
    app.render(dict(managed, outgoings=[loan, dict(other_loan, state="waiting")]))
    check(len(stub.commands) == count)
    app.render(dict(managed, outgoings=[loan, other_loan]))
    app.render(dict(managed, outgoings=[loan, dict(other_loan, state="testing")]))
    app.render(dict(managed, outgoings=[dict(loan, result="32 MiB verified", progress=100), other_loan]))
    check(stub.commands[count:] == [dict(op="test", id="one"), dict(op="test", id="three")])
    check(any("Verified" in w.cget("text") for w in widgets(app.live) if isinstance(w, ttk.Label)))
    check(len(app.live.winfo_children()) == 2 and panel.borrow.instate(["disabled"]))
    action(app.live, "Stop").invoke()
    check(stub.commands[-1] == dict(op="close", id=session["id"]))
    app.render(managed)
    app.peers.selection_set("peer")
    app.update_request()
    app.request_button.invoke()
    check(stub.commands[-1]["op"] == "request" and stub.commands[-1]["mib"] == 1
          and stub.commands[-1]["seconds"] == 60 and "unlimited" not in stub.commands[-1])
    app.alert_id = "two"
    pending = dict(managed, incoming=dict(session, id="two", state="pending", fingerprint="ab90" * 16),
                   cluster=dict(profile, capacityMiB=0))
    app.render(pending)
    review = next(w for w in widgets(app.pages[1]) if isinstance(w, ttk.Checkbutton))
    review.invoke()
    app.render(dict(pending, limit=8))
    check(review.winfo_exists() and review.instate(["selected"]) and app.incoming.amount is None)
    action(app.pages[1], "Allow once").invoke()
    check(stub.commands[-1] == dict(op="allow", id="two", mib=8, seconds=60))
    app.render(managed)
    stub.check = lambda grant=0: "Locked"
    check(not app.send(dict(op="test", id="one")))
    check(stub.commands[-1] == dict(op="reset", configID=2))
    check(not cluster.sessions.get_children() and "Waiting" in cluster.connections.cget("text"))
    check(app.groups.rename.instate(["disabled"]) and not app.checked)
    stub.check = lambda grant=0: ""
    check(app.check())
    # A queued pre-lock snapshot cannot enable offers after the guard clears.
    app.render(dict(state, incoming=None, outgoing=None))
    check(app.awaiting == "reset" and not app.checked and app.groups.borrow.instate(["disabled"]))
    check(not app.send(dict(op="test", id="one")))
    off = dict(state, configID=2, incoming=None, outgoing=None, browse=False, offer=False,
               links=[dict(state["links"][0], enabled=False, port=0)])
    app.render(off)
    app.render(state)
    check(not app.awaiting and not app.checked and app.groups.borrow.instate(["disabled"]))
    check(app.tabs.tab(1, "text") == "Pending")
    check(app.tabs.tab(1, "state") == app.tabs.tab(2, "state") == "hidden")
    check(not app.review.winfo_manager())
    check("0 active grants" in cluster.connections.cget("text"))
    check(all(c.instate(["!disabled"]) for c in app.settings))

    action(root, "Stop all").invoke()
    check(stub.commands[-1] == dict(op="reset", configID=3, saveSettings=True))
    app.render(dict(off, configID=3))

    def broken(_):
        raise BrokenPipeError

    stub.send = broken
    app.links.selection_set("demo")
    app.toggle()
    app.configure()
    app.render(dict(state, configID=4))
    check(app.ended and stub.closed and not app.checked and app.groups.borrow.instate(["disabled"]))
    check(cluster.connections.cget("text") == "Agent stopped" and not cluster.sessions.get_children())
    cluster.destroy()
    check(all(c.instate(["disabled"]) for c in app.settings))
