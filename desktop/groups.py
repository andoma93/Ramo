"""Saved clusters in the desktop app. The agent owns membership and routing."""

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from cluster import providers
from engine import MAX_MIB, fingerprint, number


RISKS = {"low": "Low", "medium": "Medium", "medium-high": "Medium-high", "high": "High"}


def profile(state):
    return state.get("cluster") or {}


def capacity(state):
    # The wire limit is at least 1 even when no new grant fits.
    return profile(state).get("capacityMiB", state.get("limit", 0))


def name_value(value):
    name = value.strip()
    if not 1 <= len(name) <= 32 or not name.isprintable() or "\ufffd" in name:
        raise ValueError("Choose a name with 1 to 32 printable characters.")
    return name


def active_group(state):
    cluster = profile(state)
    return next((g for g in cluster.get("groups") or [] if g["id"] == cluster.get("activeID")), None)


def enrolled(state):
    trusted = {p["fingerprint"] for p in state.get("known") or [] if p.get("blocked") is False
               and (p.get("access") or {}).get("trusted") is True}
    return {n["fingerprint"]: n for n in profile(state).get("nodes") or []
            if n["fingerprint"] in trusted and n["fingerprint"] != state.get("fingerprint")}


def node_label(key, nodes):
    name = (nodes.get(key) or {}).get("name")
    return f"{name} · {key[:8]}" if name else key[:12]


def member_status(node):
    if not node:
        return "Trust required"
    if not node.get("online"):
        return "Offline"
    amount = node.get("capacityMiB", 0)
    status = f"{amount:,} MiB" if amount else "Online"
    return " · ".join(filter(None, (node.get("os"), "GPU" if node.get("gpu") else "", status)))


def can_edit(app):
    return bool(profile(app.state) and app.state.get("persistent") is True and not (
        app.ended or app.awaiting or app.blocked or app.access_error or app.state.get("retryAccess")))


def scope(state, nodes):
    group = active_group(state)
    if group:
        return group["members"]
    return [] if profile(state).get("activeID") else list(nodes)


def borrowable(state):
    if not state.get("browse") or state.get("connecting") or len(providers(state)) >= 8:
        return False
    nodes = enrolled(state)
    busy = {s["fingerprint"] for s in providers(state)}
    return any(key not in busy and nodes.get(key, {}).get("online") is True for key in scope(state, nodes))


def cluster_tests(state):
    """Wait for the entire cluster request before exercising its new memory leases."""
    loans = [s for s in providers(state) if s.get("clusterBorrow") is True]
    if not state.get("browse") or not loans or any(s["state"] not in ("active", "testing") for s in loans):
        return []
    nodes = enrolled(state)
    members = scope(state, nodes)
    enabled = {link["id"] for link in state.get("links") or [] if link.get("enabled") is True}
    return [s["id"] for s in loans if s["state"] == "active" and not s.get("result")
            and s.get("workload") == "" and s.get("trusted") is True and s.get("known") is True
            and s.get("unlimited") is True and s.get("route") in enabled
            and s["fingerprint"] in members and s["fingerprint"] in nodes]


def save_command(state, original, name, members):
    if original and original != active_group(state):
        raise ValueError("The cluster changed. Open the editor again.")
    if not 1 <= len(members) <= 8 or len(set(members)) != len(members):
        raise ValueError("Choose one to eight trusted computers.")
    nodes = enrolled(state)
    for key in members:
        fingerprint(key)
        if key not in nodes:
            raise ValueError("Trust changed. Check Devices before adding this computer.")
    return dict(op="saveCluster", clusterID=original["id"] if original else "",
                clusterName=name_value(name), members=sorted(members))


class ClusterEditor(simpledialog.Dialog):
    """Select by fingerprint, including trusted computers that are temporarily offline."""

    def __init__(self, app, group):
        self.app, self.group = app, group
        self.owner = app.state["fingerprint"]
        super().__init__(app.root, "Edit cluster" if group else "New cluster")

    def body(self, master):
        ttk.Label(master, text="Cluster name").pack(anchor="w", pady=4)
        self.name = ttk.Entry(master, width=38)
        self.name.pack(fill="x")
        if self.group:
            self.name.insert(0, self.group["name"])
            self.name.selection_range(0, "end")
        ttk.Label(master, text="Select trusted computers. Saving makes this cluster active.",
                  style="Quiet.TLabel").pack(anchor="w", pady=(14, 6))
        box = ttk.Frame(master)
        box.pack(fill="both", expand=True)
        self.list = tk.Listbox(box, height=7, width=55, selectmode=tk.MULTIPLE, exportselection=False,
                               selectbackground="#087B64", selectforeground="white", activestyle="dotbox")
        bar = ttk.Scrollbar(box, command=self.list.yview)
        bar.pack(side="right", fill="y")
        self.list.configure(yscrollcommand=bar.set)
        self.list.pack(fill="both", expand=True)
        nodes = enrolled(self.app.state)
        self.keys = list(nodes)
        selected = self.group["members"] if self.group else []
        for index, key in enumerate(self.keys):
            self.list.insert("end", f"  {node_label(key, nodes)}   ·   {member_status(nodes[key])}")
            if key in selected:
                self.list.selection_set(index)
        if set(selected) - nodes.keys():
            ttk.Label(master, text="Saving removes members that are no longer trusted.",
                      style="High.TLabel").pack(anchor="w")
        self.identity = ttk.Label(master, text="\n", style="Code.TLabel")
        self.identity.pack(anchor="w", pady=6)
        self.list.bind("<<ListboxSelect>>", self.show_identity)
        return self.name

    def show_identity(self, _event):
        if self.keys:
            index = min(self.list.index(tk.ANCHOR), len(self.keys) - 1)
            self.identity.configure(text=fingerprint(self.keys[index]))

    def validate(self):
        try:
            if not can_edit(self.app) or self.app.state["fingerprint"] != self.owner:
                raise ValueError("This computer changed. Check Devices and reopen the editor.")
            command = save_command(self.app.state, self.group, self.name.get(),
                                   [self.keys[i] for i in self.list.curselection()])
            return self.app.send(command)
        except ValueError as exc:
            messagebox.showwarning("Ramo", str(exc), parent=self)
            return False

    def buttonbox(self):
        controls = ttk.Frame(self, padding=8)
        controls.pack(fill="x")
        ttk.Button(controls, text="Save cluster", command=self.ok, style="Primary.TButton").pack(side="right")
        ttk.Button(controls, text="Cancel", command=self.cancel).pack(side="right", padx=8)
        self.bind("<Return>", self.ok)
        self.bind("<Escape>", self.cancel)


class ClusterPanel:
    def __init__(self, app, card, panel, sessions):
        self.app, self.sessions = app, sessions
        self.live = None
        self.tested = set()
        self.rename = ttk.Button(card, text="Rename this computer…",
                                 command=lambda: app.try_action(self.rename_node))
        self.rename.pack(fill="x", pady=(12, 8))
        ttk.Label(card, text="Memory risk", style="Meter.TLabel").pack(anchor="w")
        self.risk = ttk.Combobox(card, state="readonly", values=list(RISKS.values()), width=18)
        self.risk.pack(fill="x", pady=4)
        self.risk.bind("<<ComboboxSelected>>", lambda _: app.try_action(self.set_risk))
        top = ttk.Frame(panel)
        top.pack(fill="x")
        self.choice = ttk.Combobox(top, state="readonly", width=16)
        self.choice.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.choice.bind("<<ComboboxSelected>>", lambda _: app.try_action(self.select))
        self.ids = []
        self.new = ttk.Button(top, text="New cluster…", command=lambda: self.edit(None), width=0)
        self.new.pack(side="left")
        self.change = ttk.Button(top, text="Edit…", width=0,
                                 command=lambda: self.edit(active_group(app.state)))
        self.change.pack(side="left", padx=6)
        self.delete = ttk.Button(top, text="Delete…", width=0, command=lambda: app.try_action(self.remove))
        self.delete.pack(side="left")
        self.info = ttk.Label(panel, wraplength=520, style="Quiet.TLabel")
        self.info.pack(anchor="w", pady=6)
        self.loan = ttk.Frame(panel)
        self.amount = tk.StringVar(value="1")
        ttk.Label(self.loan, text="Test amount").pack(side="left")
        ttk.Entry(self.loan, textvariable=self.amount, width=7).pack(side="left", padx=6)
        ttk.Label(self.loan, text="MiB").pack(side="left")
        self.borrow = ttk.Button(self.loan, text="Borrow from cluster", style="Primary.TButton",
                                 command=lambda: app.try_action(self.request))
        self.borrow.pack(side="left", padx=10)

    def set_risk(self):
        idx = self.risk.current()
        if can_edit(self.app) and idx >= 0:
            level = list(RISKS)[idx]
            if level != profile(self.app.state).get("risk"):
                self.app.send(dict(op="setRisk", risk=level))
        # Display only agent-confirmed settings.
        self.render()

    def rename_node(self):
        if not can_edit(self.app):
            return
        owner = self.app.state["fingerprint"]
        original = profile(self.app.state).get("nodeName", "")
        result = simpledialog.askstring("Rename this computer", "Shared with trusted computers only.",
                                        initialvalue=original, parent=self.app.root)
        if result is None or result == original:
            return
        if not can_edit(self.app) or self.app.state["fingerprint"] != owner or (
                profile(self.app.state).get("nodeName", "") != original):
            raise ValueError("This computer changed. Review the current name.")
        self.app.send(dict(op="setNodeName", nodeName=name_value(result)))

    def edit(self, group):
        if can_edit(self.app) and enrolled(self.app.state):
            ClusterEditor(self.app, group)

    def remove(self):
        group = active_group(self.app.state)
        if not group or not can_edit(self.app):
            return
        owner = self.app.state["fingerprint"]
        if not messagebox.askyesno("Delete cluster?", f"Remove “{group['name']}” from this computer? "
                                   "All trusted computers will be available for new cluster requests.", default=messagebox.NO,
                                   parent=self.app.root):
            return
        if not can_edit(self.app) or self.app.state["fingerprint"] != owner or group != active_group(self.app.state):
            raise ValueError("The cluster changed. Review the current selection.")
        self.app.send(dict(op="deleteCluster", clusterID=group["id"]))

    def select(self):
        idx = self.choice.current()
        if can_edit(self.app) and 0 <= idx < len(self.ids):
            self.app.send(dict(op="selectCluster", clusterID=self.ids[idx]))
        self.render()

    def request(self):
        state = self.app.state
        if not can_edit(self.app) or not borrowable(state):
            raise ValueError("Choose a cluster with an available trusted computer.")
        self.app.send(dict(op="borrowCluster", clusterID=profile(state).get("activeID", ""),
                           mib=number(self.amount.get(), 8 * MAX_MIB)))

    def test_loans(self):
        state = self.app.state
        self.tested.intersection_update(s["id"] for s in providers(state))
        if not can_edit(self.app):
            return
        for key in cluster_tests(state):
            if key not in self.tested and self.app.send(dict(op="test", id=key)):
                self.tested.add(key)

    def render(self):
        state = self.app.state
        current = profile(state)
        nodes = enrolled(state)
        ready = can_edit(self.app)
        active = active_group(state)
        group_list = current.get("groups") or []
        self.ids = [""] + [group["id"] for group in group_list]
        self.choice.configure(values=["All trusted computers"] + [group["name"] for group in group_list])
        if active:
            self.choice.current(self.ids.index(active["id"]))
        else:
            self.choice.current(0)
        self.risk.set(RISKS.get(current.get("risk"), "—"))
        members = scope(state, nodes)
        if members:
            description = "\n".join(f"{node_label(k, nodes)}   ·   {member_status(nodes.get(k))}"
                                    for k in members)
            if not self.loan.winfo_manager():
                self.loan.pack(fill="x", pady=(0, 6))
        else:
            self.loan.pack_forget()
            description = ("Choose Edit to add members to this cluster." if nodes else
                           "Pair a computer, then choose Trust computer in Devices on both sides.")
        if not ready:
            description = "Clusters need a saved identity and available permissions."
        self.info.configure(text=description)
        for widget, enabled in ((self.rename, ready), (self.risk, ready), (self.new, ready and nodes and len(group_list) < 16),
                                (self.choice, ready and group_list), (self.change, ready and active and nodes),
                                (self.delete, ready and active), (self.borrow, ready and borrowable(state))):
            widget.state(["!disabled" if enabled else "disabled"])
        self.show_live(state, nodes)

    def show_live(self, state, nodes):
        live = []
        if not (self.app.ended or self.app.awaiting or self.app.blocked):
            for session in [state.get("incoming"), *providers(state)]:
                if session and session.get("state") in ("active", "testing"):
                    direction = "Sharing with" if session is state.get("incoming") else "Borrowing from"
                    status = ""
                    if session.get("clusterBorrow") is True:
                        if session["state"] == "testing":
                            status = "   ·   Testing…"
                        elif session.get("result") and session.get("progress") == 100:
                            status = "   ·   Verified"
                    live.append((session["id"], direction, node_label(session["fingerprint"], nodes),
                                 session["mib"], status))
        if live == self.live:
            return
        self.live = live
        for child in self.sessions.winfo_children():
            child.destroy()
        for key, direction, name, size, status in live:
            item = ttk.Frame(self.sessions, style="Meter.TFrame", padding=(10, 4))
            item.pack(fill="x", pady=(0, 6))
            ttk.Label(item, text=f"{direction} {name}   ·   {size:,} MiB{status}",
                      style="Meter.TLabel").pack(side="left")
            ttk.Button(item, text="Stop", command=lambda identifier=key: self.app.send(
                dict(op="close", id=identifier))).pack(side="right")
