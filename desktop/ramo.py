"""Ramo desktop shell for Windows and Linux. The agent owns every network decision."""

import queue
import sys
import tkinter as tk
from tkinter import ttk, messagebox

from engine import Agent, decision, fingerprint, number
from guard import Guard, MIB, alert


def line(parent, text="", style="TLabel", **options):
    label = ttk.Label(parent, text=text, style=style, **options)
    label.pack(anchor="w", fill="x", pady=3)
    return label


def row(parent):
    frame = ttk.Frame(parent)
    frame.pack(fill="x", pady=4)
    return frame


def button(parent, text, command, style="TButton"):
    item = ttk.Button(parent, text=text, command=command, style=style)
    item.pack(side="left", padx=(0, 6), pady=2)
    return item


def field(parent, label, initial, width=6):
    ttk.Label(parent, text=label).pack(side="left", padx=(0, 5))
    value = tk.StringVar(value=str(initial))
    ttk.Entry(parent, textvariable=value, width=width).pack(side="left", padx=(0, 12))
    return value


def table(parent, columns, height):
    box = row(parent)
    names = [name for name, _ in columns]
    tree = ttk.Treeview(box, show="headings", columns=names, height=height, selectmode="browse")
    scroll = ttk.Scrollbar(box, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=scroll.set)
    for name, width in columns:
        tree.heading(name, text=name, anchor="w")
        tree.column(name, width=width, minwidth=30, anchor="w")
    scroll.pack(side="right", fill="y")
    tree.pack(side="left", fill="both", expand=True)
    return tree


def selected(tree):
    return next(iter(tree.selection()), None)


def replace_rows(tree, rows):
    old = selected(tree)
    tree.delete(*tree.get_children())
    for key, cells in rows:
        tree.insert("", "end", iid=key, values=cells)
    if old and tree.exists(old):
        tree.selection_set(old)
        tree.see(old)


def work_name(session):
    return {"": "Synthetic memory test", "blocks": "SDK application data",
            "moe": "Ramo Mini MoE v1 · CPU only"}[session.get("workload", "")]


def providers(state):
    if "outgoings" in state:
        return state["outgoings"]
    return [state["outgoing"]] if state.get("outgoing") else []


GOALS = ("Speed", "Capacity", "Throughput")


def schedule_command(session, goal):
    if (not session or session.get("state") != "active" or session.get("workload") != "moe"
            or type(session.get("adaptive")) is not bool or goal not in GOALS):
        raise ValueError("Select an active CPU grant and a scheduling goal.")
    return dict(op="schedule", id=session["id"], goal=goal.lower(), workload="moe",
                cpu=True, model=True, adaptive=session["adaptive"])


def memory_size(mib):
    if not mib:
        return "unknown"
    if mib < 1024:
        return f"{mib} MiB"
    return f"{mib / 1024:.1f}".removesuffix(".0") + " GiB"


def hardware_summary(profile):
    if not profile:
        return "Hardware details unavailable"
    name = {"darwin": "macOS", "linux": "Linux", "windows": "Windows"}.get(profile.get("os"), "Unknown OS")
    threads = profile.get("threads") or "unknown"
    arch = profile.get("arch") or "unknown"
    return f"{name} {arch}  ·  {threads} threads  ·  {memory_size(profile.get('totalMiB'))} RAM"


def metric_rows(metrics):
    rows = []
    for metric in metrics:
        median, p95 = metric["rttMs"], metric["p95Ms"]
        rows.append((metric["link"], (metric["link"], "Yes" if metric["selected"] else "—",
                                      metric["samples"], f"{median:.2f}", f"{p95:.2f}",
                                      f"{p95 - median:.2f}", f"{metric['mibPerSec']:.1f}")))
    return rows


class Diagnostics(tk.Toplevel):
    """Read only the latest local snapshot and current approved provider."""

    def __init__(self, root):
        super().__init__(root)
        self.transient(root)
        self.title("Ramo diagnostics")
        self.bind("<Escape>", lambda _: self.destroy())
        body = ttk.Frame(self, padding=18)
        body.pack(fill="both", expand=True)
        line(body, "This computer", "Heading.TLabel")
        self.local = line(body, wraplength=680)
        self.labels = line(body, style="Quiet.TLabel", wraplength=680)
        ttk.Separator(body).pack(fill="x", pady=8)
        self.heading = line(body, style="Heading.TLabel")
        self.remote = line(body, wraplength=680)
        self.hint = line(body, style="Quiet.TLabel", wraplength=680)
        self.routes = table(body, [("Link", 165), ("Selected", 85), ("Samples", 85), ("Median ms", 105),
                                   ("p95 ms", 85), ("Jitter ms", 90), ("MiB/s", 80)], 5)
        self.rows = []
        line(body, "Samples count timed round trips. Jitter is p95 minus median. "
             "MiB/s measures two-way payload throughput on the tested link.",
             "Quiet.TLabel", wraplength=680)
        button(row(body), "Close", self.destroy)

    def render(self, hardware, provider, index):
        self.local.configure(text=f"{hardware_summary(hardware)}  ·  Available RAM estimate "
                                  f"{memory_size(hardware.get('availableMiB'))}")
        self.labels.configure(text=f"CPU   {hardware.get('cpu') or 'Unknown'}\n"
                              f"GPU   {hardware.get('gpu') or 'Unknown'}\n"
                              "Device names stay local. GPU execution is disabled.")
        active = provider and provider["state"] in ("active", "testing")
        self.heading.configure(text=f"Borrowing · Provider {index + 1}" if active else "Provider diagnostics")
        self.remote.configure(text=hardware_summary(provider.get("hardware")) if active
                              else "Select an approved provider in Borrowing to see its details.")
        rows = metric_rows(provider.get("metrics") or []) if active else []
        if self.rows != rows:
            self.rows = rows
            replace_rows(self.routes, rows)
        self.hint.configure(text="Measured before the first transfer on this grant." if rows
                           else "No link measurements yet. Run a test on an approved grant.")


class SessionPane:
    def __init__(self, app, page, incoming):
        self.app, self.page, self.incoming = app, page, incoming
        self.signature = None
        self.goal = tk.StringVar(value=GOALS[0])

    def render(self, session, limit):
        fields = ("id", "state", "fingerprint", "known", "mib", "seconds")
        signature = tuple(session[k] for k in fields) + (work_name(session), session.get("adaptive")) if session else ()
        if signature != self.signature:
            self.signature = signature
            for child in self.page.winfo_children():
                child.destroy()
            if session:
                self.build(session, limit)
            else:
                line(self.page, "No incoming request" if self.incoming else "No outgoing request", "Heading.TLabel")
                line(self.page, "Turn on Offer memory to receive requests." if self.incoming
                     else "Choose a computer in Nearby to request memory.")
        if session:
            if not self.incoming and session["state"] in ("active", "testing"):
                self.provider.configure(text=hardware_summary(session.get("hardware")))
            self.status.configure(text=(
                f"{session['mib']} MiB  •  {session['seconds']} s duration"
                f"  •  {session['remaining']} s left\n"
                f"Allocated {session['used'] / MIB:.2f} MiB   •   Route {session['route']}"
            ))
            self.progress.configure(value=session["progress"])
            self.note.configure(text="\n".join(filter(None, (session["reason"], session["result"]))))

    def build(self, session, limit):
        key, state = session["id"], session["state"]
        heading = {"pending": "Review incoming request", "verify": "Verify this computer",
                   "waiting": "Waiting for a decision", "offer": "Review reduced offer",
                   "active": "Sharing now" if self.incoming else "Borrowing now",
                   "testing": "Running test"}.get(state, "Session")
        line(self.page, heading, "Heading.TLabel")
        compute = session.get("workload") == "moe"
        detail = work_name(session)
        if session.get("adaptive"):
            detail += " · adaptive"
        line(self.page, detail, "Quiet.TLabel")
        self.status = line(self.page)
        if state == "pending":
            line(self.page, "Approval shares your OS, architecture, thread count and total RAM rounded down "
                 "to whole GiB. CPU and GPU names stay local.", "Quiet.TLabel", wraplength=455)
        if not self.incoming and state in ("active", "testing"):
            self.provider = line(self.page, style="Quiet.TLabel", wraplength=455)
        verified = "Remembered" if session["known"] else "Compare on both screens"
        line(self.page, "Other computer's fingerprint   •   " + verified, "Quiet.TLabel")
        line(self.page, fingerprint(session["fingerprint"]), "Code.TLabel")
        checked = tk.BooleanVar(value=False)
        if state in ("verify", "pending") and not session["known"]:
            ttk.Checkbutton(self.page, text="I compared the other computer’s full fingerprint with its screen.",
                            variable=checked).pack(anchor="w", pady=4)
        checks = {}
        if compute and state in ("verify", "pending", "offer"):
            choices = row(self.page)
            for name, title in (("model", "Use model"), ("cpu", "Use CPU"), ("adaptive", "Move experts")):
                if name == "adaptive" and not session["adaptive"]:
                    continue
                checks[name] = tk.BooleanVar()
                ttk.Checkbutton(choices, text=title, variable=checks[name]).pack(side="left", padx=(0, 10))
        mib, secs = None, None
        if state == "pending":
            edit = row(self.page)
            mib = field(edit, "Offer MiB", min(limit, session["mib"]))
            secs = field(edit, "Seconds", session["seconds"])

        def approve(op):
            def send():
                cmd = decision(op, session, checked.get(), limit,
                               mib.get() if mib else None, secs.get() if secs else None,
                               **{name: value.get() for name, value in checks.items()})
                self.app.send(cmd, grant=cmd.get("mib", 0))
            self.app.try_action(send)

        actions = row(self.page)
        if state == "pending":
            button(actions, "Allow once", lambda: approve("allow"), "Primary.TButton")
        elif state == "verify":
            button(actions, "Confirm and request", lambda: approve("confirm"), "Primary.TButton")
        elif state == "offer":
            button(actions, "Accept offer", lambda: approve("accept"), "Primary.TButton")
        elif state == "active" and not self.incoming:
            button(actions, "Run benchmark" if compute else "Test memory", lambda: self.app.send({"op": "test", "id": key}), "Primary.TButton")
        close = "Stop sharing" if self.incoming else "Close session"
        if state in ("pending", "offer"):
            close = "Decline"
        if state in ("verify", "waiting", "testing"):
            close = "Cancel"
        button(actions, close, lambda: self.app.send({"op": "close", "id": key}))
        button(actions, "Block", lambda: self.app.send({"op": "block", "fingerprint": session["fingerprint"]}))
        if compute and not self.incoming and state == "active":
            line(self.page, "8 generated jobs for the local CPU and this provider", "Quiet.TLabel")
            schedule = row(self.page)
            ttk.Label(schedule, text="Goal").pack(side="left")
            ttk.Combobox(schedule, state="readonly", width=13, values=GOALS,
                         textvariable=self.goal).pack(side="left", padx=8)
            button(schedule, "Run scheduler", lambda: self.app.try_action(
                lambda: self.app.schedule(key, self.goal.get())))
        self.progress = ttk.Progressbar(self.page, maximum=100)
        if state == "testing":
            self.progress.pack(fill="x", pady=5)
            if compute:
                self.progress.configure(mode="indeterminate")
                self.progress.start()
        self.note = line(self.page, wraplength=480)


class Desktop:
    def __init__(self, root, agent, guard):
        self.root, self.agent, self.guard = root, agent, guard
        self.state = {}
        self.config = self.peer_rows = self.known_rows = None
        self.checked = set()
        self.blocked = ""
        self.alert_id = None
        self.diagnostics = None
        self.clear_alert = lambda: None
        self.ended = False

        root.title("Ramo")
        root.minsize(930, 690)
        root.geometry("1050x735")
        root.protocol("WM_DELETE_WINDOW", self.exit)
        style = ttk.Style(root)
        style.theme_use("clam")
        bg, ink, accent = "#F5F7F9", "#15313B", "#00695D"
        style.configure(".", font="TkDefaultFont", foreground=ink, background=bg)
        style.configure("Heading.TLabel", font=("TkDefaultFont", 14, "bold"))
        style.configure("Quiet.TLabel", foreground="#405F6B")
        style.configure("Code.TLabel", font="TkFixedFont", foreground=accent)
        style.configure("TButton", padding=(9, 6))
        style.configure("Primary.TButton", background=accent, foreground="white")
        style.map("Primary.TButton", background=[("active", "#00564D")])
        style.configure("TNotebook.Tab", padding=(12, 8))
        style.configure("Treeview", background="white", fieldbackground="white", rowheight=26)
        style.map("Treeview", background=[("selected", accent)], foreground=[("selected", "white")])
        style.configure("Treeview.Heading", padding=(5, 5))

        outer = ttk.Frame(root, padding=18)
        outer.pack(fill="both", expand=True)
        head = row(outer)
        self.alias = ttk.Label(head, text="Ramo", style="Heading.TLabel")
        self.alias.pack(side="left")
        self.summary = ttk.Label(head, text="Starting local agent…", style="Quiet.TLabel")
        self.summary.pack(side="left", padx=14)
        ttk.Button(head, text="Stop all", command=self.reset).pack(side="right")
        ttk.Button(head, text="Diagnostics", command=self.show_diagnostics).pack(side="right", padx=8)
        self.notice = ttk.Label(outer, text="", wraplength=820, padding=(0, 6), style="Quiet.TLabel")
        self.notice.pack(side="bottom", anchor="w", fill="x")
        ttk.Separator(outer).pack(side="bottom", fill="x", pady=(8, 0))

        left = ttk.Frame(outer, padding=(0, 6, 18, 0))
        left.pack(side="left", fill="y")
        line(left, "This computer's fingerprint", "Quiet.TLabel")
        self.identity = line(left, style="Code.TLabel", width=40)
        self.storage = line(left, style="Quiet.TLabel")
        self.hardware = line(left, style="Quiet.TLabel", wraplength=310)
        ttk.Separator(left).pack(fill="x", pady=8)
        line(left, "Trusted links", "Heading.TLabel")
        self.links = table(left, [("Use", 50), ("Link", 162), ("Port", 66)], 3)
        self.links.bind("<Double-1>", self.toggle)
        self.links.bind("<space>", self.toggle)
        self.links.bind("<<TreeviewSelect>>", self.show_address)
        self.link_address = line(left, "Select a link to see its local address.", "Quiet.TLabel", wraplength=310)
        button(row(left), "Toggle selected link", self.toggle)
        modes = row(left)
        self.browse, self.offer = tk.BooleanVar(), tk.BooleanVar()
        ttk.Checkbutton(modes, text="Browse nearby", variable=self.browse).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(modes, text="Offer memory", variable=self.offer).pack(side="left")
        prefs = row(left)
        self.limit = field(prefs, "Limit in MiB", 1024)
        button(prefs, "Apply", lambda: self.try_action(self.configure), "Primary.TButton")
        line(left, "Choose trusted links only. Offering publishes a temporary name. Applying changes ends all sessions.",
             "Quiet.TLabel", wraplength=310)

        self.tabs = ttk.Notebook(outer)
        self.tabs.pack(side="right", fill="both", expand=True, pady=(8, 0))
        self.pages = []
        for label in ("Nearby", "Pending", "Borrowing", "Devices"):
            page = ttk.Frame(self.tabs, padding=14)
            self.tabs.add(page, text=label)
            self.pages.append(page)
        self.incoming = SessionPane(self, self.pages[1], True)
        self.selection = ttk.Combobox(self.pages[2], state="readonly", width=48)
        self.selection.pack(fill="x", pady=(0, 6))
        self.selection.bind("<<ComboboxSelected>>", self.show_provider)
        self.provider_ids = []
        detail = ttk.Frame(self.pages[2])
        detail.pack(fill="both", expand=True)
        self.outgoing = SessionPane(self, detail, False)
        nearby = self.pages[0]
        line(nearby, "Nearby computers", "Heading.TLabel")
        line(nearby, "Names are unverified. Confirm the full fingerprints before sharing.", "Quiet.TLabel", wraplength=465)
        self.peers = table(nearby, [("Computer", 140), ("Links", 140), ("Status", 105)], 4)
        terms = row(nearby)
        self.mib = field(terms, "Request MiB", 256)
        self.seconds = field(terms, "Seconds", 600)
        modes = row(nearby)
        self.compute, self.adaptive = tk.BooleanVar(), tk.BooleanVar()
        ttk.Checkbutton(modes, text="Mini MoE v1 on both CPUs", variable=self.compute).pack(side="left")
        ttk.Checkbutton(modes, text="Adaptive placement", variable=self.adaptive).pack(side="left", padx=12)
        target = row(nearby)
        ttk.Label(target, text="Link").pack(side="left", padx=(0, 6))
        self.route = ttk.Combobox(target, state="readonly", width=15, values=["Automatic"])
        self.route.current(0)
        self.route.pack(side="left", padx=(0, 8))
        button(target, "Request memory", lambda: self.try_action(lambda: self.request(False)), "Primary.TButton")
        ttk.Separator(nearby).pack(fill="x", pady=10)
        line(nearby, "Enter address", "Heading.TLabel")
        line(nearby, "Choose a specific link above, then enter the other computer’s local address and port.",
             "Quiet.TLabel", wraplength=465)
        manual = row(nearby)
        self.address = field(manual, "IP", "", width=22)
        self.port = field(manual, "Port", "", width=6)
        button(manual, "Review", lambda: self.try_action(lambda: self.request(True)))

        people = self.pages[3]
        line(people, "Remembered and blocked computers", "Heading.TLabel", wraplength=450)
        self.known = table(people, [("Fingerprint prefix", 200), ("State", 120)], 6)
        self.known.bind("<<TreeviewSelect>>", self.show_identity)
        self.known_identity = line(people, style="Code.TLabel")
        line(people, "Forgetting removes the local record. Both actions end sessions with that computer.",
             "Quiet.TLabel", wraplength=450)
        actions = row(people)
        for op in ("forget", "block"):
            button(actions, op.capitalize(), lambda name=op: self.try_action(lambda: self.change_device(name)))

    def try_action(self, fn):
        try:
            fn()
        except ValueError as exc:
            messagebox.showwarning("Ramo", str(exc), parent=self.root)

    def show_address(self, _event=None):
        key = selected(self.links)
        link = next((item for item in self.state.get("links") or [] if item["id"] == key), None)
        text = f"Local address   {link['address']}" if link else "Select a link to see its local address."
        self.link_address.configure(text=text)

    def toggle(self, _event=None):
        key = selected(self.links)
        if key:
            self.checked.symmetric_difference_update([key])
            self.links.set(key, "Use", "Yes" if key in self.checked else "—")

    def configure(self):
        if (self.browse.get() or self.offer.get()) and not self.checked:
            raise ValueError("Select a trusted link before enabling discovery or offers.")
        cmd = dict(op="configure", browse=self.browse.get(), offer=self.offer.get(),
                   limit=number(self.limit.get(), 1024), links=sorted(self.checked))
        enabled = {link["id"] for link in self.state.get("links") or [] if link["enabled"]}
        if self.checked == enabled and all(self.state.get(k) == cmd[k] for k in ("browse", "offer", "limit")):
            return
        self.send(cmd)

    def request(self, manual):
        if len(providers(self.state)) >= 8 or self.state.get("connecting"):
            raise ValueError("Wait for review or close one of the eight providers.")
        route = self.route.get() if self.route.current() > 0 else ""
        cmd = dict(link=route, mib=number(self.mib.get(), 1024), seconds=number(self.seconds.get(), 600))
        if self.compute.get():
            if cmd["mib"] < 16:
                raise ValueError("This model needs at least 16 MiB.")
            cmd.update(workload="moe", model=True, cpu=True, adaptive=self.adaptive.get())
        elif self.adaptive.get():
            raise ValueError("Adaptive placement requires a model and CPU permission.")
        if manual:
            if not route or not self.address.get().strip():
                raise ValueError("Choose a specific enabled link and enter an IP address.")
            cmd.update(op="manual", address=self.address.get().strip(), port=number(self.port.get(), 65535))
        else:
            peer = next((p for p in self.peer_rows or [] if p["id"] == selected(self.peers)), None)
            if not peer or not peer["available"] or not peer["compatible"]:
                raise ValueError("Select a compatible, available computer.")
            if route and route not in peer["links"]:
                raise ValueError("Choose an available link for that computer.")
            cmd.update(op="request", peer=peer["id"])
        if self.send(cmd):
            self.tabs.select(2)

    def selected_provider(self):
        sessions = providers(self.state)
        index = self.selection.current()
        return sessions[index] if 0 <= index < len(sessions) else None

    def show_diagnostics(self):
        if self.diagnostics is None or not self.diagnostics.winfo_exists():
            self.diagnostics = Diagnostics(self.root)
        self.show_provider()
        if self.root.state() != "withdrawn":
            self.diagnostics.deiconify()
            self.diagnostics.lift()

    def show_provider(self, _event=None):
        selected = self.selected_provider()
        self.outgoing.render(selected, self.state.get("limit", 0))
        if self.diagnostics is not None and self.diagnostics.winfo_exists():
            self.diagnostics.render(self.state.get("hardware") or {}, selected, self.selection.current())

    def schedule(self, key, goal):
        selected = self.selected_provider()
        if not selected or selected["id"] != key:
            raise ValueError("This provider is no longer selected.")
        self.send(schedule_command(selected, goal))

    def render_providers(self):
        sessions = providers(self.state)
        previous = self.selection.current()
        old = self.provider_ids[previous] if 0 <= previous < len(self.provider_ids) else None
        new_ids = [s["id"] for s in sessions]
        fresh = [key for key in new_ids if key not in self.provider_ids]
        focus = fresh[-1] if fresh else old
        self.provider_ids = new_ids
        labels = [f"{i + 1} · {s['fingerprint'][:12]} · {s['mib']} MiB · {s['state']}"
                  for i, s in enumerate(sessions)]
        self.selection.configure(values=labels)
        if sessions:
            self.selection.current(new_ids.index(focus) if focus in new_ids else 0)
        else:
            self.selection.set("")
        self.show_provider()
        total = sum(s["mib"] for s in sessions
                    if s["state"] in ("active", "testing") and s.get("workload") != "moe")
        self.tabs.tab(2, text=f"Borrowing ({len(sessions)}) · {total} MiB" if sessions else "Borrowing")

    def show_identity(self, _event=None):
        key = selected(self.known)
        self.known_identity.configure(text=fingerprint(key) if key else "")

    def change_device(self, op):
        key = selected(self.known)
        if not key:
            raise ValueError("Select a computer first.")
        self.send(dict(op=op, fingerprint=key))

    def reset(self):
        self.config = None
        self.send({"op": "reset"})

    def check(self, grant=0):
        reason = self.guard.check(grant)
        if reason and not self.blocked:
            self.reset()
        self.blocked = reason
        if reason:
            self.notice.configure(text=reason + " Sharing stopped. Reapply settings when ready.")
        return not reason

    def send(self, command, grant=0):
        if self.ended:
            return False
        if command["op"] not in ("close", "reset", "block") and not self.check(grant):
            return False
        try:
            self.agent.send(command)
            return True
        except BrokenPipeError:
            self.failed()
            return False

    def render(self, state):
        self.state = state
        self.alias.configure(text=state["alias"])
        self.identity.configure(text=fingerprint(state["fingerprint"]))
        self.storage.configure(text="Saved device identity" if state["persistent"] else "Temporary identity for this launch")
        self.hardware.configure(text=hardware_summary(state.get("hardware")))
        self.summary.configure(text="  •  ".join((
            "Browsing" if state["browse"] else "Browsing off",
            "Offering" if state["offer"] else "Offering off", f"{state['limit']} MiB limit")))
        links = state["links"] or []
        config = (links, state["browse"], state["offer"], state["limit"])
        if self.config != config:
            self.config = config
            self.browse.set(state["browse"])
            self.offer.set(state["offer"])
            self.limit.set(state["limit"])
            self.checked = {l["id"] for l in links if l["enabled"]}
            replace_rows(self.links, [(l["id"], (
                "Yes" if l["enabled"] else "—", l["title"], l["port"] or "—")) for l in links])
            self.show_address()
            self.route.configure(values=["Automatic"] + sorted(self.checked))
            if self.route.get() not in self.checked:
                self.route.current(0)
        if self.peer_rows != (state["peers"] or []):
            self.peer_rows = state["peers"] or []
            replace_rows(self.peers, [(p["id"], (
                p["name"], ", ".join(p["links"] or []),
                "Incompatible" if not p["compatible"] else "Available" if p["available"] else "Offline"
            )) for p in self.peer_rows])
        if self.known_rows != (state["known"] or []):
            self.known_rows = state["known"] or []
            replace_rows(self.known, [(p["fingerprint"], (
                p["fingerprint"][:20], "Blocked" if p["blocked"] else "Remembered"
            )) for p in self.known_rows])
            self.show_identity()
        self.incoming.render(state["incoming"], state["limit"])
        self.render_providers()
        incoming = state["incoming"]
        pending = incoming and incoming["state"] == "pending"
        self.tabs.tab(1, text="Pending (1)" if pending else "Sharing" if incoming else "Pending")
        next_id = incoming["id"] if pending else None
        if self.alert_id != next_id:
            self.clear_alert()
            self.alert_id = next_id
            self.clear_alert = alert(self.root.winfo_id()) if next_id and not self.blocked else lambda: None
        if not self.blocked:
            self.notice.configure(text=state["notice"] or "Memory access always requires approval.")

    def watch(self):
        if not self.ended:
            self.check()
            self.root.after(1000, self.watch)

    def poll(self):
        if self.ended:
            return
        if self.agent.closed.is_set():
            self.failed()
            return
        try:
            for _ in range(32):
                self.render(self.agent.updates.get_nowait())
        except queue.Empty:
            pass
        except (ValueError, KeyError, TypeError, tk.TclError):
            self.failed()
            return
        self.root.after(80, self.poll)

    def failed(self):
        self.ended = True
        self.clear_alert()
        self.agent.close()
        self.summary.configure(text="Agent stopped")
        self.notice.configure(text="The local agent stopped. Close and reopen Ramo.")
        self.state = {"limit": 0}
        self.selection.configure(values=[], state="disabled")
        self.incoming.render(None, 0)
        self.show_provider()

    def exit(self):
        self.ended = True
        self.clear_alert()
        self.agent.close()
        self.root.destroy()


def main():
    root = tk.Tk()
    if sys.argv[1:] == ["--ui-smoke"]:
        root.withdraw()
        from smoke import run
        run(root, Desktop)
        root.destroy()
        return
    try:
        agent = Agent()
    except OSError:
        messagebox.showerror("Ramo", "Could not start the local agent. Check the application files.")
        root.destroy()
        raise SystemExit(1)
    try:
        app = Desktop(root, agent, Guard())
        root.report_callback_exception = lambda *_: app.failed()
        app.poll()
        app.watch()
        root.mainloop()
    finally:
        agent.close()


if __name__ == "__main__":
    main()
