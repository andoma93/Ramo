"""Ramo desktop shell for Windows and Linux. The agent owns every network decision."""

import queue
import sys
import tkinter as tk
from pathlib import Path
from tkinter import font, ttk, messagebox
from uuid import uuid4

from cluster import Meter, memory_size, overview, providers
from engine import MAX_MIB, Agent, Budget, decision, fingerprint, number, reconnect_confirmation
from guard import Guard, MIB, alert
from radeon import RadeonCard


def line(parent, text="", style="TLabel", **options):
    label = ttk.Label(parent, text=text, style=style, **options)
    label.pack(anchor="w", fill="x", pady=2)
    return label


def row(parent):
    frame = ttk.Frame(parent)
    frame.pack(fill="x", pady=3)
    return frame


def button(parent, text, command, style="TButton"):
    item = ttk.Button(parent, text=text, command=command, style=style, width=0)
    item.pack(side="left", padx=(0, 6), pady=2)
    return item


def field(parent, label, initial, width=6):
    ttk.Label(parent, text=label).pack(side="left", padx=(0, 5))
    value = tk.StringVar(value=str(initial))
    ttk.Entry(parent, textvariable=value, width=width).pack(side="left", padx=(0, 12))
    return value


class MemoryControl(ttk.Frame):
    """Keep the text entry authoritative when the live slider range changes."""

    def __init__(self, parent, label, initial, *, request=False, seconds=None):
        super().__init__(parent)
        self.pack(fill="x", pady=2)
        self.edit = row(self)
        self.value = field(self.edit, label, initial)
        self.seconds = field(self.edit, "Seconds", seconds) if seconds is not None else None
        self.request = request
        self.approvals = []
        self.position = tk.DoubleVar()
        self.slider = ttk.Scale(self, orient="horizontal", variable=self.position, command=self.drag)
        self.slider.pack(fill="x")
        if not request:
            self.suggest = button(self.edit, "Suggest", self.use_suggestion)
            self.risk = line(self, style="Quiet.TLabel")
            self.details = line(self, style="Quiet.TLabel")
        self.trace = self.value.trace_add("write", self.refresh)
        self.update_budget(Budget())

    def destroy(self):
        self.value.trace_remove("write", self.trace)
        super().destroy()

    def update_budget(self, budget, ceiling=MAX_MIB, minimum=1):
        self.budget = budget
        self.minimum = minimum
        self.ceiling = min(ceiling, MAX_MIB)
        self.maximum = min(self.ceiling, budget.maximum) if not self.request else MAX_MIB
        self.slider.configure(from_=minimum, to=max(minimum + 1, self.maximum))
        self.slider.state(["!disabled" if self.maximum > minimum else "disabled"])
        if not self.request:
            self.suggestion = min(self.maximum, budget.recommended)
            self.suggest.state(["!disabled" if self.suggestion >= minimum else "disabled"])
            if self.maximum >= minimum:
                reserve = f"Host reserve {budget.reserve} MiB"
                text = f"Max {self.maximum} MiB  ·  {reserve}"
            elif budget.reserve:
                text = f"No grant  ·  Host reserve {budget.reserve} MiB"
            else:
                text = "No grant available. Check Diagnostics."
            self.details.configure(text=text)
        self.refresh()

    def drag(self, value):
        amount = max(self.minimum, min(round(float(value)), self.maximum))
        self.value.set(str(amount))

    def use_suggestion(self):
        if self.suggestion >= self.minimum:
            self.value.set(str(self.suggestion))

    def refresh(self, *_):
        try:
            amount = number(self.value.get(), self.ceiling)
        except ValueError:
            amount = 0
        self.position.set(max(self.minimum, min(amount, self.maximum)))
        if self.request:
            return
        valid = self.minimum <= amount <= self.maximum
        risk = self.budget.risk(amount)
        if self.maximum < self.minimum:
            risk = "Unavailable"
        elif amount < self.minimum:
            risk = f"Use {self.minimum}–{self.ceiling} MiB"
        text = f"{risk}  ·  Suggested {self.suggestion} MiB" if self.suggestion >= self.minimum else risk
        style = {"Low risk": "Low", "Moderate risk": "Moderate"}.get(risk, "High")
        self.risk.configure(text=text, style=style + ".TLabel")
        for action, permitted in self.approvals:
            action.state(["!disabled" if permitted and valid else "disabled"])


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


def peer_row(peer):
    """Display the agent's discovery hints without turning them into identity claims."""
    system = peer.get("os") or "—"
    if peer.get("os") and peer.get("osVersion"):
        system += " " + peer["osVersion"]
    version = peer.get("protocolVersion")
    compatible = peer.get("compatible")
    status = "Compatible" if compatible is True else "Incompatible" if compatible is False else "Unknown"
    protocol = f"v{version} · {status}" if version else status
    links = ", ".join(peer.get("links") or []) if peer.get("available") is True else "Offline"
    return peer["id"], (peer["name"], peer.get("appVersion") or "—", system, protocol, links)


def work_name(session):
    return {"": "Synthetic memory test", "blocks": "SDK application data",
            "moe": "Ramo Mini MoE v1 · CPU only",
            "catalog": "DeepSeek V2 Lite · AMD GPU"}.get(session.get("workload", ""), "Unsupported workload")


TRUST_SCOPE = ("While Offer memory is on, this computer can use all supported Ramo workloads "
               "without another prompt, including RAM, CPU and adaptive expert placement. "
               "GPU inference also requires enabling the model locally. "
               "This applies on every link you enable, up to your current limit and live memory budget. "
               "It can request sessions with no time limit. Trust covers the app and any SDK tools "
               "using this fingerprint.")


def trust_prompt(key, current=""):
    return (f"{fingerprint(key)}\n\n{current}{TRUST_SCOPE}\n\n"
            "Trust replaces any saved limits for this identity and survives restarts. "
            "Turning off Offer memory pauses access. "
            "To remove it, choose Devices → Revoke access.")


def access_summary(access):
    if access.get("trusted"):
        return "Trusted until revoked. " + TRUST_SCOPE
    detail = work_name(access)
    if access.get("workload") == "moe":
        detail += " · adaptive " + ("on" if access["adaptive"] else "off")
    return (f"{detail}\nLink {access['link']}  ·  Up to {access['mib']} MiB and {access['seconds']} s per grant")


def permission_prompt(session, command):
    source = ("An SDK tool sent this request. Older tools may use a different fingerprint.\n\n"
              if session.get("caller") == "sdk" else "")
    if command.get("trust"):
        duration = ("No time limit" if session.get("requestedUnlimited")
                    else f"{command['seconds']} s")
        return trust_prompt(session["fingerprint"], source + f"This request · {work_name(session)} · "
                            f"{command['mib']} MiB · {duration}\n\n")
    access = dict(command, link=session["route"])
    return (f"{fingerprint(session['fingerprint'])}\n\n{source}{access_summary(access)}\n\n"
            "While offering is on, this identity can repeat matching requests without another prompt. "
            "This replaces any saved permission for the device. Stop sharing ends only the current grant. "
            "Choose Devices → Revoke access to remove this permission.")


GOALS = ("Speed", "Capacity", "Throughput")


def schedule_command(session, goal):
    if (not session or session.get("state") != "active" or session.get("workload") != "moe"
            or type(session.get("adaptive")) is not bool or goal not in GOALS):
        raise ValueError("Select an active CPU grant and a scheduling goal.")
    return dict(op="schedule", id=session["id"], goal=goal.lower(), workload="moe",
                cpu=True, model=True, adaptive=session["adaptive"])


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


class ClusterWindow(tk.Toplevel):
    """Live view of the same snapshots as the main window, with no agent commands."""

    def __init__(self, root):
        super().__init__(root)
        self.transient(root)
        self.title("Ramo cluster")
        self.bind("<Escape>", lambda _: self.destroy())
        body = ttk.Frame(self, padding=14)
        body.pack(fill="both", expand=True)
        head = ttk.Frame(body, padding=(14, 10), style="Header.TFrame")
        head.pack(fill="x")
        ttk.Label(head, text="Cluster", style="Brand.TLabel").pack(side="left")
        self.connections = ttk.Label(head, style="Header.TLabel")
        self.connections.pack(side="right")
        band = ttk.Frame(body)
        band.pack(fill="x", pady=10)
        self.meters = []
        for i, caption in enumerate(("Local RAM estimate", "Borrowed storage", "Shared storage")):
            band.columnconfigure(i, weight=1, uniform="meters")
            panel = ttk.Frame(band, style="Meter.TFrame", padding=(12, 8))
            panel.grid(row=0, column=i, sticky="nsew", padx=5 if i == 1 else 0)
            line(panel, caption, "Meter.TLabel")
            value = line(panel, style="Figure.TLabel")
            bar = ttk.Progressbar(panel, maximum=100, style="Usage.Horizontal.TProgressbar")
            bar.pack(fill="x", pady=5)
            note = line(panel, style="Meter.TLabel")
            self.meters.append((value, bar, note))
        line(body, "This computer", "Heading.TLabel")
        self.compute = line(body, "\n\n", style="Quiet.TLabel", wraplength=870)
        ttk.Separator(body).pack(fill="x", pady=6)
        line(body, "Active grants", "Heading.TLabel")
        self.workloads = line(body, style="Quiet.TLabel")
        self.sessions = table(body, [("Direction", 106), ("Peer prefix", 110), ("Workload", 129),
                                     ("State", 74), ("Grant MiB", 94), ("Used MiB", 94),
                                     ("Route", 120), ("RTT ms", 83), ("MiB/s", 79)], 5)
        self.sessions.master.pack_configure(fill="both", expand=True)
        self.empty = ttk.Label(self.sessions, background="white", style="Quiet.TLabel")
        self.rows = ()
        line(body, "Used MiB shows allocated storage. Worker RSS is local resident memory. Peer RAM load is unavailable.",
             "Quiet.TLabel", wraplength=870)
        line(body, "Route tests measure median RTT and two-way throughput. A dash means no reading.",
             "Quiet.TLabel", wraplength=870)
        button(row(body), "Close", self.destroy)
        self.update_idletasks()
        self.minsize(self.winfo_reqwidth(), self.winfo_reqheight())

    def render(self, snapshot, status=""):
        view = overview(snapshot) if snapshot else None
        self.connections.configure(text=view.connections if view else status)
        self.compute.configure(text=view.compute if view else "Local measurements unavailable")
        self.workloads.configure(text=view.workloads if view else "Session details unavailable")
        readings = view.meters if view else (Meter("—", "Unavailable"),) * 3
        for (value, bar, note), reading in zip(self.meters, readings):
            value.configure(text=reading.value)
            bar.configure(value=reading.percent or 0)
            note.configure(text=reading.note)
        rows = view.rows if view else ()
        if rows != self.rows:
            if self.sessions.get_children() != tuple(key for key, _ in rows):
                replace_rows(self.sessions, rows)
            else:
                for key, cells in rows:
                    self.sessions.item(key, values=cells)
            self.rows = rows
        if rows:
            self.empty.place_forget()
        else:
            self.empty.configure(text="No active grants" if view else status)
            self.empty.place(relx=.5, rely=.59, anchor="center")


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

    def render(self, hardware, provider, index, budget):
        self.local.configure(text=f"{hardware_summary(hardware)}  ·  Available RAM estimate "
                                  f"{memory_size(hardware.get('availableMiB'))}")
        ready = f"RAM budget {budget.maximum} MiB" if budget.maximum else "RAM grant unavailable"
        if budget.reserve:
            ready += f"   ·   Host reserve {budget.reserve} MiB"
        cpu = ("Mini MoE CPU budget available" if budget.maximum >= 16
               else "Mini MoE CPU grants need at least 16 MiB")
        self.labels.configure(text=f"CPU   {hardware.get('cpu') or 'Unknown'}\n"
                              f"Display   {hardware.get('gpu') or 'Unknown'}\n{ready}\n{cpu}\n"
                              "Use Test memory or Run benchmark on an approved grant to verify execution. "
                              "Device names are local OS labels. This desktop does not test or enable GPU execution.")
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
        fields = ("id", "state", "fingerprint", "known", "mib", "seconds", "workload", "adaptive",
                  "automatic", "trusted", "unlimited", "requestedUnlimited", "caller")
        signature = tuple(session.get(k) for k in fields) if session else ()
        if session and session["state"] == "pending":
            signature += (session["route"], self.app.state["persistent"], self.app.access_error, limit)
        elif session and self.incoming:
            signature += (bool(self.app.saved_permission(session["fingerprint"])),)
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
            if session["state"] == "pending":
                self.amount.update_budget(self.app.budget, min(limit, session["mib"]),
                                          16 if session.get("workload") == "moe" else 1)
            if not self.incoming and session["state"] in ("active", "testing"):
                self.provider.configure(text=hardware_summary(session.get("hardware")))
            rss = session.get("workerRSSBytes")
            resident = (f"   •   Worker resident {rss / MIB:.1f} MiB"
                        if self.incoming and session["state"] in ("active", "testing")
                        and type(rss) is int and 0 < rss < 2**63 else "")
            if session.get("unlimited") and session["state"] == "offer":
                duration = f"No time limit if accepted  •  {session['remaining']} s to review"
            elif session.get("unlimited"):
                duration = "No time limit"
            elif (session.get("requestedUnlimited") and session["state"] in ("pending", "verify")
                  and session.get("caller") != "temporary"):
                duration = f"No time limit if trusted  •  Otherwise {session['seconds']} s"
            else:
                duration = f"{session['seconds']} s duration  •  {session['remaining']} s left"
            info = f"{session['mib']} MiB  •  {duration}"
            if session["state"] == "pending":
                if session.get("requestedUnlimited") and session.get("caller") != "temporary":
                    info += f"  •  {session['remaining']} s to review"
                info += f"  •  {session['route']}"
            else:
                info += f"\nAllocated {session['used'] / MIB:.2f} MiB   •   Route {session['route']}{resident}"
            self.status.configure(text=info, wraplength=800)
            self.progress.configure(value=session["progress"])
            self.note.configure(text="\n".join(filter(None, (session["reason"], session["result"]))))

    def build(self, session, limit):
        key, state = session["id"], session["state"]
        if state == "verify" and key == self.app.confirming:
            # Do not flash a second confirmation button while the agent acknowledges the first.
            state = "waiting"
        heading = {"pending": "Review incoming request", "verify": "Verify this computer",
                   "waiting": "Waiting for a decision", "offer": "Review reduced offer",
                   "active": "Sharing now" if self.incoming else "Borrowing now",
                   "testing": "Running test"}.get(state, "Session")
        line(self.page, heading, "Heading.TLabel")
        compute = session.get("workload") == "moe"
        detail = work_name(session)
        if session.get("adaptive"):
            detail += " · adaptive"
        if session.get("trusted"):
            detail += " · Trusted computer"
        elif session.get("automatic"):
            detail += " · Approved by saved permission"
        if self.incoming:
            detail += {"temporary": " · Temporary identity", "sdk": " · SDK request",
                       "desktop": " · Saved app identity"}.get(session.get("caller"), "")
        line(self.page, detail, "Quiet.TLabel", wraplength=480)
        self.status = line(self.page)
        if state == "pending":
            line(self.page, "Approval shares your OS, architecture, thread count and total RAM rounded down "
                 "to whole GiB. CPU and GPU names stay local.", "Quiet.TLabel", wraplength=760)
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
        if state == "pending":
            maximum = min(limit, session["mib"])
            self.amount = MemoryControl(self.page, "Offer MiB", min(maximum, self.app.budget.maximum or maximum),
                                        seconds=session["seconds"])

        def approve(op, remember=False, trust=False):
            def send():
                offer = self.amount if op == "allow" else None
                cmd = decision(op, session, checked.get(), min(limit, self.app.budget.maximum),
                               offer.value.get() if offer else None, offer.seconds.get() if offer else None,
                               remember=remember, trust=trust, persistent=self.app.state["persistent"],
                               **{name: value.get() for name, value in checks.items()})
                title = "Trust this computer until revoked?" if trust else "Save these limits until revoked?"
                if remember and not messagebox.askyesno(title, permission_prompt(session, cmd),
                                                        default=messagebox.NO, parent=self.app.root):
                    return
                if offer:
                    self.app.approve(session, cmd)
                else:
                    self.app.send(cmd)
            self.app.try_action(send)

        if compute and not self.incoming and state == "active":
            options = row(self.page)
            ttk.Label(options, text="Benchmark repetitions").pack(side="left")
            if key not in self.app.repetitions:
                self.app.repetitions[key] = tk.StringVar(value="3")
            ttk.Combobox(options, state="readonly", width=4, values=tuple(range(1, 21)),
                         textvariable=self.app.repetitions[key]).pack(side="left", padx=8)
        actions = row(self.page)
        if state == "pending":
            once = button(actions, "Allow once", lambda: approve("allow"), "Primary.TButton")
            remember = button(actions, "Save limits…", lambda: approve("allow", remember=True))
            trust = button(actions, "Trust computer…", lambda: approve("allow", remember=True, trust=True))
            supported = session.get("workload", "") in ("", "moe", "blocks")
            temporary = session.get("caller") == "temporary"
            ongoing = (self.app.state["persistent"] and bool(session["route"])
                       and not self.app.access_error and not temporary)
            self.amount.approvals = [(once, supported), (remember, supported and ongoing),
                                     (trust, supported and ongoing)]
            if temporary:
                line(self.page, "Allow once only. To save access, reconnect with a persistent identity.",
                     "Quiet.TLabel", wraplength=455)
            elif self.app.access_error:
                line(self.page, "Ongoing access is suspended. Review saved permissions in Devices.", "Quiet.TLabel")
            elif not ongoing:
                line(self.page, "Ongoing access needs a saved local identity and a verified link.", "Quiet.TLabel")
            elif session.get("requestedUnlimited"):
                line(self.page, "Trust computer removes the timer, even on a smaller offer.",
                     "Quiet.TLabel", wraplength=455)
        elif state == "verify":
            button(actions, "Confirm and request", lambda: approve("confirm"), "Primary.TButton")
        elif state == "offer":
            button(actions, "Accept offer", lambda: approve("accept"), "Primary.TButton")
        elif state == "active" and not self.incoming:
            button(actions, "Run benchmark" if compute else "Test memory",
                   lambda: self.app.try_action(lambda: self.app.run_test(key)), "Primary.TButton")
        close = "Stop sharing" if self.incoming else "Close session"
        if state in ("pending", "offer"):
            close = "Decline"
        if state in ("verify", "waiting", "testing"):
            close = "Cancel"
        button(actions, close, lambda: self.app.send({"op": "close", "id": key}))
        button(actions, "Block", lambda: self.app.send({"op": "block", "fingerprint": session["fingerprint"]}))
        if self.incoming and state != "pending" and self.app.saved_permission(session["fingerprint"]):
            button(actions, "Revoke access", lambda: self.app.send(
                {"op": "revokeAccess", "fingerprint": session["fingerprint"]}))
            line(self.page, "Stop sharing ends this grant. Revoke access also removes the saved permission.",
                 "Quiet.TLabel", wraplength=455)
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


def offer_action(snapshot):
    """Offer changes only the role. Never apply hidden draft settings."""
    active = sorted(link["id"] for link in snapshot.get("links") or [] if link["enabled"])
    if not active:
        return None
    return dict(op="configure", saveSettings=True, browse=snapshot["browse"],
                offer=not snapshot["offer"], limit=number(snapshot["limit"], MAX_MIB), links=active)


class ScrollPage(ttk.Frame):
    """Keep long reviews usable at small display sizes and large text scales."""

    def __init__(self, notebook):
        super().__init__(notebook)
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0,
                                background=ttk.Style(self).lookup("TFrame", "background"))
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.content = ttk.Frame(self.canvas, padding=(16, 14))
        self.item = self.canvas.create_window(0, 0, window=self.content, anchor="nw")
        self.canvas.bind("<Configure>", self.layout)
        self.content.bind("<Configure>", self.layout)
        # Bind to this window only. Child trees and combo boxes handle their own scrolling.
        root = self.winfo_toplevel()
        for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            root.bind(event, self.wheel, add="+")
        root.bind("<FocusIn>", self.reveal, add="+")

    def layout(self, _event):
        width = self.canvas.winfo_width()
        height = self.content.winfo_reqheight()
        self.canvas.itemconfigure(self.item, width=width)
        self.canvas.configure(scrollregion=(0, 0, width, height))
        if height > self.canvas.winfo_height():
            if not self.bar.winfo_manager():
                self.bar.pack(side="right", fill="y")
        elif self.bar.winfo_manager():
            self.canvas.yview_moveto(0)
            self.bar.pack_forget()

    def wheel(self, event):
        if (self.bar.winfo_ismapped() and str(event.widget).startswith(str(self) + ".")
                and not isinstance(event.widget, (ttk.Treeview, ttk.Combobox, ttk.Scale))):
            down = event.num == 5 or event.num != 4 and event.delta < 0
            self.canvas.yview_scroll(1 if down else -1, "units")

    def reveal(self, event):
        if self.bar.winfo_ismapped() and str(event.widget).startswith(str(self.content) + "."):
            top = event.widget.winfo_rooty() - self.canvas.winfo_rooty()
            bottom = top + event.widget.winfo_height() - self.canvas.winfo_height()
            if top < 0 or bottom > 0:
                position = self.canvas.canvasy(0) + (top - 5 if top < 0 else bottom + 5)
                self.canvas.yview_moveto(position / self.content.winfo_reqheight())


class Desktop:
    def __init__(self, root, agent, guard):
        self.root, self.agent, self.guard = root, agent, guard
        self.state = {}
        self.budget = Budget()
        self.config = self.peer_rows = self.known_rows = None
        self.pending_request = None
        self.confirming = None
        self.config_id = 0
        self.awaiting = ""
        self.access_error = ""
        self.checked = set()
        self.blocked = ""
        self.alert_id = None
        self.diagnostics = None
        self.cluster = None
        self.clear_alert = lambda: None
        self.ended = False

        root.title("Ramo")
        root.minsize(900, 520)
        width = min(980, root.winfo_screenwidth() - 40)
        height = min(660, root.winfo_screenheight() - 100)
        root.geometry(f"{width}x{height}")
        root.protocol("WM_DELETE_WINDOW", self.exit)
        style = ttk.Style(root)
        style.theme_use("clam")
        assets = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1])) / "brand"
        self.mark = tk.PhotoImage(master=root, file=str(assets / "Mark.png")).subsample(4)
        if sys.platform == "win32":
            root.iconbitmap(default=str(assets / "Ramo.ico"))
        else:
            self.icon = tk.PhotoImage(master=root, file=str(assets / "Ramo.png")).subsample(4)
            root.iconphoto(True, self.icon, self.mark)
        bg, ink, accent = "#F6F9F6", "#103B33", "#087B64"
        pale, mint = "#E6F8EF", "#81F6C4"
        default = font.nametofont("TkDefaultFont", root=root)
        if sys.platform == "win32":
            default.configure(family="Segoe UI")
        family = default.actual("family")
        style.configure(".", font="TkDefaultFont", foreground=ink, background=bg,
                        bordercolor="#BCD2C7", focuscolor=accent)
        style.configure("Header.TFrame", background=ink)
        style.configure("Header.TLabel", background=ink, foreground=pale)
        style.configure("Brand.TLabel", background=ink, foreground=mint, font=(family, 17, "bold"))
        style.configure("Heading.TLabel", font=(family, 14, "bold"))
        style.configure("Meter.TFrame", background=pale)
        style.configure("Meter.TLabel", background=pale)
        style.configure("Figure.TLabel", background=pale, font=(family, 14, "bold"))
        style.configure("Usage.Horizontal.TProgressbar", troughcolor="white", background=accent,
                        lightcolor=accent, darkcolor=accent, thickness=8)
        style.configure("Quiet.TLabel", foreground="#44645D")
        style.configure("Low.TLabel", foreground=accent)
        style.configure("Moderate.TLabel", foreground="#815000")
        style.configure("High.TLabel", foreground="#9F2424")
        style.configure("Code.TLabel", font="TkFixedFont", foreground=accent)
        style.configure("TButton", padding=(8, 6), background="white", lightcolor="white", darkcolor="white")
        style.map("TButton", background=[("disabled", bg), ("pressed", mint), ("active", pale)])
        style.configure("Primary.TButton", background=accent, foreground="white", lightcolor=accent,
                        darkcolor=accent, bordercolor=accent, focuscolor=mint)
        style.map("Primary.TButton", background=[("disabled", "#D5E4DD"), ("active", ink)],
                  foreground=[("disabled", "#48615B")])
        style.configure("TNotebook.Tab", padding=(11, 7))
        style.map("TNotebook.Tab", background=[("selected", pale), ("active", "white")],
                  foreground=[("selected", accent)])
        style.configure("Horizontal.TScale", troughcolor=pale, background=accent)
        style.configure("Horizontal.TProgressbar", troughcolor=pale, background=accent)
        style.map("TCheckbutton", background=[("active", pale)])
        style.configure("Treeview", background="white", fieldbackground="white", rowheight=26)
        style.map("Treeview", background=[("selected", accent)], foreground=[("selected", "white")])
        style.configure("Treeview.Heading", padding=(5, 5), background=pale)

        outer = ttk.Frame(root, padding=12)
        outer.pack(fill="both", expand=True)
        head = ttk.Frame(outer, padding=(8, 6), style="Header.TFrame")
        head.pack(fill="x", pady=(0, 4))
        ttk.Label(head, text=" Ramo", image=self.mark, compound="left", style="Brand.TLabel").pack(side="left")
        self.alias = ttk.Label(head, text="", style="Header.TLabel", padding=(6, 0))
        self.alias.pack(side="left")
        ttk.Button(head, text="Stop all", command=self.reset).pack(side="right")
        ttk.Button(head, text="Cluster", command=self.show_cluster).pack(side="right", padx=8)
        self.show_key = ttk.Button(head, text="My fingerprint…", command=self.show_fingerprint)
        self.show_key.pack(side="right")
        self.show_key.state(["disabled"])
        self.summary = ttk.Label(head, text="Starting local agent…", style="Header.TLabel")
        self.summary.pack(side="left", padx=12)
        self.notice = ttk.Label(outer, text="", wraplength=820, padding=(0, 6), style="Quiet.TLabel")
        self.notice.pack(side="bottom", anchor="w", fill="x")
        ttk.Separator(outer).pack(side="bottom", fill="x", pady=(8, 0))

        self.tabs = ttk.Notebook(outer)
        self.tabs.pack(fill="both", expand=True, pady=(8, 0))
        self.pages = []
        for label in ("Nearby", "Pending", "Borrowing", "Devices", "Settings"):
            page = ScrollPage(self.tabs)
            self.tabs.add(page, text=label)
            self.pages.append(page.content)
        # Bring review and session pages into the tab order only when there is work.
        self.tabs.hide(1)
        self.tabs.hide(2)
        self.tabs.enable_traversal()

        settings = self.pages[4]
        networks = ttk.Frame(settings, padding=(0, 0, 18, 0))
        networks.grid(row=0, column=0, sticky="nsew")
        limits = ttk.Frame(settings, padding=(18, 0, 0, 0))
        limits.grid(row=0, column=1, sticky="nsew")
        for i in range(2):
            settings.columnconfigure(i, weight=1, uniform="settings")
        line(networks, "Networks", "Heading.TLabel")
        modes = row(networks)
        self.browse, self.offer = tk.BooleanVar(), tk.BooleanVar()
        browse = ttk.Checkbutton(modes, text="Browse nearby", variable=self.browse)
        browse.pack(side="left", padx=(0, 12))
        offer = ttk.Checkbutton(modes, text="Offer memory", variable=self.offer)
        offer.pack(side="left")
        self.links = table(networks, [("Use", 55), ("Link", 185), ("Port", 75)], 3)
        self.links.bind("<Double-1>", self.toggle)
        self.links.bind("<space>", self.toggle)
        self.links.bind("<<TreeviewSelect>>", self.show_address)
        links = row(networks)
        toggle = button(links, "Toggle selected link", self.toggle)
        self.add_local = button(links, "Select local networks", self.select_local)
        self.link_address = line(networks, style="Quiet.TLabel", wraplength=370)
        line(networks, "Offer only on trusted networks. Nearby devices can see your temporary name, "
             "Ramo and protocol versions and OS details.", "Quiet.TLabel", wraplength=370)
        line(limits, "Sharing limit", "Heading.TLabel")
        self.sharing = MemoryControl(limits, "Limit MiB", 1024)
        self.limit = self.sharing.value
        self.hardware = line(limits, style="Quiet.TLabel", wraplength=370)
        button(row(limits), "Diagnostics", self.show_diagnostics)
        self.radeon = RadeonCard(limits, self)
        footer = ttk.Frame(settings)
        footer.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(14, 0))
        ttk.Separator(footer).pack(fill="x", pady=6)
        self.preference_hint = line(footer, style="Quiet.TLabel", wraplength=770)
        apply = button(row(footer), "Apply", lambda: self.try_action(self.configure), "Primary.TButton")

        self.incoming = SessionPane(self, self.pages[1], True)
        self.selection = ttk.Combobox(self.pages[2], state="readonly", width=48)
        self.selection.pack(fill="x", pady=(0, 6))
        self.selection.bind("<<ComboboxSelected>>", self.show_provider)
        self.provider_ids = []
        self.repetitions = {}
        detail = ttk.Frame(self.pages[2])
        detail.pack(fill="both", expand=True)
        self.outgoing = SessionPane(self, detail, False)
        home = self.pages[0]
        self.review = ttk.Button(home, text="Review incoming request", command=lambda: self.tabs.select(1),
                                 style="Primary.TButton")
        self.columns = ttk.Frame(home)
        self.columns.pack(fill="x")
        share = ttk.Frame(self.columns, padding=(16, 14), style="Meter.TFrame")
        share.grid(row=0, column=0, sticky="new", padx=(0, 18))
        self.columns.columnconfigure(0, minsize=270)
        self.columns.columnconfigure(1, weight=1)
        self.offer_heading = line(share, "This computer", "Figure.TLabel")
        self.capacity = line(share, style="Meter.TLabel", wraplength=210)
        self.meter = ttk.Progressbar(share, maximum=100, style="Usage.Horizontal.TProgressbar")
        self.meter.pack(fill="x", pady=(6, 8))
        self.capacity_note = line(share, style="Meter.TLabel", wraplength=210)
        self.offer_button = ttk.Button(share, text="Offer memory…", style="Primary.TButton",
                                       command=lambda: self.try_action(self.quick_offer))
        self.offer_button.pack(fill="x", pady=(14, 6))
        self.edit_settings = ttk.Button(share, text="Networks & limit", command=lambda: self.tabs.select(4))
        self.offer_note = line(share, style="Meter.TLabel", wraplength=210, padding=(0, 10, 0, 0))
        self.storage = line(share, style="Meter.TLabel", wraplength=210)
        self.settings = (toggle, browse, offer, apply, self.offer_button)

        nearby = ttk.Frame(self.columns)
        nearby.grid(row=0, column=1, sticky="nsew")
        line(nearby, "Nearby computers", "Heading.TLabel")
        self.discovery = line(nearby, style="Quiet.TLabel", wraplength=530)
        self.peer_columns = [("Computer", 124), ("Ramo", 68), ("System", 108),
                             ("Protocol", 144), ("Links", 86)]
        self.peers = table(nearby, self.peer_columns, 4)
        self.peers.configure(displaycolumns=("Computer", "System", "Protocol"))
        self.peers.bind("<<TreeviewSelect>>", self.update_request)
        self.empty_peers = ttk.Label(self.peers, background="white", style="Quiet.TLabel",
                                     wraplength=440, justify="center")
        self.request_overview = line(nearby, style="Quiet.TLabel", wraplength=530)
        target = row(nearby)
        self.request_button = button(target, "Request memory", lambda: self.try_action(
            lambda: self.request(False)), "Primary.TButton")
        self.request_button.state(["disabled"])
        self.options_button = button(target, "Options", self.toggle_options)
        self.manual_button = button(target, "Enter address…", self.toggle_manual)
        self.options = ttk.Frame(nearby)
        self.request_amount = MemoryControl(self.options, "Request MiB", 256, request=True, seconds=600)
        self.mib, self.seconds = self.request_amount.value, self.request_amount.seconds
        self.unlimited = tk.BooleanVar(value=True)
        ttk.Checkbutton(self.options, text="Stay connected if trusted", variable=self.unlimited).pack(anchor="w")
        modes = row(self.options)
        self.compute, self.adaptive = tk.BooleanVar(), tk.BooleanVar()
        ttk.Checkbutton(modes, text="Mini MoE v1 on both CPUs", variable=self.compute).pack(side="left")
        self.move = ttk.Checkbutton(modes, text="Adaptive placement", variable=self.adaptive)
        self.move.pack(side="left", padx=12)
        route = row(self.options)
        ttk.Label(route, text="Link").pack(side="left", padx=(0, 6))
        self.route = ttk.Combobox(route, state="readonly", width=22, values=["Automatic"])
        self.route.current(0)
        self.route.pack(side="left", padx=(0, 8))
        self.route.bind("<<ComboboxSelected>>", self.describe_request)
        for setting in (self.mib, self.seconds, self.unlimited, self.compute, self.adaptive):
            setting.trace_add("write", self.describe_request)
        self.manual = ttk.Frame(self.options)
        line(self.manual, "Choose an enabled link above, then enter the other computer’s address.",
             "Quiet.TLabel", wraplength=530)
        address = row(self.manual)
        self.address = field(address, "IP", "", width=22)
        self.port = field(address, "Port", "", width=6)
        button(address, "Request", lambda: self.try_action(lambda: self.request(True)))
        self.describe_request()

        people = self.pages[3]
        line(people, "Saved computers", "Heading.TLabel")
        self.known = table(people, [("Fingerprint prefix", 200), ("State", 175)], 3)
        self.known.bind("<<TreeviewSelect>>", self.show_identity)
        self.known_identity = line(people, style="Code.TLabel")
        self.access = line(people, wraplength=765)
        line(people, "Revoke access removes the permission and ends this device’s incoming grant. "
             "Block and Forget also end outgoing sessions.",
             "Quiet.TLabel", wraplength=765)
        actions = row(people)
        self.trust = button(actions, "Trust computer…", lambda: self.try_action(
            lambda: self.change_device("trust")))
        self.trust.state(["disabled"])
        self.revoke = button(actions, "Revoke access", lambda: self.try_action(
            lambda: self.change_device("revokeAccess")))
        self.revoke.state(["disabled"])
        for op in ("forget", "block"):
            button(actions, op.capitalize(), lambda name=op: self.try_action(lambda: self.change_device(name)))
        self.retry = button(actions, "Retry saving", lambda: self.send(dict(op="retryAccess")))
        self.retry.pack_forget()
        ttk.Separator(people).pack(fill="x", pady=6)
        sdk = row(people)
        self.sdk = button(sdk, "Enable SDK & benchmarks…", lambda: self.try_action(self.change_sdk))
        self.sdk.state(["disabled"])
        self.sdk_status = ttk.Label(sdk, style="Quiet.TLabel")
        self.sdk_status.pack(side="left")
        self.update_settings()

    def show_fingerprint(self):
        if self.state.get("fingerprint") and not self.ended:
            messagebox.showinfo("This computer’s fingerprint", fingerprint(self.state["fingerprint"]) +
                                "\n\nCompare all groups on the other computer before approval.", parent=self.root)

    def toggle_options(self):
        if self.options.winfo_manager():
            self.manual.pack_forget()
            self.options.pack_forget()
            self.peers.configure(displaycolumns=("Computer", "System", "Protocol"))
            self.options_button.configure(text="Options")
            self.manual_button.configure(text="Enter address…")
        else:
            self.peers.configure(displaycolumns="#all")
            # Tk retains the stretched three-column widths when restoring columns.
            for name, width in self.peer_columns:
                self.peers.column(name, width=width)
            self.options.pack(fill="x")
            self.options_button.configure(text="Hide options")
        self.update_request()

    def toggle_manual(self):
        if self.manual.winfo_manager():
            self.manual.pack_forget()
            self.manual_button.configure(text="Enter address…")
        else:
            if not self.options.winfo_manager():
                self.toggle_options()
            self.manual.pack(fill="x")
            self.manual_button.configure(text="Hide address")
            self.route.focus_set()
            self.pages[0].after_idle(self.pages[0].master.yview_moveto, 1)

    def describe_request(self, *_):
        # The exact request stays visible even when the editor is collapsed.
        compute = self.compute.get()
        self.move.state(["!disabled" if compute else "disabled"])
        if not compute and self.adaptive.get():
            self.adaptive.set(False)
        try:
            amount = number(self.mib.get(), MAX_MIB)
            seconds = number(self.seconds.get(), 600)
        except ValueError:
            self.request_overview.configure(text="Check the amount and duration in Options.")
            return
        work = "Mini MoE · CPU" if compute else "Memory test"
        if self.adaptive.get():
            work += " · Adaptive"
        duration = f"{seconds} s" + (" or unlimited if trusted" if self.unlimited.get() else "")
        self.request_overview.configure(text=f"{work}  ·  {amount} MiB  ·  {duration}  ·  {self.route.get()}")

    def select_local(self):
        if self.awaiting or self.ended or self.blocked:
            return
        for link in self.state.get("links") or []:
            if link.get("auto") is True:
                self.checked.add(link["id"])
                self.links.set(link["id"], "Use", "Yes")

    def quick_offer(self):
        if self.awaiting or self.ended or self.blocked or not self.state:
            return
        state = self.state
        cmd = offer_action(state)
        if cmd is None:
            self.tabs.select(4)
            return
        if self.checked != set(cmd["links"]) or self.offer.get() != state["offer"] or (
                self.browse.get() != state["browse"] or self.limit.get() != str(state["limit"])):
            self.tabs.select(4)
            raise ValueError("Check your pending changes in Settings and choose Apply.")
        enable = cmd["offer"]
        if enable and (self.budget.maximum < 1 or self.access_error):
            self.tabs.select(4)
            raise ValueError("Review available memory and saved permissions before offering.")
        if enable:
            title = "Offer memory?"
            text = (f"Share up to {cmd['limit']} MiB on {', '.join(cmd['links'])}. Ramo also checks available RAM. "
                    "Nearby devices can see your temporary name, OS details, app and protocol versions.\n\n"
                    "Existing permissions may allow access automatically. Other requests need approval.")
        else:
            title = "Turn off offering?"
            text = "Stop accepting requests. Your saved permissions will stay in place."
        if state["persistent"]:
            text += "\n\nRamo saves this choice for the next launch."
        else:
            text += "\n\nThis identity is temporary. Settings will not be saved."
        if not messagebox.askyesno(title, text + " Applying ends all current sessions.",
                                   default=messagebox.NO, parent=self.root):
            return
        # The native confirmation keeps pumping events. Never apply a stale network or role.
        if (self.ended or self.awaiting or self.blocked or state["links"] != self.state.get("links")
                or state["persistent"] != self.state.get("persistent")
                or state["fingerprint"] != self.state.get("fingerprint")
                or cmd != offer_action(self.state) or (enable and (self.budget.maximum < 1 or self.access_error))):
            raise ValueError("Sharing conditions changed. Review Settings and try again.")
        self.send(cmd)

    def home_status(self):
        state = self.state
        self.show_key.state(["!disabled" if state.get("fingerprint") and not self.ended else "disabled"])
        incoming = state.get("incoming") or {}
        pending = incoming.get("state") == "pending" and not self.ended and not self.awaiting and not self.blocked
        if pending and not self.review.winfo_manager():
            self.review.pack(before=self.columns, fill="x", pady=(0, 10))
        elif not pending:
            self.review.pack_forget()
        networks = [link for link in state.get("links") or [] if link["enabled"]]
        count = len(networks)
        selectable = (not (self.ended or self.awaiting or self.blocked)
                      and any(link.get("auto") for link in state.get("links") or []))
        self.add_local.state(["!disabled" if selectable else "disabled"])
        if self.awaiting or self.ended or self.blocked or not state:
            self.offer_heading.configure(text="Please wait" if self.awaiting or not state else "Sharing stopped")
            self.offer_button.configure(text="Offer memory…")
            self.meter.configure(value=0)
            self.capacity.configure(text="")
            self.capacity_note.configure(text="")
            self.offer_note.configure(text="")
            self.discovery.configure(text="Waiting for Ramo…")
            self.empty_peers.place_forget()
            return
        offering = state["offer"]
        sharing = incoming.get("state") in ("active", "testing")
        title = "Sharing now" if sharing else "Offering memory" if offering else "Sharing is off"
        self.offer_heading.configure(text=title)
        self.offer_button.configure(text="Choose networks" if not count else
                                    "Turn off offering…" if offering else "Offer memory…")
        if count and not self.edit_settings.winfo_manager():
            self.edit_settings.pack(before=self.offer_note, fill="x")
        elif not count:
            self.edit_settings.pack_forget()
        limit = state["limit"]
        available = min(limit, self.budget.maximum)
        self.capacity.configure(text=f"Limit  ·  {limit} MiB")
        maximum = self.budget.maximum
        self.meter.configure(value=100 * available / maximum if maximum else 0)
        self.capacity_note.configure(text=f"Live maximum  ·  {maximum} MiB" if maximum
                                     else "No RAM available to share")
        self.offer_note.configure(text=("Saved permissions apply. Review access in Devices." if offering else
                                        "Share RAM on a trusted network. You choose who can connect."))
        if not count:
            discovery = "In Settings, select local networks and choose Browse nearby or Offer memory, then Apply."
            empty = "No network selected"
        elif not state["browse"]:
            discovery = "Turn on Browse nearby in Settings to find computers."
            empty = "Browsing is off"
        else:
            discovery = f"Searching {count} local network{'s' if count != 1 else ''}."
            if state.get("peers"):
                discovery = ("Listings are unverified. Check both fingerprints before sharing. "
                             "Trusted requests can start immediately.")
            empty = "No computers found yet.\nTurn on Offer memory on another computer."
        self.discovery.configure(text=discovery)
        if not state.get("peers"):
            self.peers.configure(show="")
            self.empty_peers.configure(text=empty)
            self.empty_peers.place(relx=.5, rely=.5, anchor="center")
        else:
            self.peers.configure(show="headings")
            self.empty_peers.place_forget()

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
        if self.awaiting or self.ended or self.blocked:
            return
        key = selected(self.links)
        if key:
            self.checked.symmetric_difference_update([key])
            self.links.set(key, "Use", "Yes" if key in self.checked else "—")

    def configure(self):
        if self.awaiting or self.ended or self.blocked:
            return
        if (self.browse.get() or self.offer.get()) and not self.checked:
            raise ValueError("Select a trusted link before enabling discovery or offers.")
        cmd = dict(op="configure", saveSettings=True, browse=self.browse.get(), offer=self.offer.get(),
                   limit=number(self.limit.get(), MAX_MIB), links=sorted(self.checked))
        enabled = {link["id"] for link in self.state.get("links") or [] if link["enabled"]}
        if self.checked == enabled and all(self.state.get(k) == cmd[k] for k in ("browse", "offer", "limit")):
            return
        self.send(cmd)

    def selected_peer(self):
        key = selected(self.peers)
        return next((p for p in self.peer_rows or [] if p["id"] == key
                     and p.get("available") is True and p.get("compatible") is True), None)

    def update_request(self, _event=None):
        ready = not (self.ended or self.awaiting or self.blocked) and self.selected_peer() is not None
        self.request_button.state(["!disabled" if ready else "disabled"])
        if ready or self.options.winfo_manager():
            self.describe_request()
        else:
            self.request_overview.configure(text="Choose an available computer to request memory." if self.peer_rows
                                            else "You can also connect by address.")

    def request(self, manual):
        if len(providers(self.state)) >= 8 or self.state.get("connecting"):
            raise ValueError("Wait for review or close one of the eight providers.")
        route = self.route.get() if self.route.current() > 0 else ""
        cmd = dict(id=uuid4().hex, link=route, mib=number(self.mib.get(), MAX_MIB),
                   seconds=number(self.seconds.get(), 600))
        if self.unlimited.get():
            cmd["unlimited"] = True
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
            peer = self.selected_peer()
            if not peer:
                raise ValueError("Select a compatible, available computer.")
            if route and route not in peer["links"]:
                raise ValueError("Choose an available link for that computer.")
            cmd.update(op="request", peer=peer["id"])
        if self.send(cmd):
            self.pending_request = cmd
            self.tabs.tab(2, state="normal")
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

    def show_cluster(self):
        if self.cluster is None or not self.cluster.winfo_exists():
            self.cluster = ClusterWindow(self.root)
        self.refresh_cluster()
        if self.root.state() != "withdrawn":
            self.cluster.deiconify()
            self.cluster.lift()

    def refresh_cluster(self):
        if self.cluster is None or not self.cluster.winfo_exists():
            return
        if self.ended or self.awaiting or not self.state:
            self.cluster.render(None, "Agent stopped" if self.ended else "Waiting for agent…")
        else:
            self.cluster.render(self.state)

    def show_provider(self, _event=None):
        selected = self.selected_provider()
        self.outgoing.render(selected, self.state.get("limit", 0))
        if self.diagnostics is not None and self.diagnostics.winfo_exists():
            self.diagnostics.render(self.state.get("hardware") or {}, selected, self.selection.current(), self.budget)

    def schedule(self, key, goal):
        selected = self.selected_provider()
        if not selected or selected["id"] != key:
            raise ValueError("This provider is no longer selected.")
        self.send(schedule_command(selected, goal))

    def run_test(self, key):
        selected = self.selected_provider()
        if not selected or selected["id"] != key or selected["state"] != "active":
            raise ValueError("Select an active provider before testing.")
        command = dict(op="test", id=key)
        if selected.get("workload") == "moe":
            command["repetitions"] = number(self.repetitions[key].get(), 20)
        self.send(command)

    def render_providers(self):
        sessions = providers(self.state)
        previous = self.selection.current()
        old = self.provider_ids[previous] if 0 <= previous < len(self.provider_ids) else None
        new_ids = [s["id"] for s in sessions]
        # A testing snapshot rebuilds the card. Only a closed grant forgets its count.
        for key in self.repetitions.keys() - set(new_ids):
            del self.repetitions[key]
        fresh = [key for key in new_ids if key not in self.provider_ids]
        confirmation = None
        if fresh and self.pending_request:
            # Consume once, even if a changed grant or unknown peer needs manual review.
            request, self.pending_request = self.pending_request, None
            if len(fresh) == 1:
                confirmation = reconnect_confirmation(request, sessions[new_ids.index(fresh[0])], self.state)
                if confirmation:
                    self.confirming = confirmation["id"]
        focus = fresh[-1] if fresh else old
        self.provider_ids = new_ids
        labels = [f"{i + 1} · {s['fingerprint'][:12]} · {s['mib']} MiB · {s['state']}"
                  + (" · No time limit" if s.get("unlimited") else "")
                  for i, s in enumerate(sessions)]
        self.selection.configure(values=labels)
        if sessions:
            self.selection.current(new_ids.index(focus) if focus in new_ids else 0)
        else:
            self.selection.set("")
        self.show_provider()
        total = sum(s["mib"] for s in sessions
                    if s["state"] in ("active", "testing") and s.get("workload") != "moe")
        label = f"Borrowing ({len(sessions)})" if sessions else "Borrowing"
        if total:
            label += f" · {total} MiB"
        self.session_tab(2, label, bool(sessions) or self.state.get("connecting"))
        return confirmation

    def session_tab(self, index, label, visible):
        if not visible and self.tabs.select() == self.tabs.tabs()[index]:
            self.tabs.select(0)
        mode = "normal" if visible else "hidden"
        if self.tabs.tab(index, "text") != label or self.tabs.tab(index, "state") != mode:
            self.tabs.tab(index, text=label, state=mode)

    def show_identity(self, _event=None):
        key = selected(self.known)
        self.known_identity.configure(text=fingerprint(key) if key else "")
        access = self.saved_permission(key)
        self.access.configure(text=access_summary(access) if access else
                              "No ongoing access." if key else "Select a device to review access.")
        self.revoke.state(["!disabled" if access and not self.ended else "disabled"])
        self.trust.state(["!disabled" if self.can_trust(key) else "disabled"])

    def can_trust(self, key):
        if (self.ended or self.awaiting or self.blocked or self.access_error
                or self.state.get("persistent") is not True):
            return False
        return any(person["fingerprint"] == key and not person["blocked"]
                   and not (person.get("access") or {}).get("trusted") for person in self.known_rows or [])

    def saved_permission(self, key):
        return next((p.get("access") for p in self.known_rows or []
                     if p["fingerprint"] == key and not p["blocked"]), None)

    def can_change_sdk(self):
        enabled = self.state.get("sdkEnabled")
        if self.ended or self.state.get("persistent") is not True or type(enabled) is not bool:
            return False
        # A local user can still withdraw access if other permissions are suspended.
        return enabled or not (self.awaiting or self.blocked or self.state.get("accessError")
                               or self.state.get("retryAccess"))

    def sdk_foreground(self):
        focus = self.root.focus_displayof()
        return focus is not None and focus.winfo_toplevel() is self.root

    def change_sdk(self):
        if not self.can_change_sdk():
            raise ValueError("Review this computer's saved identity and access settings.")
        owner = self.state["fingerprint"]
        identity = fingerprint(owner)
        enable = not self.state["sdkEnabled"]
        if enable:
            if not self.sdk_foreground() or not self.check():
                raise ValueError("Unlock this computer and bring Ramo to the front.")
            prompt = (f"This computer's fingerprint\n{identity}\n\n"
                      "Programs under your OS account can request resources and run benchmarks as this "
                      "computer with paired devices. Providers that trust this fingerprint can approve "
                      "requests automatically. Programs cannot join desktop sessions or approve incoming work.\n\n"
                      "Keep Ramo open with Browse nearby on. Access uses only selected networks. "
                      "This choice survives restarts. Disabling it stops SDK access and keeps peer trust.")
            if messagebox.askyesno("Enable SDK & benchmarks?", prompt, default=messagebox.NO,
                                   parent=self.root) is not True:
                return
            if (not self.can_change_sdk() or self.state.get("fingerprint") != owner
                    or self.state.get("sdkEnabled") is not False or not self.sdk_foreground()):
                raise ValueError("This computer's state changed. Review SDK access again.")
        self.send(dict(op="setSDK", fingerprint=owner, sdkEnabled=enable))

    def change_device(self, op):
        key = selected(self.known)
        if not key:
            raise ValueError("Select a computer first.")
        if op == "revokeAccess" and not self.saved_permission(key):
            raise ValueError("Select a computer with ongoing access.")
        if op == "trust":
            if not self.can_trust(key):
                raise ValueError("Select an unblocked, paired computer with a saved local identity.")
            previous = self.saved_permission(key)
            if not messagebox.askyesno("Trust this computer until revoked?", trust_prompt(key),
                                       default=messagebox.NO, parent=self.root):
                return
            if selected(self.known) != key or not self.can_trust(key) or previous != self.saved_permission(key):
                raise ValueError("The selection or permission changed. Review the saved computer again.")
        self.send(dict(op=op, fingerprint=key))

    def approve(self, session, command):
        # A modal confirmation can process new snapshots before it returns.
        current = self.state.get("incoming") or {}
        fields = ("id", "state", "fingerprint", "route", "known", "mib", "seconds", "workload", "adaptive",
                  "trusted", "unlimited", "requestedUnlimited", "caller")
        if (self.blocked or current.get("state") != "pending" or command["id"] != current.get("id")
                or any(current.get(key) != session.get(key) for key in fields)
                or (command.get("remember") and (not self.state["persistent"] or self.access_error
                                                or current.get("caller") == "temporary"))):
            raise ValueError("This request changed. Review the current request.")
        if command["mib"] > min(self.state["limit"], self.budget.maximum):
            raise ValueError("The memory budget changed. Review the current limit.")
        self.send(command, grant=command["mib"])

    def reset(self):
        self.send({"op": "reset", "saveSettings": True})

    def update_settings(self):
        disabled = self.ended or self.awaiting or self.blocked or not self.state
        for control in self.settings:
            control.state(["disabled" if disabled else "!disabled"])
        if hasattr(self, "request_button"):
            self.update_request()
        if hasattr(self, "trust"):
            self.trust.state(["!disabled" if self.can_trust(selected(self.known)) else "disabled"])
        if hasattr(self, "sdk"):
            enabled = self.state.get("sdkEnabled")
            self.sdk.configure(text="Disable SDK & benchmarks" if enabled is True else "Enable SDK & benchmarks…")
            self.sdk.state(["!disabled" if self.can_change_sdk() else "disabled"])
            if self.ended or type(enabled) is not bool or self.state.get("persistent") is not True:
                status = "Unavailable"
            elif enabled and (self.blocked or self.awaiting or self.state.get("accessError")
                              or self.state.get("retryAccess")):
                status = "On · Paused"
            elif enabled and not self.state.get("browse"):
                status = "On · Browse nearby is off"
            elif enabled:
                status = "On" if self.state.get("sdkActive") is True else "On · Paused"
            else:
                status = "Off"
            self.sdk_status.configure(text=status)
        self.home_status()

    def clear_selection(self):
        self.offer.set(False)
        self.browse.set(False)
        self.checked.clear()
        for key in self.links.get_children():
            self.links.set(key, "Use", "—")
        self.route.configure(values=["Automatic"])
        self.route.current(0)
        self.clear_alert()
        self.clear_alert = lambda: None
        self.alert_id = None
        self.incoming.render(None, 0)
        self.session_tab(1, "Pending", False)

    def show_notice(self):
        if self.access_error:
            retry = " Open Devices → Retry saving." if self.state.get("retryAccess") else ""
            text = self.access_error + retry
        elif self.blocked:
            text = self.blocked + " Sharing stopped. Reapply settings when ready."
        else:
            text = self.state.get("notice") or "Manage trust in Devices. Stop all turns off browsing and sharing."
        self.notice.configure(text=text, style="High.TLabel" if self.access_error else "Quiet.TLabel")

    def check(self, grant=0):
        reason = self.guard.check(grant, self.budget.reserve) if grant else self.guard.check()
        if reason and not self.blocked:
            self.send({"op": "reset"})  # A safety stop preserves the last user choices.
        if self.blocked != reason and not self.ended:
            self.blocked = reason
            self.update_settings()
            self.show_notice()
        return not reason

    def send(self, command, grant=0):
        if self.ended:
            return False
        op = command["op"]
        if op in ("reset", "configure", "close", "block", "forget", "revokeAccess"):
            self.pending_request = None
        disable_sdk = op == "setSDK" and command.get("sdkEnabled") is False
        stop_model = op == "cancelClusterModel" or op == "setClusterModel" and command.get("modelEnabled") is False
        if not disable_sdk and not stop_model and op not in ("close", "reset", "block", "forget", "revokeAccess", "retryAccess") and (
                self.awaiting or not self.check(grant)):
            return False
        if op in ("configure", "reset"):
            self.config_id += 1
            command = dict(command, configID=self.config_id)
            self.awaiting = op
            self.config = None
            self.update_settings()
            self.refresh_cluster()
            self.summary.configure(text="Stopping sharing…" if op == "reset" else "Applying settings…")
            if op == "reset":
                self.clear_selection()
        try:
            self.agent.send(command)
            return True
        except BrokenPipeError:
            self.failed()
            return False

    def render(self, state):
        # A queued snapshot can predate a lock or Stop all, even after the
        # guard has recovered. Only the matching child acknowledgement counts.
        revision = state.get("configID", 0)
        if self.ended or type(revision) is not int or revision != self.config_id:
            return
        if self.awaiting == "reset" and (state["offer"] or state["browse"] or
                                         any(link["enabled"] for link in state["links"] or [])):
            raise ValueError("The agent did not reset its settings.")
        self.awaiting = ""
        self.state = state
        previous_error = self.access_error
        self.access_error = state.get("accessError") or ""
        if state.get("retryAccess"):
            self.retry.pack(side="left", padx=(0, 6), pady=2)
        else:
            self.retry.pack_forget()
        self.budget = Budget.read(state)
        self.sharing.update_budget(self.budget)
        self.update_settings()
        self.alias.configure(text=state["alias"].removeprefix("Ramo "))
        fingerprint(state["fingerprint"])  # Require a full valid identity even while the dialog is closed.
        self.storage.configure(text="Saved device identity" if state["persistent"] else "Temporary identity for this launch")
        self.preference_hint.configure(text=(
            "Apply ends sessions and saves settings. Browse and Offer memory resume on matching links at launch."
            if state["persistent"] and not self.access_error else
            "Apply ends sessions. Saving network settings is unavailable."))
        self.hardware.configure(text=hardware_summary(state.get("hardware")))
        self.radeon.render(state)
        mode = "Browsing" if state["browse"] else "Browsing off"
        self.summary.configure(text=mode + ("  •  Offering" if state["offer"] else ""))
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
            self.update_request()
        if self.peer_rows != (state["peers"] or []):
            self.peer_rows = state["peers"] or []
            replace_rows(self.peers, [peer_row(p) for p in self.peer_rows])
            self.update_request()
        if self.known_rows != (state["known"] or []) or previous_error != self.access_error:
            self.known_rows = state["known"] or []
            replace_rows(self.known, [(p["fingerprint"], (
                p["fingerprint"][:20], "Blocked" if p["blocked"] else
                "Suspended" if p.get("access") and self.access_error else
                "Trusted" if (p.get("access") or {}).get("trusted") else
                "Saved limits" if p.get("access") else "Remembered"
            )) for p in self.known_rows])
        self.show_identity()
        self.incoming.render(state["incoming"], state["limit"])
        confirmation = self.render_providers()
        self.refresh_cluster()
        incoming = state["incoming"]
        pending = incoming and incoming["state"] == "pending"
        self.session_tab(1, "Pending (1)" if pending else "Sharing" if incoming else "Pending", bool(incoming))
        next_id = incoming["id"] if pending else None
        if self.alert_id != next_id:
            self.clear_alert()
            self.alert_id = next_id
            self.clear_alert = alert(self.root.winfo_id()) if next_id and not self.blocked else lambda: None
        self.show_notice()
        if confirmation:
            self.send(confirmation)

    def start(self):
        self.send({"op": "restore"})  # send() checks the local session and memory guard first.
        self.poll()
        self.watch()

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
        self.clear_selection()
        self.update_settings()
        self.agent.close()
        self.summary.configure(text="Agent stopped")
        self.notice.configure(text=(self.access_error + " " if self.access_error else "")
                              + "The local agent stopped. Close and reopen Ramo.")
        self.state = {"limit": 0}
        self.budget = Budget()
        self.sharing.update_budget(self.budget)
        self.selection.configure(values=[], state="disabled")
        self.retry.pack_forget()
        self.revoke.state(["disabled"])
        self.show_provider()
        self.refresh_cluster()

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
        app.start()
        root.mainloop()
    finally:
        agent.close()


if __name__ == "__main__":
    main()
