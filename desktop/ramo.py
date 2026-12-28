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
            "moe": "Ramo Mini MoE v1 · CPU only"}.get(session.get("workload", ""), "Unsupported workload")


TRUST_SCOPE = ("While Offer memory is on, this computer can use all supported Ramo workloads "
               "without another prompt, including RAM, CPU and adaptive expert placement. "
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
            self.status.configure(text=(
                f"{session['mib']} MiB  •  {duration}\n"
                f"Allocated {session['used'] / MIB:.2f} MiB   •   Route {session['route']}{resident}"
            ))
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
        root.minsize(930, 690)
        root.geometry("1050x735")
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
        ttk.Button(head, text="Diagnostics", command=self.show_diagnostics).pack(side="right", padx=8)
        ttk.Button(head, text="Cluster", command=self.show_cluster).pack(side="right")
        self.summary = ttk.Label(head, text="Starting local agent…", style="Header.TLabel")
        self.summary.pack(side="left", padx=12)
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
        self.links = table(left, [("Use", 50), ("Link", 162), ("Port", 66)], 2)
        self.links.bind("<Double-1>", self.toggle)
        self.links.bind("<space>", self.toggle)
        self.links.bind("<<TreeviewSelect>>", self.show_address)
        self.link_address = line(left, "Select a link to see its local address.", "Quiet.TLabel", wraplength=310)
        toggle = button(row(left), "Toggle selected link", self.toggle)
        modes = row(left)
        self.browse, self.offer = tk.BooleanVar(), tk.BooleanVar()
        browse = ttk.Checkbutton(modes, text="Browse nearby", variable=self.browse)
        browse.pack(side="left", padx=(0, 12))
        offer = ttk.Checkbutton(modes, text="Offer memory", variable=self.offer)
        offer.pack(side="left")
        self.sharing = MemoryControl(left, "Limit MiB", 1024)
        self.limit = self.sharing.value
        apply = button(self.sharing.edit, "Apply", lambda: self.try_action(self.configure), "Primary.TButton")
        self.settings = (toggle, browse, offer, apply)
        self.update_settings()
        self.preference_hint = line(left, style="Quiet.TLabel", wraplength=310)
        line(left, "Offering publishes a temporary name, Ramo and protocol versions, and OS details.",
             "Quiet.TLabel", wraplength=310)

        self.tabs = ttk.Notebook(outer)
        self.tabs.pack(side="right", fill="both", expand=True, pady=(8, 0))
        self.pages = []
        for label in ("Nearby", "Pending", "Borrowing", "Devices"):
            page = ttk.Frame(self.tabs, padding=12)
            self.tabs.add(page, text=label)
            self.pages.append(page)
        self.incoming = SessionPane(self, self.pages[1], True)
        self.selection = ttk.Combobox(self.pages[2], state="readonly", width=48)
        self.selection.pack(fill="x", pady=(0, 6))
        self.selection.bind("<<ComboboxSelected>>", self.show_provider)
        self.provider_ids = []
        self.repetitions = {}
        detail = ttk.Frame(self.pages[2])
        detail.pack(fill="both", expand=True)
        self.outgoing = SessionPane(self, detail, False)
        nearby = self.pages[0]
        line(nearby, "Nearby computers", "Heading.TLabel")
        line(nearby, "Discovery details are unverified. Compare full fingerprints before sharing.",
             "Quiet.TLabel", wraplength=465)
        self.peers = table(nearby, [("Computer", 118), ("Ramo", 72), ("System", 114),
                                    ("Protocol", 144), ("Links", 96)], 4)
        self.peers.bind("<<TreeviewSelect>>", self.update_request)
        self.request_amount = MemoryControl(nearby, "Request MiB", 256, request=True, seconds=600)
        self.mib, self.seconds = self.request_amount.value, self.request_amount.seconds
        self.unlimited = tk.BooleanVar(value=True)
        ttk.Checkbutton(nearby, text="Stay connected if trusted", variable=self.unlimited).pack(anchor="w")
        line(nearby, "Trusted requests can start immediately. Seconds apply to timed grants.", "Quiet.TLabel",
             wraplength=465)
        modes = row(nearby)
        self.compute, self.adaptive = tk.BooleanVar(), tk.BooleanVar()
        ttk.Checkbutton(modes, text="Mini MoE v1 on both CPUs", variable=self.compute).pack(side="left")
        ttk.Checkbutton(modes, text="Adaptive placement", variable=self.adaptive).pack(side="left", padx=12)
        target = row(nearby)
        ttk.Label(target, text="Link").pack(side="left", padx=(0, 6))
        self.route = ttk.Combobox(target, state="readonly", width=15, values=["Automatic"])
        self.route.current(0)
        self.route.pack(side="left", padx=(0, 8))
        self.request_button = button(target, "Request memory", lambda: self.try_action(
            lambda: self.request(False)), "Primary.TButton")
        self.request_button.state(["disabled"])
        ttk.Separator(nearby).pack(fill="x", pady=6)
        line(nearby, "Enter address", "Heading.TLabel")
        line(nearby, "Choose a specific link above, then enter the other computer’s local address and port.",
             "Quiet.TLabel", wraplength=465)
        manual = row(nearby)
        self.address = field(manual, "IP", "", width=22)
        self.port = field(manual, "Port", "", width=6)
        button(manual, "Request", lambda: self.try_action(lambda: self.request(True)))

        people = self.pages[3]
        sdk = row(people)
        self.sdk = button(sdk, "Enable SDK & benchmarks…", lambda: self.try_action(self.change_sdk))
        self.sdk.state(["disabled"])
        self.sdk_status = ttk.Label(sdk, style="Quiet.TLabel")
        self.sdk_status.pack(side="left")
        ttk.Separator(people).pack(fill="x", pady=6)
        line(people, "Saved computers", "Heading.TLabel")
        self.known = table(people, [("Fingerprint prefix", 200), ("State", 175)], 5)
        self.known.bind("<<TreeviewSelect>>", self.show_identity)
        self.known_identity = line(people, style="Code.TLabel")
        self.access = line(people, wraplength=450)
        line(people, "Revoke access removes the permission and ends this device’s incoming grant. "
             "Block and Forget also end outgoing sessions.",
             "Quiet.TLabel", wraplength=450)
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
        self.tabs.tab(2, text=f"Borrowing ({len(sessions)}) · {total} MiB" if sessions else "Borrowing")
        return confirmation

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
        self.tabs.tab(1, text="Pending")

    def show_notice(self):
        if self.access_error:
            retry = " Open Devices → Retry saving." if self.state.get("retryAccess") else ""
            text = self.access_error + retry
        elif self.blocked:
            text = self.blocked + " Sharing stopped. Reapply settings when ready."
        else:
            text = self.state.get("notice") or "Review and revoke saved permissions in Devices."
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
        if not disable_sdk and op not in ("close", "reset", "block", "forget", "revokeAccess", "retryAccess") and (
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
        self.update_settings()
        previous_error = self.access_error
        self.access_error = state.get("accessError") or ""
        if state.get("retryAccess"):
            self.retry.pack(side="left", padx=(0, 6), pady=2)
        else:
            self.retry.pack_forget()
        self.budget = Budget.read(state)
        self.sharing.update_budget(self.budget)
        self.alias.configure(text=state["alias"].removeprefix("Ramo "))
        self.identity.configure(text=fingerprint(state["fingerprint"]))
        self.storage.configure(text="Saved device identity" if state["persistent"] else "Temporary identity for this launch")
        self.preference_hint.configure(text=(
            "Apply ends sessions and saves settings. Browse and Offer memory resume on matching links at launch."
            if state["persistent"] and not self.access_error else
            "Apply ends sessions. Saving network settings is unavailable."))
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
        self.tabs.tab(1, text="Pending (1)" if pending else "Sharing" if incoming else "Pending")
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
