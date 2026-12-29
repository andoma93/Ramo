"""Presentation and local consent for the Linux DeepSeek provider."""

from tkinter import messagebox, ttk

DEEPSEEK = "deepseek-v2-lite-chat-bf16"


def model(snapshot):
    return next((entry for entry in snapshot.get("clusterModels") or []
                 if entry.get("id") == DEEPSEEK), None)


def action(snapshot, op):
    entry = model(snapshot)
    if not entry or not snapshot.get("persistent") or not snapshot.get("fingerprint"):
        return None
    enabled = entry.get("enabled")
    busy = entry.get("state") in ("preparing", "removing")
    command = dict(op=op, catalogID=DEEPSEEK, fingerprint=snapshot["fingerprint"])
    if op == "setClusterModel" and enabled:
        return dict(command, modelEnabled=False)
    if op == "cancelClusterModel" and enabled and entry.get("state") == "preparing":
        return command
    if busy:
        return None
    if op == "removeClusterModel" and not enabled:
        return command
    if snapshot.get("vulkan") != "ready":
        return None
    if op == "enableAndPrepare" and enabled is False:
        return dict(command, modelEnabled=True, gpu=True)
    if op == "prepareClusterModel" and enabled and entry.get("state") in ("idle", "failed"):
        return command
    return None


def summary(snapshot, entry):
    if entry["state"] == "removing":
        return "Removing model files…"
    if snapshot.get("vulkan") == "checking":
        return "Checking the AMD graphics card…"
    if snapshot.get("vulkan") != "ready":
        return "GPU unavailable. Check AMD graphics and Vulkan, then restart Ramo. Memory sharing still works."
    if not entry["enabled"]:
        return "Off · Files on this PC" if entry.get("filesPresent") else "Off · 29.3 GiB download"
    if entry["state"] == "preparing":
        return f"Preparing · {entry['done'] / max(1, entry['bytes']):.0%}"
    if entry["state"] == "failed":
        return "Stopped. Check storage and internet access, then try again."
    status = "Verified" if entry["state"] == "ready" else "Enabled · Verifies on first use"
    if snapshot.get("limit", 0) < 2048:
        return status + " · Needs 2048 MiB of shareable memory. Check memory risk and available RAM."
    if not snapshot.get("offer"):
        return status + " · Select a trusted network in Settings to share."
    return status + " · A mutually trusted Mac can request the last four layers."


class RadeonCard:
    def __init__(self, parent, app):
        self.app = app
        self.box = ttk.LabelFrame(parent, text="DeepSeek V2 Lite · AMD GPU", padding=10)
        self.note = ttk.Label(self.box, wraplength=355)
        self.note.pack(anchor="w", fill="x")
        self.buttons = {}
        for op, title in (("enableAndPrepare", "Set up…"), ("prepareClusterModel", "Prepare"),
                          ("cancelClusterModel", "Cancel"), ("setClusterModel", "Turn off"),
                          ("removeClusterModel", "Remove files…")):
            self.buttons[op] = ttk.Button(self.box, text=title, width=0, command=lambda name=op: self.run(name))

    def render(self, snapshot):
        entry = model(snapshot)
        if not entry or not snapshot.get("vulkan"):
            self.box.pack_forget()
            return
        if not self.box.winfo_manager():
            self.box.pack(fill="x", pady=(8, 0))
        self.note.configure(text=summary(snapshot, entry))
        for op, button in self.buttons.items():
            visible = action(snapshot, op) is not None
            if op == "removeClusterModel" and not (entry.get("filesPresent") or entry["state"] == "failed"):
                visible = False
            if visible and not button.winfo_manager():
                button.pack(side="left", padx=(0, 5), pady=(8, 0))
            elif not visible:
                button.pack_forget()

    def run(self, op):
        cmd = action(self.app.state, op)
        if cmd is None:
            return
        if op == "enableAndPrepare":
            if not messagebox.askyesno(
                "Enable DeepSeek on this PC?",
                "Verify local files and download any missing weights from Hugging Face "
                "(29.3 GiB model, keep 5 GiB free).\n\n"
                "On selected networks, mutually trusted computers can use the CPU, "
                "2 GiB of RAM and up to 5 GiB of dedicated GPU memory for DeepSeek. "
                "Ramo reads weights from your drive as needed. This permission stays on until you turn it off.",
                parent=self.app.root, default="no"
            ):
                return
        elif op == "removeClusterModel":
            if not messagebox.askyesno("Remove DeepSeek?", "Delete Ramo’s copy of this model from this PC?",
                                       parent=self.app.root, default="no"):
                return
        if cmd == action(self.app.state, op):
            self.app.send(cmd)
