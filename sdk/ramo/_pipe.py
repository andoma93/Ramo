"""One private command channel per caller. No TCP listener or shared endpoint."""

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
from pathlib import Path


class RamoError(Exception):
    """The operation failed. The message describes the provider or local decision."""


class ProtocolError(RamoError):
    """The agent sent an invalid response."""


class Unavailable(RamoError):
    """The child process or a provider is no longer available."""


MAX_FRAME = 1024 * 1024
MAX_COMMAND = 384 * 1024


def executable(explicit=None):
    if explicit is not None:
        path = Path(explicit).expanduser().resolve()
        if path.is_file():
            return path
        raise Unavailable("The specified agent does not exist.")
    name = "ramo-agent.exe" if sys.platform == "win32" else "ramo-agent"
    root = Path(__file__).resolve().parents[2]
    candidates = []
    if (root / "agent" / "go.mod").is_file():
        candidates.extend([root / "dist", root / "dist/Ramo.app/Contents/MacOS",
                           root / "dist/Ramo/_internal"])
    if sys.platform == "darwin":
        candidates.extend([Path("/Applications/Ramo.app/Contents/MacOS"),
                           Path.home() / "Applications/Ramo.app/Contents/MacOS"])
    elif sys.platform == "win32":
        candidates.extend(Path(os.environ[env]) / suffix / "Ramo/_internal"
                          for env, suffix in (("ProgramFiles", ""), ("LOCALAPPDATA", "Programs"))
                          if os.environ.get(env))
    else:
        candidates.extend([Path("/opt/Ramo/_internal"), Path.home() / ".local/opt/Ramo/_internal"])
    for directory in candidates:
        if (directory / name).is_file():
            return directory / name
    # Search explicitly listed, absolute PATH entries only.
    search = os.pathsep.join(p for p in os.get_exec_path() if os.path.isabs(p))
    found = shutil.which(name, path=search)
    if found and os.path.isabs(found):
        return Path(found)
    raise Unavailable("Install an SDK-capable Ramo agent or specify --agent.")


class Pipe:
    def __init__(self, path, *, persistent=False):
        program = executable(path)
        try:
            self.child = subprocess.Popen(
                [str(program), "--sdk-device" if persistent else "--sdk"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, close_fds=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError:
            raise Unavailable("Could not start the Ramo agent.") from None
        self.commands = queue.SimpleQueue()
        self.replies = queue.SimpleQueue()
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        try:
            with self.child.stdin as input_stream, self.child.stdout as output_stream:
                while (data := self.commands.get()) is not None:
                    input_stream.write(data)
                    input_stream.flush()
                    line = output_stream.readline(MAX_FRAME + 1)
                    if not line:
                        raise Unavailable("The agent stopped.")
                    if len(line) > MAX_FRAME or not line.endswith(b"\n"):
                        raise ProtocolError("Invalid response frame.")
                    self.replies.put(json.loads(line.decode("utf-8")))
        except RamoError as exc:
            self.replies.put(exc)
        except (OSError, ValueError, RecursionError):
            self.replies.put(ProtocolError("Could not read the agent response."))

    def exchange(self, command):
        data = json.dumps(command, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        if len(data) > MAX_COMMAND:
            raise ProtocolError("The command exceeds the frame limit.")
        self.commands.put(data)
        try:
            # The worker may legally run until the grant expires.
            timeout = {"schedule": 610, "benchmark": 610, "predict": 610, "local": 70}.get(command["op"], 40)
            reply = self.replies.get(timeout=timeout)
        except queue.Empty:
            raise Unavailable("The agent did not respond in time.") from None
        if isinstance(reply, Exception):
            raise reply
        return reply

    def close(self):
        self.commands.put(None)
        try:
            self.child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait()
        self.thread.join(timeout=1)
