"""One trusted local checkpoint per isolated Python process. No network by default."""

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .client import Lease, MIB, ProtocolError, RamoError, Unavailable, _integer


@dataclass(frozen=True)
class Generation:
    """Greedy output, with wall-clock timings measured inside the model worker."""

    text: str
    token_ids: tuple[int, ...]
    prompt_tokens: int
    ttft_ms: float | None
    decode_tps: float | None
    elapsed_ms: float
    peak_bytes: int | None


class ExpertStorage:
    """One block, fixed-size expert records and a local integrity manifest."""

    def __init__(self, lease: Lease):
        self._lease = lease
        self._block = None
        self._digests = []
        self._size = self._count = 0
        self.bytes_written = self.bytes_read = 0
        self.read_ms = self.upload_ms = 0.0

    def _upload(self, stream, count, size):
        if self._block is not None:
            raise ProtocolError("Unexpected second expert bank.")
        self._count = _integer(count, 1, 256)
        self._size = _integer(size, 1, 16 * MIB)
        total = count * size
        remaining = self._lease.terms.mib * MIB - self._lease.status()["used"]
        if total > remaining:
            raise RamoError(f"Expert storage requires {(total + MIB - 1) // MIB} MiB available.")
        self._block = self._lease.allocate(total)
        for _ in range(count):
            data = stream.read(size)
            if len(data) != size:
                raise ProtocolError("Incomplete expert upload.")
            self._digests.append(hashlib.sha256(data).digest())
            self._block.write(data)
            self.bytes_written += size

    def _read(self, index):
        start = time.perf_counter()
        if not self._block or len(self._digests) != self._count:
            raise ProtocolError("Missing expert bank.")
        index = _integer(index, 0, self._count - 1)
        data = self._block.read(index * self._size, self._size)
        if len(data) != self._size or hashlib.sha256(data).digest() != self._digests[index]:
            raise ProtocolError("Expert data did not match the local checkpoint.")
        self.bytes_read += len(data)
        self.read_ms += (time.perf_counter() - start) * 1000
        return data

    def _release(self):
        if self._block:
            self._block.release()
            self._block = None


class LocalModel:
    """Open a local MLX directory or CPU GGUF file. Use as a context manager.

    The path and CPU/GPU choices are local permissions. Each load, upload and
    generation has its own wall-clock timeout. Operations are single-threaded.
    """

    def __init__(self, backend, path, *, cpu=False, gpu=False, stream=False, context=2048, timeout=120):
        if backend not in ("mlx", "llama") or cpu is not True:
            raise ValueError("Select mlx or llama and explicitly allow local CPU use.")
        if gpu is not (backend == "mlx"):
            raise ValueError("MLX requires explicit local GPU permission. llama.cpp uses CPU only.")
        if type(stream) is not bool or (stream and backend != "mlx"):
            raise ValueError("Disk streaming requires an MLX Qwen3 MoE model.")
        self._stream = stream
        if not path or str(path).startswith(("//", "\\\\")):
            raise ValueError("Select a trusted local checkpoint.")
        self._path = Path(path).expanduser().resolve()
        if not (self._path.is_dir() if backend == "mlx" else self._path.is_file()):
            raise ValueError("Select an existing local MLX directory or GGUF file.")
        self._backend = backend
        self._context = _integer(context, 32, 8192)
        self._timeout = _integer(timeout, 1, 600)
        self._child = self._storage = self._owner = None
        self.load_ms = None

    def __enter__(self):
        if self._child is not None or self._storage is not None:
            raise RamoError("This model is already open.")
        worker = Path(__file__).with_name("_model_worker.py")
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        started = time.perf_counter()
        self._owner = (os.getpid(), threading.get_ident())
        self._child = subprocess.Popen(
            [sys.executable, "-I", "-B", str(worker)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env=env, close_fds=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._run("load", backend=self._backend, path=str(self._path), context=self._context, stream=self._stream)
        self.load_ms = (time.perf_counter() - started) * 1000
        return self

    def __exit__(self, *exc):
        self.close()

    def _check(self):
        if not self._child or self._owner != (os.getpid(), threading.get_ident()):
            raise Unavailable("Use an open LocalModel on its original process and thread.")

    def close(self):
        if self._child:
            self._check()
            child, self._child = self._child, None
            child.kill()
            child.wait()
            child.stdout.close()
            try:
                child.stdin.close()
            except BrokenPipeError:
                pass

    def _run(self, op, **args):
        self._check()
        child = self._child
        expired = threading.Event()

        def stop():
            expired.set()
            child.kill()

        timer = threading.Timer(self._timeout, stop)
        timer.daemon = True
        timer.start()
        try:
            child.stdin.write(json.dumps(dict(op=op, **args)).encode() + b"\n")
            child.stdin.flush()
            while True:
                line = child.stdout.readline(MIB + 1)
                if not line:
                    raise Unavailable("The local model worker exited. Check memory and backend installation.")
                if len(line) > MIB or not line.endswith(b"\n"):
                    raise ProtocolError("Invalid local model reply.")
                reply = json.loads(line)
                if not isinstance(reply, dict):
                    raise ProtocolError("Invalid local model reply.")
                if "done" in reply:
                    timer.cancel()
                    timer.join()
                if expired.is_set():
                    raise Unavailable("The local model operation timed out.")
                if "error" in reply:
                    raise RamoError(reply["error"])
                if "done" in reply:
                    if op in ("load", "attach") and reply["done"] is not True:
                        raise ProtocolError("Missing local model acknowledgement.")
                    if op == "attach" and not self._storage.bytes_written:
                        raise ProtocolError("The worker did not upload an expert bank.")
                    return reply["done"]
                if self._storage is None:
                    raise ProtocolError("No expert storage is active.")
                if op == "attach" and "upload" in reply:
                    self._storage._upload(child.stdout, *reply["upload"])
                    child.stdin.write(b"ok\n")
                elif op == "generate" and "read" in reply:
                    child.stdin.write(self._storage._read(reply["read"]))
                else:
                    raise ProtocolError("Unexpected model operation.")
                child.stdin.flush()
        except BaseException as exc:
            self.close()
            if expired.is_set():
                raise Unavailable("The local model operation timed out.") from None
            if isinstance(exc, (OSError, json.JSONDecodeError)):
                raise Unavailable("The local model channel failed.") from None
            raise
        finally:
            timer.cancel()
            timer.join()

    def generate(self, prompt: str | list[int] | tuple[int, ...], *, max_tokens=64) -> Generation:
        """Generate a fresh completion from plain text or explicit model token IDs."""
        limit = _integer(max_tokens, 1, min(1024, self._context - 1))
        if isinstance(prompt, str):
            if not prompt or len(prompt.encode("utf-8")) > 32768:
                raise ValueError("Provide 1 to 32768 UTF-8 bytes.")
        elif isinstance(prompt, (list, tuple)) and 0 < len(prompt) <= self._context - limit:
            prompt = [_integer(i, 0, 2**31 - 1) for i in prompt]
        else:
            raise ValueError("Provide nonempty text or token IDs within the context limit.")
        result = self._run("generate", prompt=prompt, limit=limit)
        result["token_ids"] = tuple(result["token_ids"])
        return Generation(**result)

    @contextmanager
    def experts(self, lease: Lease, *, layer: int, share_weights=False):
        """Move one quantized Qwen3 MoE layer's experts to an approved storage grant.

        Exiting stops the model worker. Open a new local session to resume.
        """
        self._check()
        if self._backend != "mlx" or share_weights is not True or self._storage is not None:
            raise RamoError("One MLX expert bank requires explicit permission to share weights.")
        if not isinstance(lease, Lease) or lease.terms.workload != "blocks":
            raise RamoError("Select an approved application memory grant.")
        _integer(layer, 0, 255)
        storage = self._storage = ExpertStorage(lease)
        try:
            start = time.perf_counter()
            self._run("attach", layer=layer)
            storage.upload_ms = (time.perf_counter() - start) * 1000
            yield storage
        finally:
            self.close()
            self._storage = None
            storage._release()
