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

from ._cache import ExpertCache
from ._expert_wire import STAGE_CONTEXT
from ._remote import RemoteExperts, RemoteStage
from ._resident import HINT_WINDOWS as _HINT_WINDOWS, READ_POLICIES as _READ_POLICIES, validate_cache
from .client import Lease, MIB, ProtocolError, RamoError, Unavailable, _integer


_METAL_FIELDS = frozenset({"experimental_metal", "adaptive_metal", "mapped_layers",
                           "native_metal", "mixed_experts", "reserve_round", "prefill_guard",
                           "packed_experts", "dynamic_reserve", "direct_groups",
                           "readers", "split_min", "cost_aware", "read_policy", "hint_window"})


def _validate_reads(native_metal, async_experts, readers, split_min, cost_aware, read_policy="rows", hint_window=0):
    """Keep row loading policies local to asynchronous Native Metal sessions."""
    if type(readers) is not int or readers not in (1, 2, 4):
        raise ValueError("Choose 1, 2 or 4 expert readers.")
    if type(read_policy) is not str or read_policy not in _READ_POLICIES:
        raise ValueError("Choose rows, projections or adaptive for expert reads.")
    if read_policy != "rows" and readers == 1:
        raise ValueError("Projection and adaptive reads require 2 or 4 expert readers.")
    if type(split_min) is not int or not 1 <= split_min <= 8:
        raise ValueError("Choose a split threshold from 1 to 8 misses.")
    if type(cost_aware) is not bool:
        raise ValueError("Cost-aware retention must be a boolean.")
    if type(hint_window) is not int or hint_window not in _HINT_WINDOWS:
        raise ValueError("Choose a read hint window of 0, 2048, 4096 or 8192 rows.")
    if ((readers != 1 or split_min != 1 or cost_aware or hint_window)
            and (native_metal is not True or async_experts is not True)):
        raise ValueError("Expert read options require Native Metal and asynchronous expert loading.")


def _streaming_minimum(mapped_layers, direct_groups, packed_experts, reserve_round, dynamic_reserve):
    """Whole MiB for complete layers, eight-row groups and the streamed pool."""
    if type(mapped_layers) is not int or not 0 <= mapped_layers <= 47:
        raise ValueError("Choose 1–47 mapped layers or zero to disable mapping.")
    if type(direct_groups) is not int or not 0 <= direct_groups <= 8:
        raise ValueError("Choose zero to eight direct groups per streamed layer.")
    if direct_groups and packed_experts is None:
        raise ValueError("Direct groups require a packed expert file.")
    if reserve_round and dynamic_reserve:
        raise ValueError("Choose fixed or dynamic decode reservation.")
    return 32 + 324 * mapped_layers + (81 * direct_groups * (48 - mapped_layers) + 3) // 4


def _expert_file(value, kind):
    if not isinstance(value, (str, Path)) or not value or str(value).startswith(("//", "\\\\")):
        raise ValueError(f"Select a trusted local {kind} expert file.")
    try:
        path = Path(value).expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError
    except (OSError, RuntimeError, ValueError):
        raise ValueError(f"Select an existing local {kind} expert file.") from None
    return str(path)


def _metal_options(expert_cache_mib, experimental_metal=False, adaptive_metal=False,
                   mapped_layers=0, native_metal=False, mixed_experts=None,
                   reserve_round=False, prefill_guard=False, packed_experts=None,
                   dynamic_reserve=False, direct_groups=0, *, async_experts=False,
                   readers=1, split_min=1, cost_aware=False, read_policy="rows", hint_window=0):
    """Only explicit opt-ins belong in a model worker's startup frame."""
    flags = (experimental_metal, adaptive_metal, native_metal, reserve_round, prefill_guard, dynamic_reserve)
    if any(type(flag) is not bool for flag in flags):
        raise ValueError("Metal decode options must be booleans.")
    _validate_reads(native_metal, async_experts, readers, split_min, cost_aware, read_policy, hint_window)
    minimum = _streaming_minimum(mapped_layers, direct_groups, packed_experts, reserve_round, dynamic_reserve)
    accelerate = bool(mapped_layers or native_metal or reserve_round or dynamic_reserve
                      or prefill_guard or packed_experts is not None)
    modes = sum((experimental_metal, adaptive_metal, accelerate, mixed_experts is not None))
    if modes > 1:
        raise ValueError("Adaptive Metal, experimental Metal and mixed experts each require a separate mode.")
    if not modes:
        return {}
    if not expert_cache_mib:
        raise ValueError("Metal decode options require an enabled local MLX expert cache.")
    if mixed_experts is not None:
        if expert_cache_mib < 324:
            raise ValueError("Mixed experts require at least 324 MiB of local cache.")
        return dict(mixed_experts=_expert_file(mixed_experts, "mixed"))
    if (mapped_layers or direct_groups) and expert_cache_mib < minimum:
        raise ValueError(f"Reserve at least {minimum} MiB for mappings and 32 MiB of streamed experts.")
    options = dict(experimental_metal=experimental_metal, adaptive_metal=adaptive_metal,
                   mapped_layers=mapped_layers, native_metal=native_metal,
                   reserve_round=reserve_round, prefill_guard=prefill_guard,
                   dynamic_reserve=dynamic_reserve, direct_groups=direct_groups, cost_aware=cost_aware,
                   hint_window=hint_window)
    if readers != 1:
        options["readers"] = readers
    if read_policy != "rows":
        options["read_policy"] = read_policy
    if split_min != 1:
        options["split_min"] = split_min
    if packed_experts is not None:
        options["packed_experts"] = _expert_file(packed_experts, "packed")
    return {key: value for key, value in options.items() if value}


def _wire_metal_options(request):
    """The local wire format omits disabled keys and never resolves relative input."""
    options = {k: request[k] for k in _METAL_FIELDS.intersection(request)}
    for key, value in options.items():
        if key in ("mixed_experts", "packed_experts"):
            if type(value) is not str or not Path(value).is_absolute():
                raise ValueError("Expected an absolute local expert file path.")
        elif key == "direct_groups":
            if type(value) is not int or not 1 <= value <= 8:
                raise ValueError("Omit direct_groups or use an integer from 1 to 8.")
        elif key == "mapped_layers":
            if type(value) is not int or not 1 <= value <= 47:
                raise ValueError("Omit mapped_layers or use an integer from 1 to 47.")
        elif key in ("readers", "split_min"):
            if value == 1:
                raise ValueError(f"Omit {key} when using the default.")
        elif key == "read_policy":
            if value == "rows":
                raise ValueError("Omit read_policy when using the default.")
        elif key == "hint_window":
            if value == 0:
                raise ValueError("Omit hint_window when using the default.")
        elif value is not True:
            raise ValueError("Only enabled Metal options belong in the startup request.")
    return _metal_options(request.get("expert_cache_mib", 0), async_experts=request.get("async_experts", False),
                          **options)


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

    def __init__(self, lease: Lease, cache_mib=0, prefetch=0):
        self._lease = lease
        self._cache = None
        self._block = None
        self.configure(cache_mib=cache_mib, prefetch=prefetch)
        self._digests = []
        self._size = self._count = 0
        self.bytes_written = self.bytes_read = 0
        self.read_ms = self.upload_ms = 0.0

    def configure(self, *, cache_mib=0, prefetch=0):
        """Start a cold policy on the same bank. Network totals remain cumulative."""
        _integer(cache_mib, 0, 512)
        _integer(prefetch, 0, 4)
        if prefetch and not cache_mib:
            raise ValueError("Prefetch requires a nonzero cache.")
        if self._cache is not None:
            if not self._block:
                raise RamoError("Expert storage has been released.")
            self._lease.status()
            self._cache.clear()
            self._cache = ExpertCache(self._count, self._size, cache_mib * MIB, prefetch)
        self._capacity, self._prefetch = cache_mib * MIB, prefetch

    def stats(self):
        return self._cache.stats() if self._cache else {}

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
        self._cache = ExpertCache(count, size, self._capacity, self._prefetch)

    def _read(self, index):
        if not self._block or self._cache is None:
            raise ProtocolError("Missing expert bank.")
        if self._capacity:
            # Even a fully cached layer must respect owner revocation.
            self._lease.status()
        return self._cache.read(index, self._load)

    def _load(self, index):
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
        if self._cache is not None:
            self._cache.clear()
        if self._block:
            self._block.release()
            self._block = None


class LocalModel:
    """Open a local MLX directory or CPU GGUF file. Use as a context manager.

    The path and CPU/GPU choices are local permissions. Each load, upload and
    generation has its own wall-clock timeout. Operations are single-threaded.
    """

    def __init__(self, backend, path, *, cpu=False, gpu=False, stream=False, context=2048, timeout=120,
                 resident_layers=None, gpu_layers=0, threads=None, expert_cache_mib=0, async_experts=False,
                 adaptive_cache=False, experimental_metal: bool = False, adaptive_metal: bool = False,
                 mapped_layers: int = 0, native_metal: bool = False, mixed_experts: Path | str | None = None,
                 reserve_round: bool = False, prefill_guard: bool = False, packed_experts: Path | str | None = None,
                 dynamic_reserve: bool = False, direct_groups: int = 0,
                 readers: int = 1, split_min: int = 1, cost_aware: bool = False, read_policy: str = "rows",
                 hint_window: int = 0):
        if backend not in ("mlx", "llama") or cpu is not True:
            raise ValueError("Select mlx or llama and explicitly allow local CPU use.")
        _integer(gpu_layers, -1, 65535)
        if threads is not None:
            _integer(threads, 1, min(256, os.cpu_count() or 1))
        if backend != "llama" and (gpu_layers or threads is not None):
            raise ValueError("GPU layer counts and CPU thread limits apply only to GGUF models.")
        if gpu is not (backend == "mlx" or bool(gpu_layers)):
            raise ValueError("Explicitly allow GPU use for MLX or a nonzero GGUF layer count.")
        self._layers, self._threads = gpu_layers, threads
        self.offloaded_layers = 0
        if type(stream) is not bool or (stream and backend != "mlx"):
            raise ValueError("Disk streaming requires an MLX Qwen3 MoE model.")
        if resident_layers is not None:
            _integer(resident_layers, 1, 255)
            if not stream:
                raise ValueError("A resident layer count requires expert streaming.")
        self._resident = resident_layers
        validate_cache(backend, stream, resident_layers, expert_cache_mib, async_experts, adaptive_cache)
        self._metal = _metal_options(expert_cache_mib, experimental_metal, adaptive_metal,
                                     mapped_layers, native_metal, mixed_experts,
                                     reserve_round, prefill_guard, packed_experts, dynamic_reserve, direct_groups,
                                     async_experts=async_experts, readers=readers, split_min=split_min,
                                     cost_aware=cost_aware, read_policy=read_policy, hint_window=hint_window)
        self._adaptive_cache = adaptive_cache
        self._cache_mib, self._async_experts = expert_cache_mib, async_experts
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
        self._emitting = False
        self.load_ms = None

    def __enter__(self):
        if self._child is not None or self._storage is not None:
            raise RamoError("This model is already open.")
        worker = Path(__file__).with_name("_model_worker.py")
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        env.pop("RAMO_API_KEY", None)
        started = time.perf_counter()
        self._owner = (os.getpid(), threading.get_ident())
        self._child = subprocess.Popen(
            [sys.executable, "-I", "-B", str(worker)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env=env, close_fds=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        options = {} if self._resident is None else dict(resident_layers=self._resident)
        if self._cache_mib:
            options.update(expert_cache_mib=self._cache_mib, async_experts=self._async_experts)
            if self._adaptive_cache:
                options["adaptive_cache"] = True
            options.update(self._metal)
        if self._layers:
            options["gpu_layers"] = self._layers
        if self._threads:
            options["threads"] = self._threads
        self._run("load", backend=self._backend, path=str(self._path), context=self._context,
                  stream=self._stream, **options)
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

    def _run(self, op, *, on_text=None, **args):
        self._check()
        if self._emitting:
            raise RamoError("Wait for the current generation to finish.")
        if on_text is not None:
            if not callable(on_text):
                raise ValueError("Use a callable for on_text.")
            args["deltas"] = True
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
                if op == "generate" and reply == {"context_limit": True}:
                    return None
                if op == "generate" and on_text is not None and "delta" in reply:
                    if not isinstance(reply["delta"], str) or not reply["delta"]:
                        raise ProtocolError("Invalid text fragment.")
                    self._emitting = True
                    try:
                        on_text(reply["delta"])
                    finally:
                        self._emitting = False
                    continue
                if "done" in reply:
                    if op in ("load", "attach", "remote", "stage", "placement") and reply["done"] is not True:
                        raise ProtocolError("Missing local model acknowledgement.")
                    if op == "load" and self._layers:
                        count = reply.get("offloaded")
                        if type(count) is not int or count < 1 or count > 65536:
                            raise ProtocolError("GPU offload was not confirmed.")
                        self.offloaded_layers = count
                    if op in ("attach", "remote", "stage") and not self._storage.bytes_written:
                        raise ProtocolError("The worker did not upload an expert bank.")
                    return reply["done"]
                if self._storage is None:
                    raise ProtocolError("No expert storage is active.")
                if isinstance(self._storage, RemoteExperts):
                    if op in ("remote", "stage") and "layout" in reply:
                        self._storage._upload(child.stdout, reply["layout"])
                        child.stdin.write(b"ok\n")
                    elif op == "generate" and "evaluate" in reply:
                        child.stdin.write(self._storage._evaluate(child.stdout, reply["evaluate"]))
                    else:
                        raise ProtocolError("Unexpected remote operation.")
                elif op == "attach" and "upload" in reply:
                    self._storage._upload(child.stdout, *reply["upload"])
                    child.stdin.write(b"ok\n")
                elif op == "generate" and "read" in reply:
                    child.stdin.write(self._storage._read(reply["read"]))
                elif op == "generate" and "observe" in reply:
                    self._storage._cache.observe(reply["observe"], self._storage._load)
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

    def generate(self, prompt: str | list[int] | tuple[int, ...], *, max_tokens=64, on_text=None) -> Generation:
        """Generate a fresh completion. Optional on_text receives decoded fragments in order."""
        limit = _integer(max_tokens, 1, min(1024, self._context - 1))
        if isinstance(prompt, str):
            if not prompt or len(prompt.encode("utf-8")) > 32768:
                raise ValueError("Provide 1 to 32768 UTF-8 bytes.")
        elif isinstance(prompt, (list, tuple)) and 0 < len(prompt) <= self._context - limit:
            prompt = [_integer(i, 0, 2**31 - 1) for i in prompt]
        else:
            raise ValueError("Provide nonempty text or token IDs within the context limit.")
        self._check()
        if isinstance(self._storage, ExpertStorage):
            self._storage._cache.reset_sequence()
        result = self._run("generate", prompt=prompt, limit=limit, on_text=on_text)
        if result is None:
            raise ValueError("Input and output exceed the selected context.")
        result["token_ids"] = tuple(result["token_ids"])
        return Generation(**result)

    def expert_cache_stats(self):
        """Return cumulative local cache counters for this open worker."""
        self._check()
        if not self._cache_mib:
            return {}
        stats = self._run("expert_cache_stats")
        fields = {"capacity_bytes", "resident_bytes", "peak_bytes", "hits", "misses",
                  "evictions", "bypassed", "overlap_batches"}
        if self._adaptive_cache:
            fields.update(("active_bytes", "resizes"))
        if (type(stats) is not dict or set(stats) != fields
                or any(type(v) is not int or v < 0 for v in stats.values())
                or stats["capacity_bytes"] != self._cache_mib * MIB
                or (self._adaptive_cache and (stats["active_bytes"] % MIB
                    or not max(32 * MIB, stats["resident_bytes"]) <= stats["active_bytes"] <= stats["capacity_bytes"]))
                or not stats["resident_bytes"] <= stats["peak_bytes"] <= stats["capacity_bytes"]
                or (stats["overlap_batches"] and (not self._async_experts or self._metal.get("split_min") == 8))):
            self.close()
            raise ProtocolError("Invalid local expert cache counters.")
        return stats

    def _check_delegation(self):
        self._check()
        if self._cache_mib:
            raise RamoError("Open a separate model without local expert caching for peer operations.")

    @contextmanager
    def experts(self, lease: Lease, *, layer: int, share_weights=False, cache_mib=0, prefetch=0):
        """Move one quantized Qwen3 MoE layer's experts to an approved storage grant.

        Exiting stops the model worker. Open a new local session to resume.
        """
        self._check_delegation()
        if self._backend != "mlx" or share_weights is not True or self._storage is not None:
            raise RamoError("One MLX expert bank requires explicit permission to share weights.")
        if not isinstance(lease, Lease) or lease.terms.workload != "blocks":
            raise RamoError("Select an approved application memory grant.")
        _integer(layer, 0, 255)
        storage = self._storage = ExpertStorage(lease, cache_mib, prefetch)
        try:
            start = time.perf_counter()
            self._run("attach", layer=layer)
            storage.upload_ms = (time.perf_counter() - start) * 1000
            yield storage
        finally:
            self.close()
            self._storage = None
            storage._release()

    @contextmanager
    def remote_experts(self, lease: Lease, *, layer: int, share_weights=False, share_activations=False,
                       compare=False):
        """Delegate one Qwen3 feed-forward layer. The peer sees sensitive model inputs."""
        self._check_delegation()
        if (self._backend != "mlx" or self._storage is not None or type(compare) is not bool
                or share_weights is not True or share_activations is not True):
            raise RamoError("Explicitly allow sharing both MLX weights and activations.")
        if not isinstance(lease, Lease) or lease.terms.workload != "qwen":
            raise RamoError("Select an approved Qwen compute grant.")
        _integer(layer, 0, 255)
        with self._delegate(RemoteExperts(lease), "remote", layer=layer, compare=compare) as storage:
            yield storage

    @contextmanager
    def remote_stage(self, lease: Lease, *, layer: int, layers: int, share_weights=False,
                     share_activations=False, compare=False):
        """Delegate consecutive full decoder layers. Hidden states can reveal tokens."""
        self._check_delegation()
        if (self._backend != "mlx" or self._storage is not None or type(compare) is not bool
                or share_weights is not True or share_activations is not True):
            raise RamoError("Explicitly allow sharing both MLX weights and hidden states.")
        if not isinstance(lease, Lease) or lease.terms.workload != "stage":
            raise RamoError("Select an approved decoder stage grant.")
        _integer(layer, 0, 47)
        stage = RemoteStage(lease, layers)
        resident = self._resident or (24 if self._stream else 48)
        if self._context > STAGE_CONTEXT or layer + layers > min(48, resident):
            raise ValueError("Choose resident layers with context at most 4096.")
        with self._delegate(stage, "stage", layer=layer, layers=layers, compare=compare) as storage:
            yield storage

    @contextmanager
    def _delegate(self, storage, op, **args):
        self._storage = storage
        try:
            start = time.perf_counter()
            self._run(op, **args)
            storage.upload_ms = (time.perf_counter() - start) * 1000
            yield storage
        except BaseException:
            # Never retry a partial transfer or replay a failed model call.
            if storage._layout is not None:
                storage._lease.close()
            raise
        else:
            storage._release()
        finally:
            self.close()
            self._storage = None
