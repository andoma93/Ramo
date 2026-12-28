"""Opt-in statistics for one pair of local Qwen3 answers.

Mark each prompt prefix with prefill() and every forward that generates a
token with step(lane, index). Pass lane=None for a grouped forward. Call
kv(*live_caches) before dropping either cache. Read report() after the block.
Host counters cover the whole process during the pair. Route counts cover
only streamed layers and include the first output position of each answer.
"""

from contextlib import contextmanager
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "sdk" / "ramo"))
from _macos_io import delta, snapshot


TOP = 8


class PairProfile:
    def __init__(self, first, layers, steps):
        self.first = first
        self.layers = layers
        self.steps = steps
        self._position = None
        self._pending = {}
        self._done = set()
        self._shared = [0] * (layers - first)
        self._prefill = self._decode = self._hits = 0
        self._kv_count = self._kv_bytes = self._kv_used = 0
        self._result = None

    def prefill(self):
        self._position = None

    def step(self, lane, index):
        if lane not in (0, 1, None) or type(index) is not int or not 0 <= index < self.steps:
            raise ValueError("Expected a paired decode position.")
        self._position = lane, index

    def kv(self, *caches):
        """Measure MLX's full KV tensors and the populated prefix without reading values."""
        if not 1 <= len(caches) <= 2 or len({id(c) for c in caches}) != len(caches):
            raise ValueError("Expected one or two distinct active KV caches.")
        allocated = used = 0
        for cache in caches:
            if len(cache) != self.layers:
                raise ValueError("Incomplete attention cache.")
            for entry in cache:
                for tensor in (entry.keys, entry.values):
                    if tensor is None or not 0 < entry.offset <= tensor.shape[-2]:
                        raise ValueError("Expected populated, unquantized attention caches.")
                    allocated += tensor.nbytes
                    used += tensor.nbytes * entry.offset // tensor.shape[-2]
        self._kv_count = max(self._kv_count, len(caches))
        self._kv_bytes = max(self._kv_bytes, int(allocated))
        self._kv_used = max(self._kv_used, int(used))

    def observe_rows(self, layer, hits, missing, prefill, promote):
        # The SDK sees grouped calls as prefill. The forward's explicit
        # position marker is authoritative for the phase and lane.
        if not self.first <= layer < self.layers:
            raise ValueError("Unexpected streamed layer.")
        self._hits += len(hits)
        if self._position is None:
            self._prefill += len(missing)
            return
        self._decode += len(missing)
        lane, index = self._position
        key = layer, index
        size = len(hits) + len(missing)
        if key in self._done:
            raise ValueError("Duplicate paired route.")
        if lane is None:
            # The cache resolves the union of the two eight-way selections.
            if not TOP <= size <= 2 * TOP or key in self._pending:
                raise ValueError("Expected two complete grouped selections.")
            shared = 2 * TOP - size
        else:
            if size != TOP:
                raise ValueError("Expected eight selected experts.")
            ids = frozenset(hits).union(missing)
            other = self._pending.pop(key, None)
            if other is None:
                self._pending[key] = lane, ids
                return
            if lane == other[0]:
                raise ValueError("Duplicate single-lane route.")
            shared = len(ids.intersection(other[1]))
        self._done.add(key)
        self._shared[layer - self.first] += shared

    def finish(self, cache, before, io):
        after = cache.stats()
        counts = {key: after[key] - before[key] for key in ("hits", "misses", "evictions", "bypassed")}
        pairs = self.steps * len(self._shared)
        if (len(self._done) != pairs or self._pending or not self._kv_count
                or counts.pop("bypassed") or counts["hits"] != self._hits
                or counts["misses"] != self._prefill + self._decode):
            raise ValueError("Incomplete pair, expert or attention measurements.")
        host = {key: io[key] for key in ("minor_faults", "major_faults", "pageins", "disk_read_bytes", "cpu_ns")}
        self._result = dict(steps=self.steps, first_streamed_layer=self.first, streamed_layers=len(self._shared),
                            shared_ids=sum(self._shared), shared_by_layer=self._shared, decode_routes=2 * TOP * pairs,
                            prefill_loads=self._prefill, decode_loads=self._decode,
                            copied_bytes=counts["misses"] * cache.size, decode_copy_bytes=self._decode * cache.size,
                            kv_caches=self._kv_count, kv_bytes=self._kv_bytes, kv_used_bytes=self._kv_used,
                            **counts, **host)

    def report(self):
        if self._result is None:
            raise ValueError("Finish both answers before reading the pair profile.")
        return self._result


@contextmanager
def observe(backend, *, steps=32):
    """Temporarily attach an observer to one pool, without changing SDK classes."""
    layout, cache = backend._layout, backend._pool.cache
    if (cache.observer is not None or not layout or layout.mixed or layout.direct_groups
            or type(steps) is not int or steps < 1):
        raise ValueError("Expected an idle four-bit pool with complete streamed layers.")
    profile = PairProfile(layout.mapped, len(layout.layers), steps)
    before = cache.stats()
    start = snapshot()
    inherited = "observer" not in vars(cache)
    cache.observer = profile.observe_rows
    try:
        yield profile
        if backend._pool.cache is not cache:
            raise ValueError("Expert pool changed during the pair.")
        profile.finish(cache, before, delta(start, snapshot()))
    finally:
        if inherited:
            del cache.observer
        else:
            cache.observer = None
        profile._pending.clear()
