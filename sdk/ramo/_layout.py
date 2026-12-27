"""Bounded file-backed layers and split-precision local expert pools."""

from copy import copy
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from ._adaptive import MIB, check_pressure
from ._macos_io import snapshot


def split_budget(capacity, full_size, low_size, hot):
    """Leave room for every unique row of one layer in each pool."""
    minimum = full_size * hot
    maximum = capacity - low_size * (128 - hot)
    if maximum < minimum:
        raise MemoryError("Insufficient active cache for mixed expert streaming.")
    # Frequently routed rows and rare rows have separate eviction queues.
    # Give hot rows a majority, but stop at their complete working set.
    full = min(maximum, max(minimum, capacity * 55 // 100), minimum * 48)
    return full, capacity - full


class DirectBank:
    """Share the exact source bytes. Never expose a mutable view or gather on the host."""

    def __init__(self, bank):
        self.bank = bank.bank
        self.accesses = 0
        for field, (data, offset, n) in zip(bank.fields, bank.spans):
            proj, key, _, _, shape, dtype, _ = field
            source = np.frombuffer(data, np.uint8, n * bank.count, offset)
            if source.flags.writeable:
                raise ValueError("Expected read-only mapped experts.")
            raw = mx.from_dlpack(source, copy=False)
            if not np.shares_memory(source, np.asarray(raw)):
                raise ValueError("Zero-copy imports unavailable.")
            proj[key] = raw.view(dtype).reshape(bank.count, *shape)

    def __call__(self, x, indices):
        self.accesses += indices.size
        return self.bank(x, indices)


def _low_bank(bank, mixed, pool):
    """Rebind a shallow copy of the validated SwitchGLU to lower-bit tables."""
    cold = copy(bank)
    cold.bank = copy(bank.bank)
    cold.pool = pool
    cold.count = mixed.cold
    cold.spans = mixed.spans[bank.layer]
    cold.fields = []
    cold.size = 0
    for name in ("gate_proj", "up_proj", "down_proj"):
        proj = copy(bank.bank[name])
        proj.bits = mixed.bits
        cold.bank[name] = proj
    for field, (n, shape, dtype) in zip(bank.fields, pool.layout):
        _, key, _, _, _, _, name = field
        cold.fields.append((cold.bank[name], key, cold.size, n, shape, dtype, name))
        cold.size += n
    cold._bind()
    return cold


def _cold_layout(bank, mixed):
    fields = []
    size = 0
    for field, (_, _, n) in zip(bank.fields, mixed.spans[0]):
        _, key, _, _, (rows, cols), dtype, name = field
        if key == "weight":
            cols = cols * mixed.bits // 4
        if n != rows * cols * dtype.size:
            raise ValueError("Inconsistent cold projection shape.")
        fields.append((None, key, size, n, (rows, cols), dtype, name))
        size += n
    return SimpleNamespace(fields=fields, size=size)


class MixedBank:
    """Run each route once at its assigned precision and restore the original order."""

    def __init__(self, bank, mixed, pool):
        self.full = bank
        self.cold = _low_bank(bank, mixed, pool)
        self.lookup = np.asarray(mixed.lookup[bank.layer], dtype=np.int32)
        self.accesses = self.lower = 0

    def __call__(self, x, indices):
        ids = np.asarray(indices).reshape(-1)
        if not len(ids) or ids.min() < 0 or ids.max() >= len(self.lookup):
            raise ValueError("Invalid mixed route.")
        low = self.lookup[ids]
        self.accesses += ids.size
        cold = np.flatnonzero(low >= 0)
        self.lower += cold.size
        if not cold.size:
            return self.full(x, indices)
        if cold.size == ids.size:
            return self.cold(x, mx.array(low.reshape(indices.shape), dtype=mx.uint32))
        hot = np.flatnonzero(low < 0)
        single = ids.size == indices.shape[-1]

        def run(bank, slots, positions):
            if single:
                selected = x
                route = slots.reshape(1, 1, -1)
            else:
                token = mx.array(positions // indices.shape[-1], dtype=mx.uint32)
                selected = mx.take(x.reshape(-1, x.shape[-1]), token, axis=0)[None, :]
                route = slots.reshape(1, -1, 1)
            return bank(selected, mx.array(route, dtype=mx.uint32)).reshape(-1, x.shape[-1])

        a = run(self.full, ids[hot], hot)
        b = run(self.cold, low[cold], cold)
        order = np.argsort(np.concatenate((hot, cold)))
        y = mx.take(mx.concatenate((a, b)), mx.array(order, dtype=mx.uint32), axis=0)
        return y.reshape(*indices.shape, x.shape[-1])


class ExpertLayout:
    """One local worker. Mapped bytes and both precisions share the caller's ceiling."""

    def __init__(self, backend, *, mapped=0, native=False, mixed=None, packed=None,
                 reserve_round=False, prefill_guard=False):
        self.layers = backend.model.model.layers
        self.banks = [block.mlp.switch_mlp for block in self.layers]
        self.mapped = mapped
        self.native = native
        self.mixed = mixed
        self.packed = packed
        self.reserve_round = reserve_round
        self.prefill_guard = prefill_guard
        self.direct_bytes = mapped * self.banks[0].size * 128
        self.low = self.high = None
        self.bound = []
        self.prior = dict(hits=0, misses=0, evictions=0, bypassed=0, overlap_batches=0)
        self.peak = 0
        self.direct = self.routed = self.lower = 0

    def allocate(self, backend, target):
        from ._mlx import _ExpertPool
        primary = self.banks[0]
        self.capacity = target * MIB
        full = self.capacity - self.direct_bytes
        if full < 32 * MIB:
            raise MemoryError("Insufficient active cache for the selected mapped layers.")
        options = dict(asynchronous=backend._asynchronous, adaptive=bool(backend._budget))
        count = len(self.layers) - self.mapped
        if self.mixed:
            layout = _cold_layout(primary, self.mixed)
            full, low = split_budget(full, primary.size, layout.size, self.mixed.hot)
            self.low = _ExpertPool(layout, low, count * self.mixed.cold, round_size=count * 8, **options)
        experts = self.mixed.hot if self.mixed else 128
        self.high = _ExpertPool(primary, full, count * experts, round_size=count * 8, **options)
        self.high.cache.configure_streaming(count, reserve_round=self.reserve_round,
                                            prefill_guard=self.prefill_guard)
        for i, (block, bank) in enumerate(zip(self.layers, self.banks)):
            if i < self.mapped:
                check_pressure(snapshot()["pressure_level"])
                current = DirectBank(bank)
            else:
                bank.pool = self.high
                bank.native_enabled = self.native
                if self.packed:
                    if self.packed.size != bank.size or bank.count != 128:
                        raise ValueError("Packed expert and model layouts differ.")
                    base = self.packed.offset + i * bank.count * bank.size
                    bank.packed_span = (self.packed.data, base, bank.size)
                bank._bind()
                current = MixedBank(bank, self.mixed, self.low) if self.mixed else bank
            self.bound.append(current)
            block.mlp.switch_mlp = current
        return self.high

    def counters(self):
        return dict(mapped_routes=self.direct + sum(b.accesses for b in self.bound[:self.mapped]),
                    mixed_routes=self.routed + sum(b.accesses for b in self.bound if isinstance(b, MixedBank)),
                    low_routes=self.lower + sum(b.lower for b in self.bound if isinstance(b, MixedBank)))

    def stats(self):
        pools = [p.cache.stats() for p in (self.high, self.low) if p]
        resident = self.direct_bytes + sum(p["resident_bytes"] for p in pools)
        self.peak = max(self.peak, self.direct_bytes + sum(p["peak_bytes"] for p in pools))
        result = {k: v + sum(p[k] for p in pools) for k, v in self.prior.items()}
        result["hits"] += sum(b.accesses for b in self.bound[:self.mapped])
        return dict(result, capacity_bytes=self.capacity, resident_bytes=resident, peak_bytes=self.peak)

    def release(self):
        from ._mlx import generation_stream
        for pool in (self.high, self.low):
            if pool:
                pool.drain()
        mx.synchronize(generation_stream)
        mx.synchronize()
        stats = self.stats()
        for key in self.prior:
            self.prior[key] = stats[key]
        self.prior["evictions"] += sum(p.cache.stats()["resident_bytes"] // p.cache.size
                                       for p in (self.high, self.low) if p)
        counts = self.counters()
        self.direct = counts["mapped_routes"]
        self.routed = counts["mixed_routes"]
        self.lower = counts["low_routes"]
        for b in self.bound:
            if isinstance(b, MixedBank):
                b.cold._drop()
        self.bound.clear()
        for block, bank in zip(self.layers, self.banks):
            block.mlp.switch_mlp = bank
            bank._drop()
            bank.packed_span = None
        for pool in (self.high, self.low):
            if pool:
                pool.close()
        self.high = self.low = None
