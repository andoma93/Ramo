"""One lease's verified expert records, used on the SDK owner's thread."""

from collections.abc import Callable

Loader = Callable[[int], bytes]
_MIB = 1024 * 1024


def _integer(value: int, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"Expected an integer between {low} and {high}.")
    return value


class ExpertCache:
    """Bound retained payload bytes independently of the loader's staging buffer.

    The caller checks lease validity even on hits. The loader authenticates every
    new record. Only demand reads change popularity or count as useful prefetches.
    """

    def __init__(self, count: int, size: int, capacity: int, prefetch: int):
        self._count = _integer(count, 1, 256)
        self._size = _integer(size, 1, 16 * _MIB)
        self._slots = min(count, _integer(capacity, 0, 512 * _MIB) // size)
        self._prefetch = _integer(prefetch, 0, 4)
        self._hits = self._misses = self._evictions = 0
        self._prefetched = self._useful = self._peak = self._steps = 0
        self.clear()

    def clear(self) -> None:
        """Drop all records and learned state. Keep cumulative statistics."""
        self._records: dict[int, bytes] = {}
        self._unused: set[int] = set()
        self._heat = bytearray(self._count)
        self._trials = bytearray(self._count)
        self._next: dict[int, bytearray] = {}
        self._pause = 0
        self.reset_sequence()

    def reset_sequence(self) -> None:
        """Keep learned transitions but never connect two separate generations."""
        self._previous: frozenset[int] = frozenset()
        self._predicted: set[int] = set()

    def stats(self) -> dict[str, int]:
        return dict(hits=self._hits, misses=self._misses, evictions=self._evictions,
                    prefetched=self._prefetched, useful=self._useful,
                    resident_bytes=len(self._records) * self._size, peak_bytes=self._peak,
                    steps=self._steps, unused=self._prefetched - self._useful)

    def _load(self, index: int, loader: Loader) -> bytes:
        data = loader(index)
        if type(data) is not bytes or len(data) != self._size:
            raise ValueError("Expected one complete immutable expert record.")
        return data

    def _store(self, index: int, data: bytes, victim: int | None) -> None:
        if victim is not None:
            del self._records[victim]
            self._unused.discard(victim)
            self._evictions += 1
        self._records[index] = data
        self._heat[index] = 0
        self._peak = max(self._peak, len(self._records) * self._size)

    def read(self, index: int, loader: Loader) -> bytes:
        """Fetch exactly the requested expert, without predicting its neighbors."""
        _integer(index, 0, self._count - 1)
        if index in self._records:
            self._hits += 1
            # Reinsert to order equal-frequency records by last demand.
            data = self._records.pop(index)
            self._records[index] = data
            if index in self._unused:
                self._unused.remove(index)
                self._useful += 1
            else:
                self._heat[index] = min(15, self._heat[index] + 1)
        else:
            data = self._load(index, loader)
            self._misses += 1
            if self._slots:
                victim = (min(self._records, key=self._heat.__getitem__)
                          if len(self._records) == self._slots else None)
                self._store(index, data, victim)

        # Let old hot sets lose priority after a routing change.
        if self._slots and (self._hits + self._misses) % max(8, 2 * self._slots) == 0:
            for i in self._records:
                self._heat[i] //= 2
        return data

    def observe(self, active: list[int], loader: Loader) -> None:
        """Learn the completed step, then optionally stage next-step candidates."""
        if not isinstance(active, list) or len(active) > self._count:
            raise ValueError("Expected a list of active expert IDs.")
        current = frozenset(_integer(i, 0, self._count - 1) for i in active)
        if len(current) != len(active):
            raise ValueError("Repeated expert in the active set.")
        self._steps += 1
        if not self._prefetch or not self._slots:
            return

        # A row counts next-step inclusion, once per expert per step. Halving
        # at 16 observations adapts to drift and bounds the table at 256² bytes.
        for src in self._previous:
            if src not in self._next:
                self._next[src] = bytearray(self._count)
            row = self._next[src]
            if self._trials[src] == 16:
                self._trials[src] //= 2
                for i in range(self._count):
                    row[i] //= 2
            self._trials[src] += 1
            for i in current:
                row[i] += 1
        self._previous = current

        if not self._predicted.issubset(current):
            self._pause = 8
        self._predicted.clear()
        if self._pause:
            self._pause -= 1
            return

        # One speculative record per eight successful demand misses. Its
        # credit returns only when a read consumes it before eviction.
        budget = min(self._prefetch, self._misses // 8 - (self._prefetched - self._useful))
        sources = [i for i in current if self._trials[i] >= 3]
        if budget <= 0 or not sources or len(self._records) == self._count:
            return
        trials = sum(self._trials[i] for i in sources)
        choices = []
        for i in range(self._count):
            if i in self._records or i in current:
                continue
            support = sum(self._next[src][i] for src in sources)
            if 4 * support >= 3 * trials:
                choices.append((-support, i))

        # Never displace a reused or currently active record for a prediction.
        # Snapshot the victims so guesses cannot evict each other in this step.
        cold = iter([i for i in self._records if not self._heat[i] and i not in current])
        for _, index in sorted(choices)[:budget]:
            victim = None
            if len(self._records) == self._slots:
                victim = next(cold, None)
                if victim is None:
                    break
            self._store(index, self._load(index, loader), victim)
            self._unused.add(index)
            self._predicted.add(index)
            self._prefetched += 1
