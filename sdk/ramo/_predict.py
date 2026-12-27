"""Causal, generation-local read advice for streamed Qwen3 expert pools."""

from copy import copy


class Predictor:
    """Hint one missing row based on a gate forecast or four consecutive uses.

    Call on the model thread before resolving each single-position route.
    Never resolve, load, evict or reorder a cache entry here. Only the next
    real route can confirm a match, and a match says nothing about disk I/O.
    """

    def __init__(self):
        self._hints = self._matches = 0
        self.reset()

    def reset(self):
        """Drop all route information and borrowed references at both request boundaries."""
        self._runs = {}
        self._next = 0
        self._pending = None
        self._recent = self._observed = 0
        self._sent = self._limit = 0
        self._reader = None
        self.forecast = None

    def stats(self):
        return dict(prefetch_hints=self._hints, prefetch_matches=self._matches)

    def _budget(self, size):
        # Warm up conservatively. Back off below 50% precision over the last
        # eight attempts. The byte limit counts the proposed logical rows.
        limit = 4
        if self._observed >= 8:
            hits = self._recent.bit_count()
            limit = 8 if hits >= 6 else 4 if hits >= 4 else 1
        return min(limit, (24 * 1024**2) // size)

    def observe(self, layer, ids, cache, advice, spans):
        """Observe validated unique IDs and spans, never prompt text or activations."""
        if not advice or not advice.enabled or (self._reader is not None and not self._reader.enabled):
            return
        layers = len(spans)
        if (layer != self._next or not 0 <= layer < layers <= 64
                or not 1 <= len(ids) <= 8 or cache.slots < 8):
            # A gap, prefill or unsupported model invalidates the run lengths.
            self.reset()
            return
        forecast, self.forecast = self.forecast, None
        self._next = (layer + 1) % layers
        if layer == 0:
            self._sent = 0
            self._limit = self._budget(cache.size)
        if self._pending is not None:
            key = self._pending
            self._pending = None
            matched = (key[0] == layer and key[1] in ids
                       and key not in cache._hot and key not in cache._cold)
            self._matches += matched
            self._recent = ((self._recent << 1) | matched) & 255
            self._observed += 1

        # No cross-token wrap. Each prediction targets the next invocation
        # of the following layer, never a speculative extra generation step.
        temporal = cache.slots < 4 * layers * 8
        if layer and temporal:
            prior = self._runs.get(layer, {})
            self._runs[layer] = {i: min(8, prior.get(i, 0) + 1) for i in ids}
        if not self._next or not self._limit or self._sent * layers > layer * self._limit:
            return

        # Spread the quota across the pass. Break ties in the previous route's order.
        candidate, best = None, 3
        if forecast:
            for i in reversed(forecast):
                key = (self._next, i)
                if key not in cache._hot and key not in cache._cold:
                    candidate = key
                    break
        for i, count in self._runs.get(self._next, {}).items():
            if count > best:
                key = (self._next, i)
                if key not in cache._hot and key not in cache._cold:
                    candidate, best = key, count
        if candidate is None:
            return
        if self._reader is None:
            # Borrow the same opened mappings until reset. Never close them.
            # Keep advisory failures and counters separate from demand reads.
            self._reader = copy(advice)
        before = self._reader.submissions
        self._reader.submit(spans[self._next], (candidate[1],))
        if self._reader.enabled and self._reader.submissions > before:
            self._pending = candidate
            self._hints += 1
            self._sent += 1
