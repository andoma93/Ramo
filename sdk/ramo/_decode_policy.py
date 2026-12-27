"""Request-local proposals and measured choices for the streamed MLX decoder."""


class PromptLookup:
    """Propose continuations of a suffix found earlier in this request only."""

    def __init__(self, prompt):
        self.pause = 0
        self._index(prompt)

    def _index(self, prompt):
        self.ids = []
        self.positions = {}
        # A long context must not turn each proposal into a context scan.
        for token in prompt[-2048:]:
            self.append(token)

    def append(self, token):
        # Index a suffix only after its continuation has become known.
        n = len(self.ids)
        for width in range(4, min(n, 6) + 1):
            self.positions[tuple(self.ids[-width:])] = n
        self.ids.append(token)
        if len(self.ids) > 4096:
            self._index(self.ids)

    def propose(self, room):
        if self.pause:
            self.pause -= 1
            return []
        if room < 2:
            return []
        for width in range(min(6, len(self.ids)), 3, -1):
            pos = self.positions.get(tuple(self.ids[-width:]))
            if pos is not None:
                # Short matches led to many rejected reads. Start with one
                # prediction at four tokens and increase with more evidence.
                length = min(room - 1, width - 3)
                return self.ids[pos:pos + length]
        return []

    def feedback(self, proposed, accepted):
        if proposed and not accepted:
            self.pause = 6


def verify(draft, predictions, eos, cache):
    """Commit a matching prefix and the target's next token, trimming every KV."""
    if len(predictions) != len(draft) + 1:
        raise RuntimeError("Expected one target prediction per input position.")
    accepted = 0
    for guessed, actual in zip(draft, predictions):
        if actual in eos or guessed != actual:
            break
        accepted += 1
    discarded = len(draft) - accepted
    if discarded:
        for entry in cache:
            if entry.trim(discarded) != discarded:
                raise RuntimeError("Could not discard unverified attention positions.")
    return predictions[:accepted + 1]


class DecodePolicy:
    """Select a local path in short windows without retaining routes or text."""

    def __init__(self, *, automatic=True, speculative=True, topic=True):
        self.automatic, self.speculative, self.topic = automatic, speculative, topic
        self.counts = dict(spec_attempts=0, spec_proposed=0, spec_accepted=0, spec_rejected=0,
                           auto_routed=0, auto_prefetched=0, auto_fused=0, auto_switches=0)
        self.reset()

    def reset(self):
        self.mode = "fused"
        self.elapsed = self.steps = self.missing = 0
        self.trial = None
        self.backoff = 0

    def record(self, proposed, accepted):
        self.counts["spec_attempts"] += 1
        self.counts["spec_proposed"] += proposed
        self.counts["spec_accepted"] += accepted
        self.counts["spec_rejected"] += proposed - accepted

    def observe(self, seconds, misses, advice):
        """Measure completed single-position passes only, excluding prefill and yields."""
        if not self.automatic:
            return
        self.counts["auto_fused"] += 1
        self.counts["auto_routed"] += self.mode != "fused"
        self.counts["auto_prefetched"] += self.mode == "forecast"
        self.steps += 1
        self.elapsed += seconds
        self.missing += misses
        if self.steps < 6:
            return
        average = self.elapsed / self.steps
        miss_rate = self.missing / (384 * self.steps)
        self.elapsed = self.steps = self.missing = 0
        # Group hot layers when most rows already reside in the pool. Admit
        # an occasional prefetch trial only when misses and delay coincide.
        mode = self.mode
        if self.backoff:
            self.backoff -= 1
        if miss_rate <= 0.035:
            mode = "group"
        elif mode == "forecast":
            if not advice or miss_rate < 0.10 or average >= self.trial:
                mode = "fused"
                self.backoff = 4
        elif advice and not self.backoff and miss_rate >= 0.12 and average > 1 / 35:
            self.trial = average
            mode = "forecast"
        elif miss_rate >= 0.06:
            mode = "fused"
        if mode != self.mode:
            self.counts["auto_switches"] += 1
            self.mode = mode
