"""Request-boundary sizing for the local expert pool. No peer grants."""

import os

from ._macos_io import snapshot

MIB = 1024**2


def check_pressure(level):
    if type(level) is not int or level != 1:
        raise MemoryError("Adaptive caching requires normal macOS memory pressure.")


class AdaptiveBudget:
    """Keep the caller's ceiling and the active MLX allocation distinct."""

    def __init__(self, ceiling, physical_mib=None):
        if physical_mib is None:
            physical_mib = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // MIB
        if type(ceiling) is not int or not 32 <= ceiling <= 65536 or physical_mib <= 0:
            raise ValueError("Invalid adaptive cache budget.")
        self.ceiling = ceiling
        self.maximum = min(ceiling, physical_mib // 4)
        self.reserve = max(2048, physical_mib // 8)
        self.roomy = 0
        self.changes = 0

    def choose(self, current=0, resident=0, *, evicted=False):
        sample = snapshot()
        check_pressure(sample["pressure_level"])
        available = sample.get("available_bytes")
        if type(available) is not int or available <= 0:
            raise MemoryError("Cannot estimate available RAM for the expert cache.")
        free = available // MIB
        # At startup the non-expert weights have not been evaluated yet.
        # On later requests only credit the payload that is already in use.
        room = free - self.reserve + min(current, resident // MIB)
        if not current:
            room -= 1024
        target = min(self.maximum, room)
        if target < 32:
            raise MemoryError("Insufficient RAM for adaptive expert streaming.")
        if target < self.maximum and target >= 256:
            target = target // 256 * 256
        if not current:
            return target
        if target < current:
            self.roomy = 0
            self.changes += 1
            return target
        # Avoid replacing a warm pool in response to routine fluctuations.
        # Two observations and actual capacity evictions justify a cold fill.
        if evicted and target - current >= max(512, current // 5):
            self.roomy += 1
            if self.roomy >= 2:
                self.roomy = 0
                self.changes += 1
                return target
        else:
            self.roomy = 0
        return current
