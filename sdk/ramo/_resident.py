"""Per-model segmented LRU for read-only local experts across decoder layers."""

from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor


def validate_cache(backend, stream, resident_layers, expert_cache_mib, async_experts, adaptive_cache=False):
    if type(adaptive_cache) is not bool or (adaptive_cache and not expert_cache_mib):
        raise ValueError("Adaptive sizing requires a positive local expert cache budget.")
    if (type(expert_cache_mib) is not int
            or (expert_cache_mib != 0 and not 32 <= expert_cache_mib <= 65536)
            or type(async_experts) is not bool or (async_experts and not expert_cache_mib)):
        raise ValueError("Use 32–65536 MiB for expert caching or zero to disable it and async loading.")
    if expert_cache_mib and (backend != "mlx" or stream is not True or resident_layers is not None):
        raise ValueError("Expert caching requires streamed MLX with no fixed resident layers.")


def prefill_priority(route, limit):
    """Choose repeated rows first. Counter retains first-seen order on ties."""
    return {i for i, _ in Counter(reversed(route)).most_common(limit)}


class GlobalExpertCache:
    """Assign fixed-size slots in a single pool. Only the owner changes metadata."""

    # Optional benchmark observer. Production workers retain no extra routes.
    observer = None

    def __init__(self, capacity, size, count, asynchronous=False, *, round_size=0, adaptive=False):
        self.capacity, self.size = capacity, size
        self.slots = min(capacity // size, count)
        self._free = list(reversed(range(self.slots)))
        self._reader = ThreadPoolExecutor(1, thread_name_prefix="ramo-read") if asynchronous else None
        self._cold, self._hot = OrderedDict(), OrderedDict()
        # A large adaptive pool can protect a larger working set when a
        # different prompt scans through many rarely used expert rows.
        self._protected = (self.slots * 85 // 100 if adaptive and 0 < 4 * round_size <= self.slots
                           else self.slots * 3 // 4)
        # A scan longer than the entire pool can evict every row before
        # its next use. Keep just the last selection per layer in that case.
        self._previous = {} if self.slots < round_size else None
        self._hits = self._misses = self._evictions = self._bypassed = self._overlap = self._peak = 0
        self._closed = False
        self.slot_map = None
        self._topic = None
        self._topic_limit = count
        self._default_protected = self._protected
        self._admission_age = self.slots // 4 if 0 < 4 * round_size <= self.slots else 0
        self._loaded_at = None
        self._topic_requests = self._topic_demotions = self._topic_promotions = 0
        self.prefill_limit = 0

    def configure_streaming(self, layers, *, reserve_round=False, prefill_guard=False):
        """Set the partition before the first load, including after an adaptive resize."""
        if (self._closed or self._hot or self._cold or type(layers) is not int or layers < 1
                or type(reserve_round) is not bool or type(prefill_guard) is not bool):
            raise ValueError("Configure a fresh cache with a positive streamed layer count.")
        routes = layers * 8
        if reserve_round and self.slots >= routes:
            self._protected = min(self._protected, self.slots - routes)
            self._default_protected = self._protected
        if prefill_guard:
            # At most half a fair layer share gets first-pass protection.
            # The other half stays available to earlier and later decode rows.
            self.prefill_limit = max(1, self.slots // (2 * layers))

    def begin_topic(self):
        """Start a new request without moving weights or reserving slots."""
        if self._closed or self._topic is not None:
            raise RuntimeError("Expected an idle expert cache.")
        self._topic = {}
        self._topic_room = self._topic_limit
        self._topic_requests += 1
        if self._admission_age:
            self._protected = self.slots * 3 // 4
        if self._previous is not None:
            self._previous.clear()
        # A recently loaded row may still be cheap to recover from the OS
        # file cache. Use one pool turnover as a proxy for page age. Give
        # older rows a second chance without pinning them or probing the OS.
        if self._loaded_at is None:
            self._loaded_at = [self._misses] * self.slots
        cutoff = self._misses - self.slots
        recent = [key for key, slot in self._hot.items() if self._loaded_at[slot] > cutoff]
        older = [key for key, slot in self._cold.items() if self._loaded_at[slot] <= cutoff]
        for key in recent:
            self._cold[key] = self._hot.pop(key)
        for key in older:
            self._protect(key, self._cold.pop(key))
        self._topic_demotions += len(recent)

    def end_topic(self):
        """Discard the first-pass routes, retaining only ordinary cache state."""
        if self._topic is not None and self._previous is not None:
            self._previous.clear()
        self._topic = None
        self._protected = self._default_protected

    def topic_stats(self):
        return dict(topic_requests=self._topic_requests, topic_demotions=self._topic_demotions,
                    topic_promotions=self._topic_promotions)

    def _topic_route(self, layer, ids):
        # Remember only the first successful selection per layer. A long
        # prefill can evict a selected record before decode reuses it.
        first = self._topic.get(layer)
        if first is None and ids and len(ids) <= self._topic_room:
            self._topic[layer] = set(ids)
            self._topic_room -= len(ids)
        return first

    def enable_lookup(self, layers, experts):
        """Track resident indices for speculative, read-only Metal dispatch."""
        self.slot_map = [[0] * experts for _ in range(layers)]
        for queue in (self._cold, self._hot):
            for (layer, expert), slot in queue.items():
                self.slot_map[layer][expert] = slot

    def confirm_hits(self, layer, ids):
        """Commit a GPU route only if every slot belonged to its routed expert."""
        if self._closed or self.slot_map is None:
            raise RuntimeError("No active Metal lookup.")
        if any((layer, i) not in self._cold and (layer, i) not in self._hot for i in ids):
            return False
        unique = dict.fromkeys(ids)
        for i in unique:
            self._touch((layer, i))
        self._hits += len(unique)
        if self._topic is not None and layer not in self._topic:
            self._topic_route(layer, unique)
        if self._previous is not None:
            self._previous[layer] = set(unique)
        return True

    def stats(self):
        return dict(capacity_bytes=self.capacity, resident_bytes=(len(self._hot) + len(self._cold)) * self.size,
                    peak_bytes=self._peak, hits=self._hits, misses=self._misses, evictions=self._evictions,
                    bypassed=self._bypassed, overlap_batches=self._overlap)

    def inherit_counters(self, previous):
        """A rebuild discards the old resident rows, never their measurements."""
        self._hits, self._misses = previous["hits"], previous["misses"]
        self._evictions = previous["evictions"] + previous["resident_bytes"] // self.size
        self._bypassed = previous["bypassed"]
        self._peak = previous["peak_bytes"]
        self._overlap = previous["overlap_batches"]
        self._topic_requests = previous.get("topic_requests", 0)
        self._topic_demotions = previous.get("topic_demotions", 0)
        self._topic_promotions = previous.get("topic_promotions", 0)

    def _touch(self, key):
        if key in self._hot:
            self._hot.move_to_end(key)
            return self._hot[key]
        if self._topic is not None and self._admission_age:
            slot = self._cold.get(key)
            if slot is not None and self._misses - self._loaded_at[slot] < self._admission_age:
                # The OS may still hold the source pages. Refresh recency,
                # but defer protection until the row survives a short scan.
                self._cold.move_to_end(key)
                return slot
        slot = self._cold.pop(key, None)
        if slot is not None:
            self._protect(key, slot)
        return slot

    def _protect(self, key, slot):
        self._hot[key] = slot
        if len(self._hot) > self._protected:
            old, index = self._hot.popitem(last=False)
            self._cold[old] = index

    def _reserve(self, needed, pinned):
        for queue in (self._cold, self._hot):
            while len(self._free) < needed:
                key = next((k for k in queue if k not in pinned), None)
                if key is None:
                    break
                self._free.append(queue.pop(key))
                if self.slot_map is not None:
                    self.slot_map[key[0]][key[1]] = 0
                self._evictions += 1
        self._peak = max(self._peak, (self.slots - len(self._free) + needed) * self.size)

    def resolve(self, layer, ids, read, on_hits=None, *, promote=None):
        """Map unique routed IDs to slots or bypass an oversized batch.

        Reserve space before dispatch. Only the reader writes the reserved
        slots. Drain it on failure and never admit a partially loaded batch.
        """
        if self._closed:
            raise RuntimeError("The expert cache is closed.")
        if len(ids) > self.slots:
            self._bypassed += len(ids)
            return None
        records, missing = {}, []
        for i in ids:
            key = layer, i
            if promote is not None and i not in promote:
                # One wide prompt must not promote every scanned row.
                slot = self._hot.get(key)
                if slot is None:
                    slot = self._cold.get(key)
            else:
                slot = self._touch(key)
            if slot is None:
                missing.append(i)
            else:
                records[i] = slot
        self._hits += len(records)
        self._misses += len(missing)
        if self.observer is not None:
            self.observer(layer, records, missing, on_hits is None, promote)
        if not missing:
            if self._topic is not None and layer not in self._topic:
                self._topic_route(layer, ids)
            if self._previous is not None:
                self._previous[layer] = set(ids)
            return records
        self._reserve(len(missing), {(layer, i) for i in records})
        fresh = {i: self._free.pop() for i in missing}
        try:
            if self._reader is not None and records and on_hits is not None:
                pending = self._reader.submit(read, fresh)
                try:
                    on_hits(records)
                    self._overlap += 1
                finally:
                    pending.result()
            else:
                read(fresh)
        except BaseException:
            self._free.extend(fresh.values())
            raise
        previous = self._previous.get(layer, ()) if self._previous is not None else ()
        topic = self._topic_route(layer, ids) if self._topic is not None else None
        if self._topic is None:
            self._loaded_at = None
        for i, slot in fresh.items():
            records[i] = slot
            if self._loaded_at is not None:
                self._loaded_at[slot] = self._misses
            if self.slot_map is not None:
                self.slot_map[layer][i] = slot
            if promote is not None:
                if i in promote:
                    self._protect((layer, i), slot)
                else:
                    # The next layer may reclaim these after its usual drain.
                    self._cold[layer, i] = slot
                    self._cold.move_to_end((layer, i), last=False)
            elif i in previous:
                # This still counts as a miss and requires a complete read.
                self._protect((layer, i), slot)
            elif topic and i in topic:
                # Only a successfully loaded repeat earns protection. Spend
                # each prompt signal once, then let normal recency take over.
                topic.remove(i)
                self._topic_promotions += 1
                self._protect((layer, i), slot)
            else:
                self._cold[layer, i] = slot
        if self._previous is not None:
            self._previous[layer] = set(ids)
        return records

    def close(self):
        self._closed = True
        self.end_topic()
        self._loaded_at = None
        self.slot_map = None
        if self._reader is not None:
            self._reader.shutdown(wait=True)
        self._cold.clear()
        self._hot.clear()
        self._previous = None
