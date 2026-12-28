"""Per-model segmented LRU for read-only local experts across decoder layers."""

from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor

READ_POLICIES = ("rows", "projections", "adaptive")
HINT_WINDOWS = (0, 2048, 4096, 8192)


def read_plan(readers, read_policy, count):
    """Return a native lane budget and whether a single row can fan out."""
    if read_policy == "adaptive":
        # A narrow decode batch amortizes less queue work than a wide
        # prefill. Keep at least two rows per lane through four misses.
        return (1 if count <= 2 else min(2, readers) if count <= 4 else readers), False
    return readers, read_policy == "projections" and count == 1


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

    # Optional benchmark observer. Production workers do not record a route trace.
    observer = None
    profile = None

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
        self._initial_protected = self._protected
        self._default_protected = self._protected
        self._admission_age = self.slots // 4 if 0 < 4 * round_size <= self.slots else 0
        self._loaded_at = None
        self._topic_requests = self._topic_demotions = self._topic_promotions = 0
        self.prefill_limit = 0
        self.readers = self.split_min = 1
        self.read_policy = "rows"
        self.hint_window = 0
        self.recent_reads = None
        self._costs = None
        self.cost_saves = 0
        self._dynamic_layers = 0
        self._dynamic_active = False
        self._dynamic_rounds = self._dynamic_active_rounds = 0
        self._dynamic_activations = self._dynamic_releases = self._dynamic_reloads = 0

    @property
    def cost_aware(self):
        return self._costs is not None

    def configure_streaming(self, layers, *, reserve_round=False, prefill_guard=False, dynamic_reserve=False,
                            readers=1, split_min=1, cost_aware=False, read_policy="rows", hint_window=0):
        """Set the partition before the first load, including after an adaptive resize."""
        if (self._closed or self._hot or self._cold or type(layers) is not int or layers < 1
                or type(reserve_round) is not bool or type(prefill_guard) is not bool
                or type(dynamic_reserve) is not bool):
            raise ValueError("Configure a fresh cache with a positive streamed layer count.")
        if reserve_round and dynamic_reserve:
            raise ValueError("Choose either a fixed or a dynamic decode reserve.")
        if (type(readers) is not int or readers not in (1, 2, 4)
                or type(split_min) is not int or not 1 <= split_min <= 8 or type(cost_aware) is not bool
                or type(read_policy) is not str or read_policy not in READ_POLICIES
                or type(hint_window) is not int or hint_window not in HINT_WINDOWS
                or (hint_window and self._reader is None)
                or (read_policy != "rows" and (readers == 1 or self._reader is None))):
            raise ValueError("Invalid expert read configuration.")
        self.readers, self.split_min = readers, split_min
        self.read_policy = read_policy
        self.hint_window = hint_window
        self.recent_reads = None
        if hint_window:
            from ._read_ahead import RecentReads
            self.recent_reads = RecentReads(hint_window)
        self._costs = [0] * self.slots if cost_aware else None
        routes = layers * 8
        self._protected = self._default_protected = self._initial_protected
        self.prefill_limit = 0
        # Skip tracking if one round cannot fit or the default split already leaves room.
        self._dynamic_layers = layers if dynamic_reserve and 0 <= self.slots - routes < self._protected else 0
        self.reset_dynamic()
        if reserve_round and self.slots >= routes:
            self._protected = min(self._protected, self.slots - routes)
            self._default_protected = self._protected
        if prefill_guard:
            # At most half a fair layer share gets first-pass protection.
            # The other half stays available to earlier and later decode rows.
            self.prefill_limit = max(1, self.slots // (2 * layers))

    def dynamic_stats(self):
        """Cumulative counts for this pool, independent of the worker protocol."""
        return dict(dynamic_rounds=self._dynamic_rounds, dynamic_active_rounds=self._dynamic_active_rounds,
                    dynamic_activations=self._dynamic_activations, dynamic_releases=self._dynamic_releases,
                    dynamic_reloads=self._dynamic_reloads)

    def reset_dynamic(self):
        """Forget the last decode pass at a request boundary without flushing rows."""
        if self._dynamic_layers:
            self._dynamic_start = None
            self._last_routes = {}
            self._layer_count = self._reloads = self._round_misses = 0
            if self._dynamic_active:
                self._release_dynamic()

    def _release_dynamic(self):
        self._dynamic_active = False
        self._protected = self._default_protected
        self._dynamic_releases += 1

    def direct_pass(self, layer, single):
        """A fully mapped selection still completes one layer of the sweep."""
        if self._dynamic_layers:
            if single:
                self._track_decode(layer, (), ())
            else:
                self.reset_dynamic()

    def _track_decode(self, layer, ids, missing):
        # A mapped prefix shifts the first streamed layer. Only compare complete,
        # consecutive sweeps and retain at most eight IDs per streamed layer.
        if self._dynamic_start is None:
            self._dynamic_start = layer
        if layer != self._dynamic_start + self._layer_count or len(ids) > 8:
            self.reset_dynamic()
            return
        previous = self._last_routes.get(layer)
        if missing and previous:
            self._reloads += len(previous.intersection(missing))
        self._last_routes[layer] = set(ids)
        self._round_misses += len(missing)
        self._layer_count += 1
        if self._layer_count < self._dynamic_layers:
            return

        self._dynamic_rounds += 1
        self._dynamic_reloads += self._reloads
        if self._dynamic_active:
            self._dynamic_active_rounds += 1
            # A reserve suppresses immediate reloads by design. Release only
            # after three passes with at most two misses per layer on average.
            self._quiet = self._quiet + 1 if self._round_misses <= 2 * self._dynamic_layers else 0
            if self._quiet >= 3:
                self._release_dynamic()
        elif self._reloads >= self._dynamic_layers:
            # At least one row per layer on average was selected again but
            # already evicted. Demote old protected rows without moving bytes.
            self._dynamic_active = True
            self._quiet = 0
            self._dynamic_activations += 1
            self._protected = self.slots - 8 * self._dynamic_layers
            while len(self._hot) > self._protected:
                key, slot = self._hot.popitem(last=False)
                self._cold[key] = slot
                self._cold.move_to_end(key, last=False)
        self._layer_count = self._reloads = self._round_misses = 0

    def begin_topic(self):
        """Start a new request without moving weights or reserving slots."""
        if self._closed or self._topic is not None:
            raise RuntimeError("Expected an idle expert cache.")
        self.reset_dynamic()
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
            # Compare two reused rows. A slow load earns at most one extra
            # turn in the protected queue, even after a scheduling outlier.
            if self._costs is not None and self._hot:
                other = next(iter(self._hot.values()))
                if self._costs[index] > abs(self._costs[other]):
                    # Preserve the measured magnitude when comparing a
                    # neighbor. A negative sign marks a spent chance.
                    self._costs[index] *= -1
                    self._hot[old] = index
                    old, index = self._hot.popitem(last=False)
                    self.cost_saves += 1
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
        # Only single-position dispatch provides on_hits, even with synchronous reads.
        if self._dynamic_layers and on_hits is None and self._dynamic_start is not None:
            self.reset_dynamic()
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
            if self._dynamic_layers and on_hits is not None and self._topic is None:
                self._track_decode(layer, ids, missing)
            if self._topic is not None and layer not in self._topic:
                self._topic_route(layer, ids)
            if self._previous is not None:
                self._previous[layer] = set(ids)
            return records
        self._reserve(len(missing), {(layer, i) for i in records})
        fresh = {i: self._free.pop() for i in missing}
        try:
            if (self._reader is not None and records and on_hits is not None
                    and len(missing) >= self.split_min):
                profile = self.profile
                pending = (self._reader.submit(read, fresh) if profile is None
                           else profile.submit(self._reader, read, fresh))
                try:
                    on_hits(records)
                    self._overlap += 1
                finally:
                    times = pending.result() if profile is None else profile.time("wait", pending.result)
            else:
                times = read(fresh)
            if self._costs is not None:
                if (type(times) is not list or len(times) != len(fresh)
                        or any(type(ns) is not int or ns <= 0 for ns in times)):
                    raise ValueError("Expected one positive read time per loaded expert.")
                for slot, ns in zip(fresh.values(), times):
                    self._costs[slot] = ns
        except BaseException:
            if self.recent_reads is not None:
                self.recent_reads.clear()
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
        if self._dynamic_layers and on_hits is not None and self._topic is None:
            self._track_decode(layer, ids, missing)
        return records

    def close(self):
        self._closed = True
        self.reset_dynamic()
        self.end_topic()
        self._loaded_at = None
        self._costs = None
        self.recent_reads = None
        self.slot_map = None
        if self._reader is not None:
            self._reader.shutdown(wait=True)
        self._cold.clear()
        self._hot.clear()
        self._previous = None
