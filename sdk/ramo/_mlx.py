"""Offline MLX-LM inference, expert paging and optional Qwen3 delegation."""

import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.generate import generate_step, generation_stream, wired_limit
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU
from mlx_lm.sample_utils import greedy_sampler
from mlx_lm.utils import load_model
from tokenizers import Tokenizer

from ._adaptive import AdaptiveBudget, MIB, check_pressure
from ._expert_wire import LAYOUTS, MAX_ROWS, STAGE_CONTEXT, STAGE_GRANTS, stage_tensors
from ._macos_io import snapshot
from ._read_ahead import ReadAhead, map_weights
from ._resident import GlobalExpertCache, prefill_priority, read_plan, validate_cache


class MLXBackend:
    def __init__(self, path: Path, context: int, stream=False, resident_layers=None,
                 expert_cache_mib=0, async_experts=False, adaptive_cache=False):
        validate_cache("mlx", stream, resident_layers, expert_cache_mib, async_experts, adaptive_cache)
        if not mx.metal.is_available():
            raise ValueError("Metal unavailable.")
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if (config.get("model_type") not in ("qwen3", "qwen3_moe", "llama")
                or config.get("model_file") or config.get("auto_map")
                or context > config["max_position_embeddings"]):
            raise ValueError("Unsupported local checkpoint.")
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        if stream and config["model_type"] != "qwen3_moe":
            raise ValueError("Select a Qwen3 MoE checkpoint for expert streaming.")
        self._budget = AdaptiveBudget(expert_cache_mib) if adaptive_cache else None
        self.active_cache_mib = self._budget.choose() if self._budget else expert_cache_mib
        self._asynchronous = async_experts
        self._last_evictions = 0
        if stream:
            # Large prefills touch many more experts than single-token decode.
            # Return the large temporary gather buffers to the OS promptly.
            mx.set_cache_limit(128 * 1024**2)
        self.model, config = load_model(path, lazy=stream, trust_remote_code=False)
        self.files = []
        self._pool = None
        self._router = self._predictor = None
        self._decode_policy = None
        self._layout = self._mixed = self._packed = None
        self._path = path
        self._advice = ReadAhead() if expert_cache_mib else None
        self._control = None
        self._stage_control = None
        if stream:
            # Drop lazy expert tensors before evaluating resident weights.
            index = {}
            for file in path.glob("model*.safetensors"):
                data = map_weights(file, self._advice)
                self.files.append(data)
                size = int.from_bytes(data[:8], "little")
                if not 0 < size <= min(len(data) - 8, 100_000_000):
                    raise ValueError("Invalid safetensors header.")
                for name, info in json.loads(data[8:8+size]).items():
                    if ".mlp.switch_mlp." in name:
                        if name in index:
                            raise ValueError("Duplicate expert tensor.")
                        index[name] = (data, 8 + size, info)
            layers = self.model.model.layers
            resident = (len(layers) + 1) // 2 if resident_layers is None else resident_layers
            if expert_cache_mib:
                total = sum(block.mlp.num_experts for block in layers)
                round_size = sum(block.mlp.top_k for block in layers)
                resident = 0
            elif not 1 <= resident <= len(layers):
                raise ValueError("Invalid resident layer count.")
            for i in range(resident, len(layers)):
                mlp = layers[i].mlp
                args = (mlp.switch_mlp, mlp.num_experts, index, i)
                if expert_cache_mib:
                    mlp.switch_mlp = _CachedExperts(*args, self._pool, self.active_cache_mib * MIB,
                                                    total, async_experts, round_size, self._advice, adaptive_cache)
                    self._pool = mlp.switch_mlp.pool
                else:
                    mlp.switch_mlp = _MappedExperts(*args)
            mx.eval(self.model.parameters())
            mx.clear_cache()
        self.vocab = config["vocab_size"]
        eos = config.get("eos_token_id", [])
        self.eos = set(eos if isinstance(eos, list) else [eos])

    def encode(self, text):
        return self.tokenizer.encode(text).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def peak_bytes(self):
        return mx.get_peak_memory()

    def experimental_decode(self, *, device=False, prefetch=False, fused=False):
        """Set up optional paths once, before the first local request."""
        if (not self._pool or self._pool.cache.stats()["resident_bytes"] or self._router or self._decode_policy
                or getattr(self, "_layout", None) or self._predictor
                or any(type(v) is not bool for v in (device, prefetch, fused))):
            raise ValueError("Select decode experiments on a fresh expert pool.")
        blocks = self.model.model.layers
        args = self.model.args
        if (self.model.model_type != "qwen3_moe" or args.hidden_size != 2048
                or args.moe_intermediate_size != 768 or args.tie_word_embeddings
                or args.num_experts != 128 or args.num_experts_per_tok != 8
                or self.model.model.pipeline_size != 1 or len(blocks) != 48):
            raise ValueError("Expected the local 4-bit Qwen3 30B MoE decoder.")
        banks = [block.mlp.switch_mlp for block in blocks]
        if device:
            from ._gpu_route import DeviceRouter
            self._router = DeviceRouter(blocks)
            self._pool.cache.enable_lookup(len(banks), 128)
        if prefetch:
            from ._predict import Predictor
            self._predictor = Predictor()
            spans = [bank.spans for bank in banks]
            for bank in banks:
                bank.predictor = self._predictor
                bank.layers = spans
        if fused:
            for bank in banks:
                bank.fused = True
                bank._bind()
                if bank.kernel is None:
                    raise ValueError("Unsupported Metal expert layout.")

    def accelerate(self, *, mapped_layers=0, native=False, reserve_round=False, prefill_guard=False,
                   packed_experts=None, dynamic_reserve=False, direct_groups=0,
                   readers=1, split_min=1, cost_aware=False, read_policy="rows", hint_window=0):
        """Configure a lossless combination of local expert storage and admission options."""
        from .model import _streaming_minimum, _validate_reads
        _validate_reads(native, self._asynchronous, readers, split_min, cost_aware, read_policy, hint_window)
        minimum = _streaming_minimum(mapped_layers, direct_groups, packed_experts, reserve_round, dynamic_reserve)
        self.experimental_decode()
        if (any(type(v) is not bool for v in (native, reserve_round, prefill_guard, dynamic_reserve))
                or not (mapped_layers or native or reserve_round or prefill_guard or dynamic_reserve
                        or packed_experts is not None)
                or self.active_cache_mib < minimum):
            raise ValueError("Invalid expert storage or cache configuration.")
        if packed_experts is not None:
            from ._packed import Packed
            self._packed = Packed(packed_experts, self._path, self._advice)
        self._install_layout(mapped=mapped_layers, native=native, packed=self._packed,
                             reserve_round=reserve_round, prefill_guard=prefill_guard,
                             dynamic_reserve=dynamic_reserve, direct_groups=direct_groups,
                             readers=readers, split_min=split_min, cost_aware=cost_aware, read_policy=read_policy,
                             hint_window=hint_window)

    def mixed_decode(self, path):
        """Use the original hot experts and a local validated lower-bit sidecar."""
        from ._mixed import Mixed
        self.experimental_decode()
        if self.active_cache_mib < 324:
            raise MemoryError("Mixed experts require at least 324 MiB of active cache.")
        self._mixed = Mixed(path, self._path, self._advice)
        self._install_layout(mixed=self._mixed)

    def _install_layout(self, **options):
        from ._layout import ExpertLayout
        layout = ExpertLayout(self, **options)
        self._release_pool()
        mx.clear_cache()
        self._layout = layout
        self._pool = layout.allocate(self, self.active_cache_mib)

    def storage_stats(self):
        return self._layout.counters() if self._layout else {}

    def adaptive_decode(self, *, automatic=True, speculative=True, topic=True):
        """Enable local optimizations once. Individual switches are for measurement."""
        from ._decode_policy import DecodePolicy
        if any(type(v) is not bool for v in (automatic, speculative, topic)):
            raise ValueError("Expected boolean adaptive decode options.")
        if speculative and not automatic:
            # The automatic path checks this in DeviceRouter. The isolated
            # verifier also assumes normalized, non-sharded top-eight gates.
            if any(not block.mlp.norm_topk_prob or block.mlp.sharding_group is not None
                   for block in self.model.model.layers):
                raise ValueError("Verification requires normalized single-device routes.")
        self.experimental_decode(device=automatic, prefetch=automatic, fused=True)
        self._decode_policy = DecodePolicy(automatic=automatic, speculative=speculative, topic=topic)
        if automatic:
            for bank in self._router.banks:
                bank.predictor = None

    def decode_stats(self):
        """Counters for local instrumentation, separate from the cache protocol."""
        if not self._decode_policy:
            return {}
        return self._decode_policy.counts | self._pool.cache.topic_stats()

    def expert_cache_stats(self):
        if not self._pool:
            return {}
        stats = self._layout.stats() if getattr(self, "_layout", None) else self._pool.cache.stats()
        if self._budget:
            stats.update(capacity_bytes=self._budget.ceiling * MIB,
                         active_bytes=self.active_cache_mib * MIB, resizes=self._budget.changes)
        return stats

    def _rebalance(self):
        layout = getattr(self, "_layout", None)
        stats = layout.stats() if layout else self._pool.cache.stats() | self._pool.cache.topic_stats()
        target = self._budget.choose(self.active_cache_mib, stats["resident_bytes"],
                                     evicted=stats["evictions"] > self._last_evictions)
        self._last_evictions = stats["evictions"]
        if target == self.active_cache_mib:
            return
        # A forward may still own references to the slot tensors. Drain it
        # before closing the old tables. Never allocate two complete pools.
        if layout:
            if layout.mixed and target < 324:
                raise MemoryError("Mixed experts require at least 324 MiB of active cache.")
            layout.release()
            self._pool = None
            mx.clear_cache()
            check_pressure(snapshot()["pressure_level"])
            self._pool = layout.allocate(self, target)
            self.active_cache_mib = target
            self._last_evictions = layout.stats()["evictions"]
            return
        banks = [block.mlp.switch_mlp for block in self.model.model.layers]
        self._release_pool()
        mx.clear_cache()
        check_pressure(snapshot()["pressure_level"])
        total = sum(bank.count for bank in banks)
        per_token = sum(block.mlp.top_k for block in self.model.model.layers)
        replacement = _ExpertPool(banks[0], target * MIB, total, self._asynchronous, per_token, adaptive=True)
        replacement.cache.inherit_counters(stats)
        self._last_evictions = replacement.cache.stats()["evictions"]
        for bank in banks:
            bank.pool = replacement
            bank._bind()
        self._pool = replacement
        if getattr(self, "_router", None):
            replacement.cache.enable_lookup(len(banks), 128)
        self.active_cache_mib = target

    def tokens(self, prompt, limit):
        if any(not 0 <= t < self.vocab for t in prompt):
            raise ValueError("Invalid prompt ID.")
        if self._budget:
            self._rebalance()
        mx.reset_peak_memory()
        with wired_limit(self.model, [generation_stream]):
            if self._pool:
                # The standard router waits at every streamed layer.
                # Generating one token ahead delays the current token and reads
                # weights for a complete extra pass at the output limit.
                if self._router:
                    self._router.reset()
                if self._predictor:
                    self._predictor.reset()
                policy = self._decode_policy
                if policy and policy.topic:
                    self._pool.cache.begin_topic()
                try:
                    for token in _cached_decode(self.model, prompt, limit, self.eos, self._router,
                                                policy, self._predictor):
                        if self._budget:
                            check_pressure(snapshot()["pressure_level"])
                        yield token
                finally:
                    if getattr(self, "_layout", None) and self._layout.dynamic_reserve:
                        self._pool.cache.reset_dynamic()
                    if policy:
                        if policy.topic:
                            self._pool.cache.end_topic()
                        if self._router:
                            for bank in self._router.banks:
                                bank.predictor = None
                        policy.reset()
                    if self._predictor:
                        self._predictor.reset()
                    if self._router:
                        self._router.reset()
            else:
                for token, _ in generate_step(mx.array(prompt), self.model, max_tokens=limit):
                    if token in self.eos:
                        break
                    yield int(token)
        if self.files:
            mx.clear_cache()

    def attach(self, layer, upload, fetch, observe):
        if self.model.model_type != "qwen3_moe":
            raise ValueError("Expected Qwen3 MoE.")
        mlp = self.model.model.layers[layer].mlp
        mlp.switch_mlp = _PagedExperts(mlp.switch_mlp, mlp.num_experts, upload, fetch, observe)
        mx.clear_cache()

    def remote(self, layer, upload, evaluate, *, compare=False):
        if self.model.model_type != "qwen3_moe":
            raise ValueError("Expected Qwen3 MoE.")
        block = self.model.model.layers[layer]
        delegate = _RemoteMLP(block.mlp, upload, evaluate)
        if compare:
            # Only paired trials retain the original weights after upload.
            self._control = (block, block.mlp, delegate)
        block.mlp = delegate
        mx.clear_cache()

    def stage(self, layer, count, upload, evaluate, *, compare=False):
        if (self.model.model_type != "qwen3_moe" or type(layer) is not int or type(count) is not int
                or not 1 <= count <= len(STAGE_GRANTS) or not 0 <= layer <= 48 - count):
            raise ValueError("Invalid decoder interval.")
        blocks = self.model.model.layers
        original = blocks[layer:layer + count]
        tensors = _stage_weights(self.model.args, original)
        # Validate all descriptors before starting an upload. Expose one view at a time.
        upload(count, (memoryview(np.asarray(t.view(mx.uint8))).cast("B") for t in tensors))
        stage = _RemoteStage(evaluate)
        blocks[layer:layer + count] = [stage]
        if compare:
            self._stage_control = (layer, original, stage)
        mx.clear_cache()

    def placement(self, mode):
        if (self._control is None and self._stage_control is None) or mode not in ("local", "remote", "release_control"):
            raise ValueError("No paired expert trial is active.")
        mx.synchronize(generation_stream)
        if self._stage_control is not None:
            layer, original, stage = self._stage_control
            blocks = self.model.model.layers
            n = 1 if blocks[layer] is stage else len(original)
            blocks[layer:layer + n] = original if mode == "local" else [stage]
            if mode == "release_control":
                self._stage_control = None
                del original
                mx.clear_cache()
            return
        block, original, delegate = self._control
        block.mlp = original if mode == "local" else delegate
        if mode == "release_control":
            self._control = None
            del original
            mx.clear_cache()

    def _release_pool(self):
        if getattr(self, "_layout", None):
            self._layout.release()
            self._layout = self._pool = None
            return
        if self._pool:
            self._pool.drain()
            mx.synchronize(generation_stream)
            mx.synchronize()
            for block in self.model.model.layers:
                bank = block.mlp.switch_mlp
                if isinstance(bank, _CachedExperts):
                    bank._drop()
            self._pool.close()
            self._pool = None

    def close(self):
        self._release_pool()
        mx.synchronize(generation_stream)
        mx.synchronize()
        if self._advice:
            self._advice.close()
        if getattr(self, "_mixed", None):
            self._mixed.close()
            self._mixed = None
        if getattr(self, "_packed", None):
            self._packed.close()
            self._packed = None
        for data in self.files:
            data.close()


def _cached_decode(model, prompt, limit, eos, router=None, policy=None, predictor=None):
    """Fresh attention state, greedy sampling and optional target verification."""
    cache = make_prompt_cache(model)
    tokens = mx.array(prompt)
    # Match the pinned generator's chunking, final single-token input and
    # log-probability rounding. Never retain attention state across requests.
    with mx.stream(generation_stream):
        for start in range(0, len(prompt) - 1, 2048):
            stop = min(start + 2048, len(prompt) - 1)
            model(tokens[None, start:stop], cache=cache)
            mx.eval([entry.state for entry in cache])
            mx.clear_cache()
        current = tokens[-1:]
    if policy:
        yield from _adaptive_tokens(model, prompt, limit, eos, cache, policy, router, predictor)
        return
    for _ in range(limit):
        with mx.stream(generation_stream):
            outputs = router(model, current[None], cache) if router else model(current[None], cache=cache)
            logits = outputs[:, -1, :]
            del outputs
            current = greedy_sampler(logits - mx.logsumexp(logits, keepdims=True))
            token = current.item()
        if token in eos:
            break
        yield token


def _verify_positions(model, ids, cache):
    """Share expert reads across positions, preserving the single-token math.

    A native batched prefill can round differently. Advance each layer's
    causal attention in order, then materialize the union of routes once.
    No row can be evicted until all positions have consumed that layer.
    """
    core = model.model
    states = [core.embed_tokens(mx.array([[t]])) for t in ids]
    for i, block in enumerate(core.layers):
        bank = block.mlp.switch_mlp
        inputs, routes, weights = [], [], []
        for j, h in enumerate(states):
            h = h + block.self_attn(block.input_layernorm(h), None, cache[i])
            states[j] = h
            x = block.post_attention_layernorm(h)
            gates = mx.softmax(block.mlp.gate(x), axis=-1, precise=True)
            indices = mx.argpartition(gates, kth=-8, axis=-1)[..., -8:]
            scores = mx.take_along_axis(gates, indices, axis=-1)
            inputs.append(x)
            routes.append(indices)
            weights.append(scores / mx.sum(scores, axis=-1, keepdims=True))
        rows = mx.concatenate(routes, axis=1).tolist()[0]
        bank.pool.drain()
        active = list(dict.fromkeys(expert for row in rows for expert in row))
        if not active or min(active) < 0 or max(active) >= bank.count:
            raise ValueError("Invalid verification route.")
        records = bank.pool.cache.resolve(i, active, bank._read)
        if records is None:
            raise RuntimeError("Verification exceeded its reserved slot budget.")
        for j, (row, x, scores) in enumerate(zip(rows, inputs, weights)):
            slots = np.asarray([[[records[expert] for expert in row]]], np.uint32)
            y = bank._run(x, slots)
            states[j] = states[j] + (y * scores[..., None]).sum(axis=-2).astype(y.dtype)
        bank.pool.pending = tuple(states)
    return [model.lm_head(core.norm(h))[:, -1, :] for h in states]


def _adaptive_tokens(model, prompt, limit, eos, cache, policy, router, predictor):
    from ._decode_policy import PromptLookup, verify

    bank = model.model.layers[0].mlp.switch_mlp
    entries = bank.pool.cache
    width = min(4, entries.slots // 8)
    lookup = PromptLookup(prompt) if policy.speculative and width >= 2 else None
    current, remaining = prompt[-1], limit
    while remaining:
        # Always deliver the first token on its own. Never verify past the
        # output limit, even if the entire suffix is already in the prompt.
        draft = lookup.propose(min(remaining, width)) if lookup and remaining < limit else []
        with mx.stream(generation_stream):
            if draft:
                logits = _verify_positions(model, [current, *draft], cache)
                choices = [greedy_sampler(x - mx.logsumexp(x, keepdims=True)) for x in logits]
                tokens = verify(draft, mx.concatenate(choices).tolist(), eos, cache)
                policy.record(len(draft), len(tokens) - 1)
                lookup.feedback(len(draft), len(tokens) - 1)
                # The verification pass may change the pool. Do not retain
                # grouping or forecast evidence across speculative positions.
                if router:
                    router.reset()
                    predictor.reset()
            else:
                start = time.perf_counter()
                before, mode = entries._misses, policy.mode
                ids = mx.array([[current]])
                outputs = model(ids, cache=cache) if mode == "fused" else router(model, ids, cache)
                logits = outputs[:, -1, :]
                tokens = [greedy_sampler(logits - mx.logsumexp(logits, keepdims=True)).item()]
                policy.observe(time.perf_counter() - start, entries._misses - before,
                               bank.advice.enabled and entries.slots >= 1536)
                if mode != policy.mode:
                    router.reset()
                    predictor.reset()
                    for target in router.banks:
                        target.predictor = predictor if policy.mode == "forecast" else None
        for current in tokens:
            if current in eos:
                return
            if lookup:
                lookup.append(current)
            remaining -= 1
            yield current


class _ExpertBank:
    """Keep router and compute local. Only raw, verified matrix bytes cross the link."""

    def __init__(self, bank, count):
        if not isinstance(bank, SwitchGLU) or not 1 <= count <= 256:
            raise ValueError("Unsupported expert layout.")
        self.bank = bank
        self.fields = []
        self.size = 0
        for name in ("gate_proj", "up_proj", "down_proj"):
            proj = bank[name]
            if (not isinstance(proj, QuantizedSwitchLinear) or proj.mode != "affine"
                    or proj.bits != 4 or proj.group_size != 64 or "bias" in proj):
                raise ValueError("Expected affine 4-bit projection.")
            for key, dtype in (("weight", mx.uint32), ("scales", mx.bfloat16), ("biases", mx.bfloat16)):
                tensor = proj[key]
                if tensor.ndim != 3 or tensor.shape[0] != count or tensor.dtype != dtype:
                    raise ValueError("Unexpected projection tensor.")
                n = tensor.nbytes // count
                self.fields.append((proj, key, self.size, n, tensor.shape[1:], dtype, name))
                self.size += n
        if self.size > 16 * 1024**2:
            raise ValueError("Expert exceeds record limit.")

    def _drop(self):
        for proj, key, *_ in self.fields:
            proj.pop(key, None)

    def __call__(self, x, indices):
        # Preserve the order of the routing slots, including ties. Compact
        # expert IDs are monotonic so SwitchGLU's sorted prefill stays valid.
        active, mapping = np.unique(np.asarray(indices), return_inverse=True)
        self._select(active)
        try:
            return self.bank(x, mx.array(mapping.reshape(indices.shape), dtype=indices.dtype))
        finally:
            # The lazy graph keeps the selected slices until their last use.
            self._drop()


class _PagedExperts(_ExpertBank):
    def __init__(self, bank, count, upload, fetch, observe):
        super().__init__(bank, count)
        self.fetch = fetch
        self.observe = observe
        upload((self._pack(i) for i in range(count)), count, self.size)
        self._drop()

    def _pack(self, index):
        # View BF16 as bytes. Never dequantize or round the original tensors.
        return b"".join(np.asarray(proj[key][index].view(mx.uint8)).tobytes()
                        for proj, key, *_ in self.fields)

    def _select(self, active):
        records = [self.fetch(int(i), self.size) for i in active]
        # No acknowledgement. Prefetch can overlap the rest of the forward pass.
        self.observe(active.tolist())
        for proj, key, start, n, shape, dtype, _ in self.fields:
            raw = b"".join(memoryview(record)[start:start + n] for record in records)
            proj[key] = mx.array(np.frombuffer(raw, dtype=np.uint8)).view(dtype).reshape(len(active), *shape)


class _MappedExperts(_ExpertBank):
    """Gather exactly the requested rows from read-only local safetensors."""

    def __init__(self, bank, count, index, layer):
        super().__init__(bank, count)
        self.sources = []
        for _, key, _, n, shape, dtype, name in self.fields:
            data, base, info = index[f"model.layers.{layer}.mlp.switch_mlp.{name}.{key}"]
            start, end = info["data_offsets"]
            if (info["shape"] != [count, *shape] or type(start) is not int or type(end) is not int
                    or start < 0 or end - start != count * n or end > len(data) - base
                    or info["dtype"] != ("U32" if dtype == mx.uint32 else "BF16")):
                raise ValueError("Expert tensor and model layout disagree.")
            self.sources.append((data, base + start, count))
        self._drop()

    def _select(self, active):
        for field, (data, offset, count) in zip(self.fields, self.sources):
            proj, key, _, n, shape, dtype, _ = field
            raw = np.frombuffer(data, np.uint8, count=count * n, offset=offset).reshape(count, n)
            selected = raw if len(active) == count else raw[active]
            proj[key] = mx.array(selected).view(dtype).reshape(len(active), *shape)


class _ExpertPool:
    """Nine unified-memory tables shared by every compatible switch layer."""

    def __init__(self, bank, capacity, count, asynchronous, round_size, adaptive=False):
        self.cache = GlobalExpertCache(capacity, bank.size, count, asynchronous, round_size=round_size,
                                       adaptive=adaptive)
        self.layout = [f[3:6] for f in bank.fields]
        self.buffers, self.tensors = [], []
        self.split_routes = {}
        self.pending = None
        for n, shape, dtype in self.layout:
            data = np.zeros((self.cache.slots, n), dtype=np.uint8)
            view = mx.from_dlpack(data)
            if not np.shares_memory(data, np.asarray(view)):
                raise ValueError("Shared MLX expert buffers are unavailable.")
            self.buffers.append(data)
            self.tensors.append(view.view(dtype).reshape(self.cache.slots, *shape))
        mx.eval(self.tensors)

    def drain(self):
        # MLX is lazy. A slot can only be reused after the last result that
        # refers to it has materialized, including across generation calls.
        if self.pending is not None:
            mx.eval(self.pending)
            self.pending = None

    def close(self):
        self.cache.close()
        self.drain()
        self.buffers.clear()
        self.tensors.clear()
        self.split_routes.clear()


class _CachedExperts(_MappedExperts):
    """Route directly into the pool, without repacking already resident weights."""

    def __init__(self, bank, count, index, layer, pool, capacity, total, asynchronous,
                 round_size=0, advice=None, adaptive=False):
        super().__init__(bank, count, index, layer)
        self.layer, self.count = layer, count
        self.fused = False
        self.native = self.observe = self.packed_span = None
        self.native_enabled = False
        self.kernel = self.predictor = None
        self.pool = pool or _ExpertPool(self, capacity, total, asynchronous, round_size, adaptive)
        if self.pool.layout != [f[3:6] for f in self.fields]:
            raise ValueError("All cached layers must use the same expert layout.")
        self.advice = advice
        self.spans = [(data, offset, table.shape[1])
                      for (data, offset, _), table in zip(self.sources, self.pool.buffers)]
        self._bind()

    def _bind(self):
        # All banks reference the same nine tables. Replacing a row never
        # changes the table identity, so bind only at load and after bypass.
        for (proj, key, *_), tensor in zip(self.fields, self.pool.tensors):
            proj[key] = tensor
        if self.fused:
            from ._metal_moe import bind_experts
            self.kernel = bind_experts(self.bank)
        if self.native_enabled:
            from ._native import bind
            self.native = bind(self)

    def _drop(self):
        self.native = self.kernel = None
        super()._drop()

    def _read(self, fresh):
        # No MLX calls on the reader. These slots are disjoint from all hits.
        packed = self.packed_span
        cache = self.pool.cache
        profile = cache.profile
        advised, recent = fresh, 0
        if cache.recent_reads is not None:
            advised, recent = cache.recent_reads.select(self.layer, fresh)
        if profile is not None:
            profile.batch(len(fresh), recent, len(advised))
        if self.advice and advised:
            spans = [packed] if packed else self.spans
            if profile is None:
                self.advice.submit(spans, advised)
            else:
                profile.time("advice", self.advice.submit, spans, advised)
        if self.native is not None:
            readers, projections = read_plan(cache.readers, cache.read_policy, len(fresh))
            if profile is not None:
                return profile.time("copy", self.native.read, fresh, readers, cache.cost_aware, projections)
            return self.native.read(fresh, readers, cache.cost_aware, projections)
        if packed:
            data, base, size = packed
            for i, slot in fresh.items():
                row = np.frombuffer(data, np.uint8, size, base + i * size)
                for table, field in zip(self.pool.buffers, self.fields):
                    start, width = field[2:4]
                    table[slot] = row[start:start + width]
            return
        for table, (data, offset, n) in zip(self.pool.buffers, self.spans):
            for i, slot in fresh.items():
                table[slot] = np.frombuffer(data, np.uint8, n, offset + i * n)

    def _run(self, x, mapping):
        if (self.native is not None and x.shape == (1, 1, 2048)
                and mapping.shape[:2] == (1, 1) and 1 <= mapping.shape[-1] <= 8):
            return self.native.run(x, mapping)
        if self.kernel is not None:
            answer = self.kernel(x, mapping)
            if answer is not None:
                return answer
        return self.bank(x, mx.array(mapping, dtype=mx.uint32))

    def _device_run(self, x, slots):
        if self.kernel is not None:
            answer = self.kernel(x, slots)
            if answer is not None:
                return answer
        return self.bank(x, slots)

    def __call__(self, x, indices, *, prefill=False):
        # A split prefill can leave only one route on the streamed side.
        single = not prefill and indices.size == indices.shape[-1]
        promote = None
        if single:
            route = indices.reshape(-1).tolist()
            if self.observe:
                self.observe(self.layer, route)
            ids = list(dict.fromkeys(route))
        else:
            # Keep the first-seen admission order while avoiding a Python
            # lookup per routing slot on long prompts.
            slots = np.asarray(indices)
            active, positions = np.unique(slots, return_index=True)
            ids = active[positions.argsort()].tolist()
            if self.pool.cache.prefill_limit:
                # Never reorder the token inputs or the selected experts.
                promote = prefill_priority(slots.reshape(-1).tolist(), self.pool.cache.prefill_limit)
        self.pool.drain()
        if not ids or min(ids) < 0 or max(ids) >= self.count:
            raise ValueError("Invalid routed expert.")
        split = None

        def partial(records, positions):
            mapping = [records[route[i]] for i in positions]
            return self._run(x, np.asarray(mapping, np.uint32).reshape(*indices.shape[:-1], -1))

        def dispatch(hits):
            nonlocal split
            # Only the hit mask determines the merge order. Cache up to
            # 254 mixed eight-way masks, never slots, activations or weights.
            mask = tuple(i in hits for i in route)
            routes = self.pool.split_routes if len(mask) == 8 else None
            plan = routes.get(mask) if routes is not None else None
            if plan is None:
                hot, cold = [], []
                for pos, hit in enumerate(mask):
                    (hot if hit else cold).append(pos)
                order = [0] * len(mask)
                for index, position in enumerate(hot + cold):
                    order[position] = index
                plan = hot, cold, mx.array(order, dtype=mx.int32)
                if routes is not None:
                    routes[mask] = plan
            hot, cold, order = plan
            result = partial(hits, hot)
            self.pool.pending = result
            profile = self.pool.cache.profile
            if profile is None:
                mx.async_eval(result)
            else:
                profile.time("submit", mx.async_eval, result)
            split = result, cold, order

        # Preserve SwitchGLU's sorted prefill. Only split a single routing row.
        if single and self.predictor is not None:
            self.predictor.observe(self.layer, ids, self.pool.cache, self.advice, self.layers)
        records = self.pool.cache.resolve(self.layer, ids, self._read, dispatch if single else None,
                                          promote=promote)
        if records is None:
            try:
                return super().__call__(x, indices)
            finally:
                self._bind()
        if split is None:
            if single:
                mapping = np.asarray([records[i] for i in route], np.uint32).reshape(indices.shape)
            else:
                lookup = np.empty(self.count, dtype=np.uint32)
                lookup[ids] = [records[i] for i in ids]
                mapping = lookup[slots]
            output = self._run(x, mapping)
        else:
            result, cold, order = split
            outputs = mx.concatenate([result, partial(records, cold)], axis=-2)
            output = mx.take(outputs, order, axis=-2)
        self.pool.pending = output
        return output


def _stage_weights(args, blocks):
    """Only the fixed architecture implemented by the provider may cross the link."""
    spec = dict(hidden_size=2048, num_hidden_layers=48, head_dim=128, num_attention_heads=32,
                num_key_value_heads=4, num_experts=128, num_experts_per_tok=8,
                moe_intermediate_size=768, norm_topk_prob=True, rms_norm_eps=1e-6,
                rope_theta=1_000_000, rope_scaling=None, decoder_sparse_step=1, mlp_only_layers=[])
    if any(getattr(args, key) != value for key, value in spec.items()):
        raise ValueError("Unsupported Qwen3 stage configuration.")
    tensors = []
    for block in blocks:
        _ExpertBank(block.mlp.switch_mlp, block.mlp.num_experts)
        if block.mlp.sharding_group is not None or not block.mlp.norm_topk_prob:
            raise ValueError("Unsupported stage routing.")
        for path, key, shape, dtype in stage_tensors():
            module = block
            for name in path.split("."):
                module = getattr(module, name)
            if len(shape) == 2 and (not isinstance(module, nn.QuantizedLinear)
                                    or module.bits != 4 or module.group_size != 64
                                    or module.mode != "affine" or "bias" in module):
                raise ValueError("Unsupported affine projection.")
            tensor = module[key]
            if tensor.shape != shape or tensor.dtype != getattr(mx, dtype):
                raise ValueError("Unexpected decoder tensor.")
            tensors.append(tensor)
    return tensors


class _RemoteStage:
    """One local layer slot for an interval with provider-owned keys and values."""

    def __init__(self, evaluate):
        self.evaluate = evaluate

    def __call__(self, x, mask, cache):
        if (x.ndim != 3 or x.shape[0] != 1 or x.shape[2] != 2048 or x.dtype != mx.bfloat16
                or cache is None or cache.offset + x.shape[1] > STAGE_CONTEXT):
            raise ValueError("Expected one bounded BF16 sequence with a KV cache.")
        inputs = np.asarray(x.view(mx.uint16))[0]
        results = []
        # Each batch is causal. A fresh MLX-LM cache starts at position zero,
        # which also resets the provider's KV state for every delegated layer.
        for start in range(0, len(inputs), MAX_ROWS):
            batch = inputs[start:start + MAX_ROWS]
            results.append(self.evaluate([len(batch), cache.offset], batch.tobytes(), batch.nbytes))
            cache.offset += len(batch)
        return mx.array(np.frombuffer(b"".join(results), dtype=np.uint16)).view(mx.bfloat16).reshape(x.shape)


class _RemoteMLP:
    """Keep the original router locally and delegate only its weighted expert sum."""

    def __init__(self, mlp, upload, evaluate):
        if not mlp.norm_topk_prob or mlp.sharding_group is not None:
            raise ValueError("Expected a single normalized Qwen3 router.")
        bank = mlp.switch_mlp
        _ExpertBank(bank, mlp.num_experts)
        for identifier, layout in LAYOUTS.items():
            if (layout.count == mlp.num_experts and layout.top == mlp.top_k
                    and all(bank[name][key].shape == shape and bank[name][key].nbytes == n
                            for name, key, shape, n in layout.tensors())):
                break
        else:
            raise ValueError("Unsupported expert layout.")
        self.gate, self.layout, self.evaluate = mlp.gate, layout, evaluate
        upload(identifier, (memoryview(np.asarray(bank[name][key].view(mx.uint8))).cast("B")
                            for name, key, _, _ in layout.tensors()))

    def __call__(self, x):
        return self.decode(x.shape, [self.evaluate(*request) for request in self.encode(x)])

    def encode(self, x):
        """Materialize immutable request bytes on the MLX owner thread."""
        if x.ndim != 3 or x.shape[0] != 1 or x.shape[-1] != self.layout.width or x.dtype != mx.bfloat16:
            raise ValueError("Expected a BF16 sequence.")
        k = self.layout.top
        probs = mx.softmax(self.gate(x), axis=-1, precise=True)
        ids = mx.stop_gradient(mx.argpartition(probs, kth=-k, axis=-1)[..., -k:])
        scores = mx.take_along_axis(probs, ids, axis=-1)
        scores = scores / mx.sum(scores, axis=-1, keepdims=True)
        if scores.dtype != mx.bfloat16:
            raise ValueError("Expected BF16 routing weights.")
        inputs = np.asarray(x.view(mx.uint16))[0]
        slots = np.asarray(ids.astype(mx.uint8))[0]
        weights = np.asarray(scores.view(mx.uint16))[0]
        for offset in range(0, x.shape[1], MAX_ROWS):
            section = slice(offset, offset + MAX_ROWS)
            data = inputs[section].tobytes() + slots[section].tobytes() + weights[section].tobytes()
            rows = len(inputs[section])
            yield rows, data, rows * self.layout.width * 2

    @staticmethod
    def decode(shape, results):
        return mx.array(np.frombuffer(b"".join(results), dtype=np.uint16)).view(mx.bfloat16).reshape(shape)
