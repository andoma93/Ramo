"""Single-sequence Qwen3 routing experiments on Apple silicon."""

from functools import lru_cache

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache


@lru_cache(maxsize=1)
def _top8():
    # Softmax outputs are nonnegative. Rank the original BF16 representation
    # with a stable expert-ID tiebreaker, preserving the pinned MLX order.
    return mx.fast.metal_kernel(
        name="ramo_route_128", input_names=["prob"], output_names=["ids", "selected"],
        source="""
        uint lane = thread_index_in_simdgroup;
        uint rank[4];
        for (uint j = 0; j < 4; ++j) {
            uint i = lane + 32 * j;
            rank[j] = (uint(as_type<ushort>(prob[i])) << 8) | i;
        }
        for (int k = 7; k >= 0; --k) {
            uint best = simd_max(max(max(rank[0], rank[1]), max(rank[2], rank[3])));
            if (lane == 0) {
                ids[k] = best & 255;
                selected[k] = prob[best & 255];
            }
            for (uint j = 0; j < 4; ++j)
                if (rank[j] == best) rank[j] = 0;
        }
        """)


def route(prob):
    """Keep the original softmax rounding and normalization."""
    if prob.shape != (1, 1, 128) or prob.dtype != mx.bfloat16:
        raise ValueError("The Metal router expects one BF16 row of 128 probabilities.")
    ids, weights = _top8()(inputs=[prob], grid=(32, 1, 1), threadgroup=(32, 1, 1),
                            output_shapes=[(1, 1, 8)] * 2, output_dtypes=[mx.uint32, mx.bfloat16])
    return ids, weights / mx.sum(weights, axis=-1, keepdims=True)


def _mix(h, y, scores):
    return h + (y * scores[..., None]).sum(axis=-2).astype(y.dtype)


class DeviceRouter:
    """Run short stretches of hot layers with one host check per group.

    Never mutate the shared tables during a group. A missing slot uses a
    safe temporary index. No such output can cross the commit boundary.
    Replay from the first miss using the exact router and original hidden
    state. Each later attention cache loses its one speculative position.
    """

    def __init__(self, blocks):
        self.banks = [b.mlp.switch_mlp for b in blocks]
        self.gates = [b.mlp.gate for b in blocks]
        if (len(blocks) != 48 or any(
                b.mlp.num_experts != 128 or b.mlp.top_k != 8 or not b.mlp.norm_topk_prob
                or b.mlp.sharding_group is not None for b in blocks)):
            raise ValueError("Device routing requires the single-device Qwen3 30B MoE layout.")
        self.committed = self.replayed = self.groups = 0
        self.reset()

    def reset(self):
        self.streak = [0] * len(self.banks)
        self.step = 0

    def stats(self):
        return dict(route_groups=self.groups, route_hits=self.committed, route_retries=self.replayed)

    def _end(self, start):
        end = start
        while end < min(start + 6, len(self.banks)) and self.streak[end] >= 7:
            end += 1
        return max(start + 1, end)

    @staticmethod
    def _inputs(block, h, mask, cache):
        h = h + block.self_attn(block.input_layernorm(h), mask, cache)
        x = block.post_attention_layernorm(h)
        ids, scores = route(mx.softmax(block.mlp.gate(x), axis=-1, precise=True))
        return h, x, ids, scores

    def _regular(self, i, h, x, ids, scores):
        bank = self.banks[i]
        prior = bank.pool.cache._misses
        # A rotating subset bounds the cost of trying the next gate early.
        # A forecast never participates in the weighted sum or slot selection.
        if (bank.predictor and i + 1 < len(self.banks) and i % 6 == self.step % 6
                and self.streak[i + 1] == 0 and bank.pool.cache.slots >= 1536
                and bank.advice.enabled):
            estimate = self.gates[i + 1](x)
            guess = mx.argpartition(estimate, kth=-5, axis=-1)[..., -5:]
            mx.eval(ids, guess)
            bank.predictor.forecast = guess.reshape(-1).tolist()
        y = bank(x, ids)
        self.streak[i] = self.streak[i] + 1 if bank.pool.cache._misses == prior else 0
        return _mix(h, y, scores)

    def _group(self, blocks, h, mask, cache, start, end):
        pool = self.banks[start].pool
        entries = pool.cache
        group = []
        for i in range(start, end):
            h, x, ids, scores = self._inputs(blocks[i], h, mask, cache[i])
            group.append((h, x, ids, scores))
            # Use an immutable map snapshot until the final output is ready.
            lookup = mx.array(entries.slot_map[i], dtype=mx.uint32)
            slots = mx.take(lookup, ids)
            bank = self.banks[i]
            y = bank._device_run(x, slots)
            h = _mix(h, y, scores)
        pool.pending = h
        routes = mx.concatenate([g[2] for g in group], axis=1)
        mx.eval(h, routes)
        pool.pending = None
        self.groups += 1
        for i, ids in enumerate(routes.tolist()[0], start):
            if not entries.confirm_hits(i, ids):
                for j in range(i + 1, end):
                    if cache[j].trim(1) != 1:
                        raise RuntimeError("Could not roll back a provisional attention position.")
                self.replayed += end - i
                return i + 1, self._regular(i, *group[i - start])
            self.committed += 1
            bank = self.banks[i]
            if bank.predictor:
                bank.predictor.observe(i, ids, entries, bank.advice, bank.layers)
            self.streak[i] += 1
        return end, h

    def __call__(self, model, tokens, cache):
        blocks = model.model.layers
        if (tokens.shape != (1, 1) or len(cache) != len(blocks)
                or any(type(c) is not KVCache for c in cache)):
            raise ValueError("Expected one token and unquantized KV caches.")
        h = model.model.embed_tokens(tokens)
        mask = create_attention_mask(h, cache[0])
        i = 0
        while i < len(blocks):
            end = self._end(i)
            if end == i + 1:
                h = self._regular(i, *self._inputs(blocks[i], h, mask, cache[i]))
                i += 1
            else:
                i, h = self._group(blocks, h, mask, cache, i, end)
        self.step += 1
        return model.lm_head(model.model.norm(h))
