"""Compare cached greedy decoding with pinned MLX-LM using synthetic logits only."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class ToyModel:
    """Include the full prefix in each prediction through a tiny per-request cache."""

    def __init__(self, mx, *, near_tie=False):
        self.mx = mx
        self.near_tie = near_tie
        self.calls = []
        self.inputs = []
        self.caches = []

    def make_cache(self):
        entry = SimpleNamespace(offset=0, state=self.mx.array([[0]]))
        self.caches.append(entry)
        return [entry]

    def __call__(self, tokens, cache):
        mx = self.mx
        entry, = cache
        self.calls.append((entry.offset, tokens.shape))
        self.inputs.extend(tokens[0].tolist())
        sums = mx.cumsum(tokens.astype(mx.int32), axis=-1) + entry.state
        entry.offset += tokens.shape[1]
        entry.state = sums[:, -1:]
        if self.near_tie:
            # The second logit wins before normalization but ties after BF16 rounding.
            logits = mx.array([0, 0.00001, 0, 0], dtype=mx.bfloat16)
            return mx.broadcast_to(logits, (*tokens.shape, 4))
        target = (sums + 1) % 17
        return -mx.abs(mx.arange(17) - target[..., None]).astype(mx.bfloat16)


class CachedDecodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import mlx.core as mx
            from mlx_lm.generate import generate_step
        except ImportError as exc:
            raise unittest.SkipTest("Optional MLX dependencies unavailable.") from exc
        if not mx.metal.is_available():
            raise unittest.SkipTest("Metal unavailable.")
        from ramo._mlx import _cached_decode
        cls.mx = mx
        cls.reference = staticmethod(generate_step)
        cls.decode = staticmethod(_cached_decode)

    def test_prefill_boundaries_and_greedy_ids(self):
        for size, chunks in ((1, []), (2, [1]), (2048, [2047]), (2049, [2048]),
                             (2050, [2048, 1]), (4097, [2048, 2048]), (4098, [2048, 2048, 1])):
            with self.subTest(prompt_tokens=size):
                prompt = [(i * 3 + 2) % 17 for i in range(size)]
                reference, cached = ToyModel(self.mx), ToyModel(self.mx)
                expected = [token for token, _ in self.reference(self.mx.array(prompt), reference, max_tokens=4)]
                actual = list(self.decode(cached, prompt, 4, set()))
                self.assertEqual(actual, expected)
                self.assertTrue(all(type(token) is int for token in actual))
                self.assertEqual(cached.inputs, prompt + expected[:-1])
                self.assertEqual([shape for _, shape in cached.calls], [(1, n) for n in chunks + [1] * 4])
                # The stock generator can evaluate one more step before yielding.
                self.assertEqual(cached.calls, reference.calls[:len(cached.calls)])

    def test_eos_is_neither_emitted_nor_fed_back(self):
        for prompt, stop in (([16], 0), ([1], 2)):
            with self.subTest(stop=stop):
                model = ToyModel(self.mx)
                expected = [token for token, _ in self.reference(self.mx.array(prompt), ToyModel(self.mx),
                                                                  max_tokens=5)]
                eos = {expected[stop], 99}
                self.assertEqual(list(self.decode(model, prompt, 5, eos)), expected[:stop])
                self.assertEqual(model.inputs, prompt + expected[:stop])
                self.assertEqual(len(model.calls), stop + 1)

    def test_first_yield_and_cancellation_have_no_lookahead(self):
        model = ToyModel(self.mx)
        pending = self.decode(model, [3, 5, 7], 4, set())
        first = next(pending)
        self.assertEqual(model.calls, [(0, (1, 2)), (2, (1, 1))])
        pending.close()
        self.assertEqual(model.inputs, [3, 5, 7])
        self.assertEqual(list(self.decode(model, [3, 5, 7], 1, set())), [first])
        self.assertEqual(model.calls[2:], model.calls[:2])
        self.assertEqual(len(model.caches), 2)
        self.assertIsNot(model.caches[0], model.caches[1])

    def test_bfloat16_log_probability_tie_matches_reference(self):
        reference = ToyModel(self.mx, near_tie=True)
        expected = [token for token, _ in self.reference(self.mx.array([1]), reference, max_tokens=2)]
        self.assertEqual(expected, [0, 0])
        actual = self.decode(ToyModel(self.mx, near_tie=True), [1], 2, set())
        self.assertEqual(list(actual), expected)


    def test_isolated_verification_rejects_unnormalized_or_sharded_routing(self):
        from ramo._mlx import MLXBackend
        backend = MLXBackend.__new__(MLXBackend)
        for normalized, group in ((False, None), (True, object())):
            layer = SimpleNamespace(mlp=SimpleNamespace(norm_topk_prob=normalized, sharding_group=group))
            backend.model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
            with self.assertRaisesRegex(ValueError, "normalized single-device"):
                backend.adaptive_decode(automatic=False, topic=False)

    def test_speculative_prefixes_use_real_cache_and_preserve_target(self):
        from mlx_lm.models.cache import KVCache
        from ramo._decode_policy import DecodePolicy
        from ramo._mlx import _adaptive_tokens
        from ramo._resident import GlobalExpertCache
        mx = self.mx
        entries = GlobalExpertCache(32, 1, 128)
        self.addCleanup(entries.close)
        pool = SimpleNamespace(cache=entries, pending=None, drain=lambda: mx.eval(pool.pending) if pool.pending else None)
        bank = SimpleNamespace(pool=pool, advice=SimpleNamespace(enabled=False), count=128,
                               _read=lambda _: None, _run=lambda x, slots: mx.zeros((1, 1, 8, 1)))

        def attention(x, mask, cache):
            cache.update_and_fetch(x[:, None], x[:, None])
            return mx.zeros_like(x)

        def embed(ids):
            return ids[..., None].astype(mx.float32)

        block = SimpleNamespace(mlp=SimpleNamespace(switch_mlp=bank, gate=lambda x: mx.zeros((1, 1, 128))),
                                self_attn=attention, input_layernorm=lambda h: h, post_attention_layernorm=lambda h: h)

        class Cyclic:
            model = SimpleNamespace(layers=[block], embed_tokens=embed, norm=lambda h: h)

            def lm_head(self, x):
                return -mx.abs(mx.arange(8) - ((x + 1) % 7))

            def __call__(self, ids, cache):
                h = embed(ids)
                attention(h, None, cache[0])
                return self.lm_head(h)

        for prefix, stop, count in (([0, 1, 2, 3, 4, 5, 6], set(), 8),
                                    ([0, 1, 2, 3, 4, 5, 0], set(), 5),
                                    ([0, 1, 2, 3, 4, 5, 6], {5}, 2)):
            with self.subTest(prefix=prefix, stop=stop):
                policy = DecodePolicy(automatic=False)
                cache = [KVCache()]
                prompt = prefix + [0, 1, 2]
                tokens = _adaptive_tokens(Cyclic(), prompt, count + bool(stop), stop, cache, policy, None, None)
                self.assertEqual(next(tokens), 3)
                self.assertEqual(cache[0].offset, 1)
                result = [3] + list(tokens)
                self.assertEqual(result, [(3 + i) % 7 for i in range(count)])
                self.assertEqual(cache[0].offset, count + bool(stop))
                self.assertGreater(policy.counts["spec_attempts"], 0)
                if prefix[-1] == 0:
                    self.assertGreater(policy.counts["spec_rejected"], 0)
                actual = cache[0].keys_and_values()[0].reshape(-1).tolist()
                self.assertEqual(actual, ([2] + result)[:cache[0].offset])


if __name__ == "__main__":
    unittest.main()
