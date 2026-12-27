"""Offline checks with synthetic logits and no MLX model or device."""

from contextlib import nullcontext, redirect_stdout
import csv
from io import StringIO
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import precision_quality as quality

try:
    import numpy as np
except ImportError:
    np = None


def wheel(platform=15):
    return SimpleNamespace(version="0.33.0", read_text=lambda name: f"Tag: cp313-cp313-macosx_{platform}_0_arm64\n")


class ArchiveTests(unittest.TestCase):
    def test_suites_are_disjoint(self):
        texts = [text for held in (False, True) for _, text in quality.cases(held)]
        self.assertEqual(len(set(texts)), 30)

    def test_private_exclusive_and_incomplete(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "reference"
            with self.assertRaises(MemoryError):
                with quality.archive(path, True, b"a") as stream:
                    stream.write(b"partial")
                    raise MemoryError()
            self.assertFalse(path.exists())
            with quality.archive(path, True, b"a") as stream:
                stream.write(b"data")
            if os.name == "posix":
                self.assertEqual(path.stat().st_mode & 0o077, 0)
            with self.assertRaises(FileExistsError), quality.archive(path, True, b"a"):
                self.fail("Existing archive opened for writing.")
            with self.assertRaises(ValueError), quality.archive(path, False, b"b"):
                self.fail("Incorrect suite accepted.")
            with self.assertRaises(ValueError), quality.archive(path, False, b"a"):
                pass  # The unread content must be detected.
            self.assertEqual(path.read_bytes(), b"adata")

    def test_pressure_unavailable_or_high(self):
        for level in (None, 2, 4):
            with patch.object(quality, "snapshot", return_value={"pressure_level": level}):
                with self.assertRaises(MemoryError):
                    quality.guard()

    def test_build_tags_and_runtime_version_must_match(self):
        with tempfile.TemporaryDirectory() as root:
            args = SimpleNamespace(model=Path(root), tokens=12, cache_mib=6000, held_out=False)
            for name in ("config.json", "tokenizer.json"):
                (args.model / name).write_bytes(b"{}")
            packages = {"mlx": wheel(), "mlx-metal": wheel()}
            with (patch.object(quality, "distribution", side_effect=packages.__getitem__),
                  patch.object(quality, "version", return_value="0.32.2") as release):
                header = quality.identity(args, "1.0.0")
                release.assert_called_once_with("mlx-lm")
                for name in packages:
                    packages[name] = wheel(27)
                    self.assertNotEqual(header, quality.identity(args, "1.0.0"))
                    packages[name] = wheel()
                release.return_value = "0.32.3"
                self.assertNotEqual(header, quality.identity(args, "1.0.0"))
                packages["mlx"].read_text = lambda name: None
                with self.assertRaises(ValueError):
                    quality.identity(args, "1.0.0")


class FakeBackend:
    vocab = 8
    eos = {0}

    def __init__(self):
        self.sequences = []
        self.mixed = False
        self.closed = False
        self.rebalances = 0

    def _rebalance(self):
        self.rebalances += 1

    def encode(self, text):
        return [6, 5, 4, 3, 2] if text in quality.CORPUS else [6, 5]

    def model(self, x, cache):
        state = cache[0].state
        if not state:
            self.sequences.append(state)
        state.extend(x[0].tolist())
        # Make the candidate predict EOS at every step. The reference
        # terminates at the second step, except on the fixed corpus targets.
        winner = 0 if self.mixed or len(state) == 3 else 1
        raw = np.zeros((1, 1, self.vocab), np.float32)
        raw[0, 0, winner] = 4
        return raw

    def mixed_decode(self, path):
        self.mixed = True
        self._mixed = SimpleNamespace(source_digest=self.source_digest)

    def close(self):
        self.closed = True


@unittest.skipUnless(np is not None, "Install the optional NumPy dependency for synthetic logit tests.")
class QualityTests(unittest.TestCase):
    def test_distribution_and_target_metrics(self):
        ref = np.log([.4, .2, .1, .1, .1, .1])
        cand = np.log([.05, .25, .2, .2, .2, .1])
        metrics = quality.score(ref, cand, 1, 0, 1)
        self.assertEqual(metrics["agreed"], 0)
        self.assertEqual(metrics["ref_in_top5"], 0)
        self.assertEqual(metrics["target_correct"], 1)
        self.assertEqual(metrics["ref_target_correct"], 0)
        self.assertAlmostEqual(metrics["mixed_nll"] - metrics["ref_nll"], math.log(.2 / .25))
        self.assertAlmostEqual(metrics["kl_ref_mixed"], sum(math.exp(x) * (x - y) for x, y in zip(ref, cand)))
        self.assertAlmostEqual(quality.score(ref, ref, 1, 0, 0)["kl_ref_mixed"], 0.)
        ties = np.zeros(7)
        self.assertEqual(quality.score(ref, ties[:6], 1, 5, 0)["ref_in_top5"], 0)

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.archive = self.root / "private"
        self.source = Mock(return_value=(b"a" * 32, {}))
        self.source_digest = b"a" * 32
        (self.root / "config.json").write_text(json.dumps(dict(model_type="qwen3_moe",
            num_hidden_layers=48, num_experts=128, num_experts_per_tok=8, hidden_size=2048,
            moe_intermediate_size=768)), encoding="utf-8")
        (self.root / "tokenizer.json").write_text("{}", encoding="utf-8")
        self.mx = SimpleNamespace(stream=lambda stream: nullcontext(), array=np.array, float32=np.float32,
                                  eval=lambda *args: None, clear_cache=lambda: None,
                                  logsumexp=lambda x, **kw: np.log(np.exp(x).sum(**kw)))
        self.args = ["precision_quality", "--cpu", "--gpu", "--model", str(self.root), "--tokens", "3"]
        self.create = ["--reference", str(self.archive)]
        self.compare = ["--compare", str(self.archive), "--mixed", str(self.root)]

    def invoke(self, args):
        self.model = FakeBackend()
        self.model.source_digest = self.source_digest
        fake = SimpleNamespace(mx=self.mx, MLXBackend=lambda *a, **k: self.model,
                               wired_limit=lambda *a: nullcontext(), generation_stream=object(),
                               make_prompt_cache=lambda model: [SimpleNamespace(state=[])],
                               greedy_sampler=lambda x: np.argmax(x, axis=-1))
        self.output = StringIO()
        with (patch.dict(sys.modules, {"ramo._mlx": fake, "ramo._mixed": SimpleNamespace(_source=self.source)}),
              patch.dict(os.environ), patch.object(quality, "distribution", return_value=wheel()),
              patch.object(quality, "version", return_value="1.0.0"), patch.object(sys, "argv", self.args + args),
              patch.object(quality, "snapshot", return_value={"pressure_level": 1}),
              redirect_stdout(self.output)):
            quality.main()
        return self.output.getvalue()

    def test_matching_history_and_fresh_attention(self):
        self.assertEqual(self.invoke(self.create), "")
        self.assertFalse(self.model.mixed)
        self.assertTrue(self.model.closed)
        before = self.model.sequences
        self.assertEqual(before, [[6, 5, 1]] * 12 + [[6, 5, 4, 3]] * 3)
        output = self.invoke(self.compare)
        self.source.assert_called_once_with(self.root.resolve())
        self.assertTrue(self.model.mixed and self.model.closed)
        self.assertEqual(self.model.sequences, before)
        self.assertEqual(self.model.rebalances, 15)
        rows = list(csv.DictReader(StringIO(output)))
        self.assertEqual(len(rows), 15)
        self.assertEqual([r["tokens"] for r in rows], ["2"] * 12 + ["3"] * 3)
        self.assertEqual(rows[0]["agreed"], "1")
        self.assertAlmostEqual(float(rows[0]["nll_delta"]), 2.)
        self.assertAlmostEqual(float(rows[-1]["nll_delta"]), 0.)
        self.assertNotIn(str(self.root), output)
        self.assertTrue(all(text not in output for _, text in quality.cases(False)))
        self.assertEqual(set(rows[0]), {"suite", "sdk", "kind", "case", "cache_mib", "prompt_tokens", "tokens",
                                       "agreed", "ref_in_top5", "ref_target_correct", "target_correct",
                                       "ref_nll", "mixed_nll", "nll_delta", "kl_ref_mixed"})

    def test_changed_weights_abort_before_prefill_without_rehashing(self):
        self.invoke(self.create)
        self.source_digest = b"b" * 32
        with self.assertRaisesRegex(ValueError, "original weights"):
            self.invoke(self.compare)
        self.source.assert_called_once_with(self.root.resolve())
        self.assertTrue(self.model.closed)
        self.assertEqual(self.model.sequences, [])
        self.assertEqual(self.output.getvalue(), "")

    def test_wrong_suite_or_corruption_never_prints_partial_csv(self):
        self.invoke(self.create)
        with self.assertRaises(ValueError):
            self.invoke(self.compare + ["--held-out"])
        raw = self.archive.read_bytes()
        for data in (raw[:-55], raw + b"extra", raw[:-1] + bytes([raw[-1] ^ 1])):
            self.archive.write_bytes(data)
            with self.assertRaises(ValueError):
                self.invoke(self.compare)
            self.assertEqual(self.output.getvalue(), "")
            self.assertTrue(self.model.closed)

    def test_pressure_mid_case_closes_model_and_removes_archive(self):
        with patch.object(quality, "guard", side_effect=[None, None, None, MemoryError()]):
            with self.assertRaises(MemoryError):
                self.invoke(self.create)
        self.assertFalse(self.archive.exists())
        self.assertTrue(self.model.closed)
        self.assertEqual(self.output.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
