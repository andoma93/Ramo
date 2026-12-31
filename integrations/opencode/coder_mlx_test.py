"""Offline MLX comparator tests using fake token receipts and grading."""

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import coder_mlx as trial


class MLXTests(unittest.TestCase):
    @patch.object(trial.hashlib, "file_digest")
    def test_pinned_snapshot(self, verify):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            config = root / "config.json"
            config.write_text('{"model_type":"qwen3","quantization":{"bits":4}}')
            target = root / "blob"
            target.touch()
            file = root / "model.safetensors"
            try:
                file.symlink_to(target)
            except OSError:
                file.touch()
            verify.return_value.hexdigest.return_value = "wrong"
            with self.assertRaises(ValueError):
                trial.checkpoint(root)
            verify.return_value.hexdigest.return_value = trial.DIGEST
            self.assertEqual(root, trial.checkpoint(root))
            extra = root / "model-2.safetensors"
            extra.touch()
            with self.assertRaises(ValueError):
                trial.checkpoint(root)
            extra.unlink()
            config.write_text('{"model_type":"other","quantization":{"bits":4}}')
            with self.assertRaises(ValueError):
                trial.checkpoint(root)
            self.assertEqual(verify.call_count, 2)

    def test_offline_loader_and_greedy_sampler(self):
        load = Mock(return_value=("model", "tokenizer"))
        batch = Mock()
        modules = {"mlx_lm": SimpleNamespace(load=load),
                   "mlx_lm.generate": SimpleNamespace(batch_generate=batch),
                   "mlx_lm.sample_utils": SimpleNamespace(greedy_sampler="greedy")}
        with patch.dict("sys.modules", modules), patch.dict(os.environ, HF_HUB_OFFLINE="0"):
            _, generate = trial.runtime("snapshot")
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            load.assert_called_once_with("snapshot", trust_remote_code=False,
                                         tokenizer_config={"trust_remote_code": False, "local_files_only": True})
            generate([[1]], 512)
            batch.assert_called_once_with("model", "tokenizer", [[1]], max_tokens=512,
                                          sampler="greedy", return_token_ids=True)

    @patch.object(trial.quality_trials, "resolve_image", return_value=("image-id", "arm64"))
    @patch.object(trial, "checkpoint")
    @patch.object(trial, "runtime")
    def test_all_groups_scored_after_timing(self, runtime, checkpoint, resolve):
        for concise, transfer in ((False, False), (True, False), (True, True)):
            groups = 4 if transfer else 3
            tokenizer = Mock()
            tokenizer.apply_chat_template.return_value = [1, 2, 3]
            generate = Mock(return_value=SimpleNamespace(
                texts=["private response"] * 4, token_ids=[[1] * n for n in (100, 384, 511, 512)]))
            runtime.return_value = tokenizer, generate

            def check(image, name, cases, code):
                self.assertEqual(generate.call_count, groups + 1)
                self.assertEqual((image, code), ("image-id", "private response"))
                return "pass", True, len(cases)

            out = io.StringIO()
            args = ["--model", "private-directory", "--image", "private-image"]
            with patch.object(trial.quality_trials, "check", side_effect=check) as grade, contextlib.redirect_stdout(out):
                trial.main(args + (["--concise"] if concise else []) + (["--transfer"] if transfer else []))
            self.assertEqual(grade.call_count, 3 * groups)
            self.assertEqual([len(c.args[0]) for c in generate.call_args_list], [1] + [4] * groups)
            self.assertEqual([c.args[1] for c in generate.call_args_list], [10] + [512] * groups)
            instruction = trial.CONCISE if concise else trial.STANDARD
            self.assertTrue(all(c.args[0][0]["content"] == instruction
                                for c in tokenizer.apply_chat_template.call_args_list))
            report = json.loads(out.getvalue())
            self.assertEqual(report["summary"]["solved"], 3 * groups)
            self.assertEqual(report["new_tasks"]["solved_at_least_384_tokens"], 4)
            self.assertEqual(report["summary"]["truncated"], groups)
            self.assertEqual(report["new_tasks"]["cases"], 56)
            for private in (instruction, "private response", "private-directory", "private-image",
                            trial.coder_validation.PROMPTS[0]):
                self.assertNotIn(private, out.getvalue())

    def test_incomplete_receipts_fail(self):
        for n in (0, 513):
            reply = SimpleNamespace(texts=["code"] * 4, token_ids=[[1] * n] * 4)
            with self.assertRaises(ValueError):
                trial.measure(["question"] * 4, lambda _: [1], lambda *args: reply)


if __name__ == "__main__":
    unittest.main()
