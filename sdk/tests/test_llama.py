"""Offline GGUF adapter tests. No runtime, model downloads or hardware required."""

import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo._llama import LlamaBackend


def field(key, kind, value):
    return struct.pack("<Q", len(key)) + key + struct.pack("<I", kind) + value


def string(value):
    return struct.pack("<Q", len(value)) + value


def fixture(*extra):
    fields = [
        field(b"general.architecture", 8, string(b"llama")),
        field(b"tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 2) + string(b"a") + string(b"b")),
        field(b"tokenizer.ggml.scores", 9, struct.pack("<IQff", 6, 2, 1, 2)),
        *extra,
    ]
    # Only the metadata is read. The fake native model supplies the tensors.
    return struct.pack("<4sIQQ", b"GGUF", 3, 1, len(fields)) + b"".join(fields) + bytes(32)


class BackendTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "tiny.gguf"
        self.path.write_bytes(fixture())
        self.model = Mock()
        self.model.n_vocab.return_value = 10
        self.model.n_ctx.return_value = 32
        self.model.token_eos.return_value = 2
        self.model.tokenize.return_value = [1, 4]
        self.model.detokenize.return_value = "café".encode()
        self.model.generate.side_effect = lambda *a, **k: (i for i in [3, 4, 5, 6])
        self.api = SimpleNamespace(
            __version__="0.3.38",
            Llama=Mock(return_value=self.model), LLAMA_SPLIT_MODE_NONE=0,
            llama_model_get_vocab=Mock(return_value=101),
            llama_vocab_is_eog=Mock(side_effect=lambda vocab, token: token == 5),
            llama_get_memory=Mock(return_value=102), llama_memory_clear=Mock(),
        )
        runtime = patch.dict(sys.modules, {"llama_cpp": self.api})
        runtime.start()
        self.addCleanup(runtime.stop)

    def open(self):
        backend = LlamaBackend(self.path, 32)
        self.addCleanup(backend.close)
        return backend

    def test_native_options_and_text_round_trip(self):
        backend = self.open()
        kwargs = self.api.Llama.call_args.kwargs
        self.assertEqual(kwargs["model_path"], str(self.path.resolve()))
        self.assertEqual(kwargs["n_ctx"], 32)
        self.assertEqual(kwargs["n_gpu_layers"], 0)
        self.assertEqual(kwargs["split_mode"], self.api.LLAMA_SPLIT_MODE_NONE)
        for option in ("offload_kqv", "op_offload", "flash_attn", "logits_all"):
            self.assertIs(kwargs[option], False)
        self.assertEqual(backend.encode("café"), [1, 4])
        self.model.tokenize.assert_called_once_with("café".encode(), add_bos=True, special=False)
        self.assertEqual(backend.decode([4]), "café")
        self.assertEqual(backend.decode([]), "")
        self.assertIsNone(backend.peak_bytes())

    def test_greedy_limits_eos_eog_and_fresh_runs(self):
        backend = self.open()
        self.assertEqual(list(backend.tokens([1], 1)), [3])
        self.assertEqual(list(backend.tokens([1], 10)), [3, 4])
        self.model.generate.assert_called_with([1], temp=0.0, repeat_penalty=1.0, reset=False)
        self.model.generate.side_effect = lambda *a, **k: (i for i in [2, 3])
        self.assertEqual(list(backend.tokens([1], 3)), [])
        self.assertEqual(self.model.reset.call_count, 3)
        self.assertEqual(self.api.llama_memory_clear.call_count, 3)
        self.api.llama_memory_clear.assert_called_with(102, True)

    def test_partial_run_and_idempotent_close(self):
        backend = self.open()
        stream = backend.tokens([1], 3)
        self.assertEqual(next(stream), 3)
        with self.assertRaises(RuntimeError):
            next(backend.tokens([1], 1))
        stream.close()
        self.assertEqual(list(backend.tokens([1, 4], 1)), [3])
        backend.close()
        backend.close()
        self.model.close.assert_called_once()
        with self.assertRaises(RuntimeError):
            backend.encode("a")
        with self.assertRaises(RuntimeError):
            list(backend.tokens([1], 1))
        with self.assertRaises(RuntimeError):
            backend.decode([1])

    def test_bounds_checked_before_native_execution(self):
        for context in (True, 0, -1, 2**31, 1.5):
            with self.assertRaises(ValueError):
                LlamaBackend(self.path, context)
        self.api.Llama.assert_not_called()
        backend = self.open()
        for ids, limit in (([], 1), ([True], 1), ([-1], 1), ([10], 1), ([1], True),
                           ([1], 32), ([1] * 33, 1), ([1], -1), ("bad", 1)):
            with self.assertRaises(ValueError):
                list(backend.tokens(ids, limit))
        with self.assertRaises(ValueError):
            backend.decode([-1])
        self.model.generate.assert_not_called()
        self.model.detokenize.assert_not_called()
        self.model.tokenize.return_value = [1] * 33
        with self.assertRaises(ValueError):
            backend.encode("too long")

    def test_invalid_or_split_model_never_reaches_loader(self):
        with self.assertRaises(FileNotFoundError):
            LlamaBackend(self.path.with_name("missing.gguf"), 32)
        for name in ("tiny.bin", "tiny-00001-of-00002.gguf", "tiny-2-of-3.GGUF"):
            path = self.path.with_name(name)
            path.write_bytes(fixture())
            with self.assertRaises(ValueError):
                LlamaBackend(path, 32)
        for raw in (b"", b"GGUF", b"abcd" + fixture()[4:], fixture()[:-24],
                    fixture(field(b"split.count", 2, struct.pack("<H", 2))),
                    fixture(field(b"split.no", 2, struct.pack("<H", 0))),
                    fixture(field(b"bad", 9, struct.pack("<IQ", 8, 2**63)))):
            self.path.write_bytes(raw)
            with self.assertRaises(ValueError):
                LlamaBackend(self.path, 32)
        self.api.Llama.assert_not_called()

    def test_cleanup_if_runtime_rejects_context(self):
        self.model.n_ctx.return_value = 16
        with self.assertRaises(ValueError):
            LlamaBackend(self.path, 32)
        self.model.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
