"""Desktop and CLI boundaries, without starting a runtime or opening a socket."""

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import Generation
from ramo.__main__ import main
from ramo._desktop import generate
from ramo._model_worker import complete


class GenerationTest(unittest.TestCase):
    @patch("ramo._desktop.load")
    def test_single_desktop_query(self, load):
        backend = load.return_value
        backend.encode.return_value = [1]
        backend.tokens.return_value = [3]
        backend.decode.return_value = "answer"
        backend.peak_bytes.return_value = 120
        path = Path(__file__).resolve().parent
        request = dict(backend="mlx", path=str(path), prompt="hello", limit=1, stream=True)
        result = generate(request)
        load.assert_called_once_with("mlx", path, 2048, True)
        backend.close.assert_called_once()
        self.assertEqual(result["text"], "answer")
        self.assertEqual(result["count"], 1)
        self.assertNotIn("token_ids", result)
        self.assertIsNone(result["decode_tps"])
        self.assertIsNotNone(result["ttft_ms"])

    @patch("ramo._desktop.load")
    def test_desktop_refuses_invalid_or_remote_requests(self, load):
        request = dict(backend="llama", path=str(Path(__file__).resolve()), prompt="hello", limit=1)
        for override in (dict(lease="remote"), dict(stream=True), dict(backend="other"), dict(limit=True),
                         dict(limit=129), dict(path="model.gguf"), dict(prompt="  "), dict(prompt="a"*32769)):
            with self.assertRaises(ValueError):
                generate(request | override)
        load.assert_not_called()

    @patch("ramo._desktop.load")
    def test_no_tokens_and_fresh_timing(self, load):
        backend = load.return_value
        backend.tokens.return_value = []
        backend.decode.return_value = ""
        result = complete(backend, 64, [2], 8)
        self.assertFalse(result["token_ids"])
        self.assertIsNone(result["decode_tps"])
        self.assertIsNone(result["ttft_ms"])
        with self.assertRaises(ValueError):
            complete(backend, 64, [2]*60, 8)
        backend.tokens.assert_called_once()

    @patch("ramo.__main__.Client")
    @patch("ramo.__main__.LocalModel")
    def test_local_cli_never_starts_agent(self, local, client):
        model = local.return_value.__enter__.return_value
        model.generate.return_value = Generation("answer", (3,), 1, 21, None, 25, None)
        model.load_ms = 56
        argv = ["ramo", "generate", "--backend", "llama", "--model", "tiny.gguf", "--cpu"]
        out = io.StringIO()
        with patch.object(sys, "argv", argv), patch("builtins.input", return_value="hello"), \
                contextlib.redirect_stdout(out):
            self.assertEqual(main(), 0)
        self.assertEqual(json.loads(out.getvalue())["local"]["text"], "answer")
        client.assert_not_called()

    @patch("ramo.__main__.Client")
    @patch("ramo.__main__.LocalModel")
    def test_cli_sharing_requires_both_options(self, local, client):
        argv = ["ramo", "generate", "--backend", "mlx", "--model", "model", "--cpu", "--gpu"]
        for extra in (["--share-weights"], ["--expert-layer", "0"], ["--link", "test"]):
            with patch.object(sys, "argv", argv + extra), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(), 1)
        local.assert_not_called()
        client.assert_not_called()
