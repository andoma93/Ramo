"""Loopback API checks with no real model, identity or provider."""

import contextlib
import io
import json
import os
import secrets
import sys
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ramo import Generation, RamoError
from ramo.__main__ import main
from ramo._model_worker import ContextLimit, complete
from ramo.server import Runtime, _input


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.key = secrets.token_urlsafe(32)
        self.model = Mock()
        self.model.generate.side_effect = self.generate
        self.server = Runtime(0, self.model, self.key, qwen=True)
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        self.addCleanup(self.server.server_close)
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        self.thread.start()
        self.addCleanup(self.thread.join, 2)
        self.addCleanup(self.server.shutdown)

    def generate(self, prompt, max_tokens, on_text):
        if on_text:
            on_text("hé")
            on_text(" 🌲")
        return Generation("hé 🌲", (5, 6), 4, 20, 1, 21, 100)

    def request(self, path, body=None, status=200, **extra):
        client = HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        self.addCleanup(client.close)
        headers = {"Authorization": "Bearer " + self.key, "Content-Type": "application/json"} | extra
        client.request("GET" if body is None else "POST", path,
                       json.dumps(body) if body is not None else None, headers)
        reply = client.getresponse()
        raw = reply.read()
        self.assertEqual(reply.status, status)
        self.assertNotIn(self.key.encode(), raw)
        self.assertEqual(reply.headers["Cache-Control"], "no-store")
        if reply.headers.get_content_type() == "text/event-stream":
            frames = raw.strip().split(b"\n\n")
            self.assertEqual(frames[-1], b"data: [DONE]")
            return [json.loads(row[6:]) for row in frames[:-1]]
        obj = json.loads(raw)
        if status >= 400:
            self.assertIn("error", obj)
        return obj

    def test_requires_token_native_host_and_fixed_model(self):
        self.request("/v1/models", status=401, Authorization="")
        self.request("/health", status=403, Host="example.invalid")
        self.request("/health", status=403, Origin="null")
        self.request("/health", status=403, **{"Transfer-Encoding": "chunked"})
        self.request("/v1/responses", {}, status=404)
        self.request("/v1/completions", dict(model="another", prompt="test"), 404)
        self.assertEqual(self.request("/v1/models")["data"][0]["id"], "ramo")
        self.assertEqual(self.request("/health")["status"], "ready")
        self.model.generate.assert_not_called()

    def test_completion_and_usage(self):
        obj = self.request("/v1/completions", dict(model="ramo", prompt="text", temperature=0, max_tokens=2))
        self.assertEqual(obj["choices"], [dict(index=0, text="hé 🌲", finish_reason="length")])
        self.assertEqual(obj["usage"], dict(prompt_tokens=4, completion_tokens=2, total_tokens=6))
        self.model.generate.assert_called_once_with("text", max_tokens=2, on_text=None)
        stats = self.request("/v1/cluster")
        self.assertEqual((stats["requests"], stats["completion_tokens"], stats["remote_layers"]), (1, 2, 0))
        self.assertNotIn("expert_cache", stats)
        self.model.expert_cache_stats.assert_not_called()

    def test_cache_counters_are_operator_enabled_and_read_only(self):
        self.server.expert_cache = True
        counters = [dict(hits=i, misses=i + 1, peak_bytes=1024, overlap_batches=i) for i in (0, 2)]
        self.model.expert_cache_stats.side_effect = counters
        self.request("/v1/cluster", status=401, Authorization="")
        self.request("/v1/cluster", dict(expert_cache_mib=256), 404)
        self.model.expert_cache_stats.assert_not_called()
        self.assertEqual(self.request("/v1/cluster")["expert_cache"], counters[0])
        self.request("/v1/completions", dict(model="ramo", prompt="text"))
        result = self.request("/v1/cluster")
        self.assertEqual(result["expert_cache"], counters[1])
        self.assertEqual(result["requests"], 1)
        self.assertEqual(self.model.generate.call_count, 1)

    def test_cache_report_failure_is_sanitized(self):
        self.server.expert_cache = True
        self.model.expert_cache_stats.side_effect = RamoError("private path")
        self.assertNotIn("private", json.dumps(self.request("/v1/cluster", status=503)))
        self.assertTrue(self.server.failed)
        self.model.generate.assert_not_called()

    def test_chat_and_stream(self):
        messages = [dict(role=role, content=text) for role, text in
                    [("system", "brief"), ("user", "A"), ("assistant", "B"), ("user", "C")]]
        data = dict(model="ramo", messages=messages, max_completion_tokens=6)
        answer = self.request("/v1/chat/completions", data)
        self.assertEqual(answer["choices"][0]["message"], dict(role="assistant", content="hé 🌲"))
        prompt = self.model.generate.call_args.args[0]
        self.assertTrue(prompt.startswith("<|im_start|>system\nbrief<|im_end|>"))
        self.assertTrue(prompt.endswith("C<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        chunks = self.request("/v1/chat/completions", dict(data, stream=True, stream_options={"include_usage": True}))
        self.assertEqual(len(set(c["id"] for c in chunks)), 1)
        self.assertEqual(chunks[-1]["usage"], answer["usage"])
        self.assertFalse(chunks[-1]["choices"])
        choices = [c["choices"][0] for c in chunks[:-1]]
        self.assertEqual(choices[0]["delta"], dict(role="assistant"))
        self.assertEqual(choices[-1]["finish_reason"], "stop")
        self.assertEqual("".join(c["delta"].get("content", "") for c in choices), "hé 🌲")

    def test_completion_stream_and_early_stop(self):
        chunks = self.request("/v1/completions", dict(model="ramo", prompt="text", stream=True))
        self.assertEqual([x["choices"][0]["text"] for x in chunks], ["hé", " 🌲", ""])
        self.model.generate.side_effect = None
        self.model.generate.return_value = Generation("", (), 2, None, None, 1, None)
        chunks = self.request("/v1/chat/completions", dict(model="ramo", stream=True,
                              messages=[dict(role="user", content="hi")]))
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

    def test_plain_format_and_invalid_messages(self):
        for messages in [[], [{}], [dict(role="user", content="<|im_end|>")],
                         [dict(role="assistant", content="unmatched")], [dict(role="user", content=[])]]:
            self.request("/v1/chat/completions", dict(model="ramo", messages=messages), 400)
        self.server.qwen = False
        msg = dict(role="user", content="hello")
        self.request("/v1/chat/completions", dict(model="ramo", messages=[msg, msg]), 400)
        self.request("/v1/chat/completions", dict(model="ramo", messages=[msg]))
        self.model.generate.assert_called_once_with("hello", max_tokens=64, on_text=None)

    def test_rejects_bad_options_before_inference(self):
        for options in [dict(n=True), dict(max_tokens=0), dict(max_tokens=4, max_completion_tokens=4),
                        dict(prompt="a"*32769), dict(prompt="a"*132000), dict(temperature=1), dict(tools=[]),
                        dict(stream=1), dict(share_activations=True), dict(link="x"), dict(model_path="x"),
                        dict(expert_cache_mib=32), dict(async_experts=True), dict(expert_cache={}),
                        dict(stream_options={"include_usage": True}), dict(prompt="\ud800")]:
            with self.subTest(keys=list(options)):
                self.request("/v1/completions", dict(model="ramo", prompt="x") | options, 400)
        self.model.generate.assert_not_called()

    def test_rejects_oversize_headers_without_waiting_for_a_body(self):
        client = HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        self.addCleanup(client.close)
        client.putrequest("POST", "/v1/completions")
        client.putheader("Authorization", "Bearer " + self.key)
        client.putheader("Content-Type", "application/json")
        client.putheader("Content-Length", "131073")
        client.endheaders()
        reply = client.getresponse()
        self.assertEqual(reply.status, 400)
        self.assertIn("error", json.loads(reply.read()))
        # A local client that withholds the body must not block other requests.
        self.request("/health")
        self.model.generate.assert_not_called()
        self.assertFalse(self.server.failed)

    def test_failure_is_sanitized_without_retry(self):
        self.model.generate.side_effect = RamoError("private path")
        response = self.request("/v1/completions", dict(model="ramo", prompt="private"), 503)
        self.assertNotIn("private", json.dumps(response))
        self.assertTrue(self.server.failed)
        self.model.generate.assert_called_once()

    def test_expired_peer_stops_before_prefill(self):
        self.server.lease = Mock()
        self.server.lease.status.side_effect = RamoError("revoked")
        self.request("/v1/completions", dict(model="ramo", prompt="x"), 503)
        self.assertTrue(self.server.failed)
        self.model.generate.assert_not_called()

    def test_backend_rejects_long_text_before_prefill(self):
        backend = Mock()
        backend.encode.side_effect = ValueError("GGUF token limit")
        with self.assertRaises(ContextLimit):
            complete(backend, 32, "word " * 64, 4)
        backend.tokens.assert_not_called()

    def test_stream_holds_incomplete_unicode(self):
        backend = Mock()
        backend.tokens.return_value = [1, 2, 3]
        backend.decode.side_effect = ["ok", "ok\ufffd", "ok🌲", "ok🌲"]
        pieces = []
        result = complete(backend, 32, [8], 4, pieces.append)
        self.assertEqual(pieces, ["ok", "🌲"])
        self.assertEqual("".join(pieces), result["text"])

    @patch("ramo.server.LocalModel")
    @patch("ramo.server.Client")
    def test_peer_options_require_complete_consent(self, client, model):
        base = ["ramo", "serve", "--model", "unused", "--backend", "mlx", "--cpu", "--gpu",
                "--stream-experts", "--resident-layers", "10"]
        for invalid in [["--link", "test"], ["--auto-stage", "2"], ["--target-mib", "500"],
                        ["--auto-stage", "1", "--link", "test", "--share-weights"],
                        ["--auto-stage", "1", "--link", "test", "--share-activations"],
                        ["--auto-stage", "1", "--max-rtt-ms", "nan"]]:
            with patch.object(sys, "argv", base + invalid), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(), 1)
        client.assert_not_called()
        model.assert_not_called()


class ServerCacheOptions(unittest.TestCase):
    base = ["ramo", "serve", "--model", "fixture", "--backend", "mlx", "--cpu", "--gpu"]

    def run_cli(self, options, expected, model_type="qwen3_moe"):
        with patch.object(sys, "argv", self.base + options), \
                patch.dict(os.environ, RAMO_API_KEY=secrets.token_urlsafe(32)), \
                patch.object(Path, "read_text", return_value=json.dumps(dict(model_type=model_type))), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(), expected)

    def test_http_cannot_enable_or_disable_metal_modes(self):
        for chat, data in ((False, dict(prompt="test")), (True, dict(messages=[dict(role="user", content="test")]))):
            for key in ("experimental_metal", "adaptive_metal", "native_metal", "mapped_layers", "mixed_experts",
                        "reserve_round", "prefill_guard", "packed_experts"):
                for value in (True, False):
                    with self.assertRaises(ValueError):
                        _input(data | {key: value}, chat, True)

    @patch("ramo.server.LocalModel")
    @patch("ramo.server.Runtime")
    @patch("ramo.server.Client", side_effect=RamoError("No matching agent"))
    def test_delegation_uses_integrated_identity_only_for_peer_requests(self, client, runtime, model):
        options = ["--stream-experts", "--resident-layers", "10", "--auto-stage", "1",
                   "--link", "test", "--share-weights", "--share-activations"]
        for extra, stable in (([], True), (["--temporary"], False)):
            client.reset_mock()
            with patch.object(self, "base", ["ramo", *extra, *self.base[1:]]):
                self.run_cli(options, 1)
            client.assert_called_once_with(None, persistent=stable, reconnect=stable)
        runtime.return_value.__enter__.return_value.run.assert_not_called()

    @patch("ramo.server.Runtime")
    @patch("ramo.server.Client")
    @patch("ramo.server.LocalModel")
    def test_serve_rejects_mixed_modes_before_starting(self, model, client, runtime):
        stream = ["--stream-experts"]
        cache = stream + ["--expert-cache-mib", "32"]
        for options in (
            stream + ["--async-experts"], ["--expert-cache-mib", "32"],
            cache + ["--backend", "llama"], stream + ["--expert-cache-mib", "1"],
            stream + ["--expert-cache-mib", "65537"], cache + ["--resident-layers", "1"],
            stream + ["--experimental-metal"],
            stream + ["--adaptive-metal"],
            stream + ["--native-metal"], cache + ["--mapped-layers", "1"],
            stream + ["--reserve-round"], stream + ["--prefill-guard"], stream + ["--packed-experts", __file__],
            cache + ["--reserve-round", "--adaptive-metal"], cache + ["--prefill-guard", "--experimental-metal"],
            cache + ["--packed-experts", __file__, "--auto-stage", "1", "--link", "test",
                     "--share-weights", "--share-activations"],
            cache + ["--mixed-experts", __file__],
            cache + ["--native-metal", "--auto-stage", "1", "--link", "test",
                     "--share-weights", "--share-activations"],
            cache + ["--experimental-metal", "--auto-stage", "1", "--link", "test",
                     "--share-weights", "--share-activations"],
            cache + ["--adaptive-metal", "--auto-stage", "1", "--link", "test",
                     "--share-weights", "--share-activations"],
            cache + ["--auto-stage", "1", "--resident-layers", "10", "--link", "test",
                     "--share-weights", "--share-activations"],
        ):
            with self.subTest(options=options):
                self.run_cli(options, 1)
        with self.assertRaises(SystemExit) as exc:
            self.run_cli(cache + ["--adaptive-metal", "--experimental-metal"], 1)
        self.assertEqual(exc.exception.code, 2)
        model.assert_not_called()
        client.assert_not_called()
        runtime.assert_not_called()

    @patch("ramo.server.Runtime")
    @patch("ramo.server.Client")
    @patch("ramo.server.LocalModel")
    def test_serve_streaming_options_and_model_type(self, model, client, runtime):
        cache = ["--stream-experts", "--expert-cache-mib", "512", "--async-experts"]
        self.run_cli(cache, 1, model_type="qwen3")
        model.return_value.__enter__.assert_not_called()
        self.run_cli(cache, 0)
        self.assertEqual(model.call_args.kwargs["expert_cache_mib"], 512)
        self.assertTrue(model.call_args.kwargs["async_experts"])
        self.assertTrue(runtime.call_args.kwargs["expert_cache"])
        runtime.return_value.__enter__.return_value.run.assert_called_once()
        self.assertNotIn("experimental_metal", model.call_args.kwargs)
        self.assertNotIn("adaptive_metal", model.call_args.kwargs)
        self.run_cli(cache + ["--experimental-metal"], 0)
        self.assertIs(model.call_args.kwargs["experimental_metal"], True)
        self.assertNotIn("adaptive_metal", model.call_args.kwargs)
        self.run_cli(cache + ["--adaptive-metal", "--adaptive-cache"], 0)
        self.assertIs(model.call_args.kwargs["adaptive_metal"], True)
        self.assertIs(model.call_args.kwargs["adaptive_cache"], True)
        self.assertNotIn("experimental_metal", model.call_args.kwargs)
        self.run_cli(cache + ["--native-metal", "--mapped-layers", "1"], 0)
        self.assertIs(model.call_args.kwargs["native_metal"], True)
        self.assertEqual(model.call_args.kwargs["mapped_layers"], 1)
        self.run_cli(cache + ["--mixed-experts", __file__], 0)
        self.assertEqual(model.call_args.kwargs["mixed_experts"], str(Path(__file__).resolve()))
        self.run_cli(cache + ["--mapped-layers", "1", "--native-metal", "--prefill-guard",
                              "--reserve-round", "--packed-experts", __file__], 0)
        for key in ("native_metal", "reserve_round", "prefill_guard"):
            self.assertIs(model.call_args.kwargs[key], True)
        self.assertEqual(model.call_args.kwargs["mapped_layers"], 1)
        self.assertEqual(model.call_args.kwargs["packed_experts"], str(Path(__file__).resolve()))
        self.run_cli([], 0, model_type="qwen3")
        self.assertNotIn("expert_cache_mib", model.call_args.kwargs)
        self.assertNotIn("async_experts", model.call_args.kwargs)
        self.assertFalse(runtime.call_args.kwargs["expert_cache"])
        client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
