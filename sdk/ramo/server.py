"""One serial, loopback-only runtime. Only the operator can select peers."""

import hmac
import json
import os
import re
import time
import uuid
from contextlib import ExitStack
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from .client import Client, RamoError
from .expert_trial import _auto_options, _check_auto, _choose, _request, _terms
from .model import LocalModel, _HINT_WINDOWS, _METAL_FIELDS, _READ_POLICIES, _metal_options


def _json(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()


def _chat(messages, qwen):
    if not isinstance(messages, list) or not 1 <= len(messages) <= 128:
        raise ValueError
    parts = []
    expected = "user"
    for index, row in enumerate(messages):
        if not isinstance(row, dict) or set(row) != {"role", "content"}:
            raise ValueError
        text, role = row["content"], row["role"]
        if not isinstance(text, str) or not text:
            raise ValueError
        if not qwen:
            if len(messages) == 1 and role == "user":
                return text
            raise ValueError
        if "<|" in text or "|>" in text:
            raise ValueError
        if not (index == 0 and role == "system"):
            if role != expected:
                raise ValueError
            expected = "user" if role == "assistant" else "assistant"
        parts.append(f"<|im_start|>{role}\n{text}<|im_end|>\n")
    if expected != "assistant":
        raise ValueError
    return "".join(parts) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _input(data, chat, qwen):
    field = "messages" if chat else "prompt"
    allowed = {field, "model", "stream", "stream_options", "n", "temperature",
               "max_tokens", "max_completion_tokens"}
    if (set(data) - allowed or type(data.get("n", 1)) is not int or data.get("n", 1) != 1
            or type(data.get("temperature", 0)) not in (int, float) or data.get("temperature", 0) != 0
            or "max_tokens" in data and "max_completion_tokens" in data):
        raise ValueError
    limit = data.get("max_completion_tokens", data.get("max_tokens", 64))
    stream = data.get("stream", False)
    options = data.get("stream_options", {})
    if (type(limit) is not int or not 1 <= limit <= 1024 or type(stream) is not bool
            or not isinstance(options, dict) or set(options) - {"include_usage"}
            or type(options.get("include_usage", False)) is not bool or options and not stream):
        raise ValueError
    prompt = _chat(data.get(field), qwen) if chat else data.get(field)
    if not isinstance(prompt, str) or not 0 < len(prompt.encode()) <= 32768:
        raise ValueError
    return prompt, limit, stream, options.get("include_usage", False)


class Runtime(HTTPServer):
    """Call handle_request on the same thread that owns the model and lease."""

    allow_reuse_address = False
    request_queue_size = 4
    timeout = 1

    def __init__(self, port, model, key, *, name="ramo", qwen=False, plan=None, lease=None,
                 expert_cache=False):
        if not isinstance(key, str) or not re.fullmatch(r"[!-~]{16,256}", key):
            raise ValueError("Set RAMO_API_KEY to a private 16 to 256 character ASCII token.")
        if not re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", name):
            raise ValueError("Use a short public model alias without paths.")
        self.model, self.name, self.qwen, self.plan, self.lease = model, name, qwen, plan, lease
        self.expert_cache = expert_cache
        self.authorization = b"Bearer " + key.encode()
        self.created = int(time.time())
        self.failed = False
        self.requests_served = self.tokens = 0
        super().__init__(("127.0.0.1", port), _Handler)

    def check(self):
        if self.lease is not None:
            self.lease.status()

    def handle_error(self, request, client_address):
        # A dropped socket can fail while sending headers or a JSON reply.
        # Unexpected faults stop the runtime without dumping request details.
        import sys
        if not isinstance(sys.exc_info()[1], OSError):
            self.failed = True

    def run(self):
        while not self.failed:
            self.check()
            self.handle_request()
        raise RamoError("Generation stopped. Check local resources and any active grant before restarting.")


class _Handler(BaseHTTPRequestHandler):
    # A connection serves exactly one request. The model owner never changes.
    timeout = 10
    server_version = "Ramo"
    sys_version = ""

    def log_message(self, *args):
        pass

    def _headers(self, status, size=None):
        self.send_response(status)
        self.send_header("Content-Type", "application/json" if size is not None else "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        if size is not None:
            self.send_header("Content-Length", str(size))
        self.end_headers()

    def _json(self, value, status=200):
        body = _json(value)
        self._headers(status, len(body))
        self.wfile.write(body)

    def send_error(self, code, message=None, explain=None):
        # Never echo an HTTP request line, personal path or native backend error.
        self._error(code, "Invalid HTTP request.")

    def _error(self, status, message):
        kind = {401: "authentication_error", 503: "server_error"}.get(status, "invalid_request_error")
        self._json(dict(error=dict(message=message, type=kind, param=None, code=None)), status)

    def _authorized(self):
        port = self.server.server_port
        if (self.headers.get_all("Host") not in ([f"127.0.0.1:{port}"], [f"localhost:{port}"])
                or "Origin" in self.headers or "Transfer-Encoding" in self.headers):
            self._error(403, "Use a native loopback client.")
            return False
        auth = self.headers.get_all("Authorization", [])
        if len(auth) != 1 or not hmac.compare_digest(auth[0].encode(), self.server.authorization):
            self._error(401, "A local bearer token is required.")
            return False
        try:
            self.server.check()
        except RamoError:
            self.server.failed = True
            self._error(503, "The grant ended.")
            return False
        return True

    def do_GET(self):
        if not self._authorized():
            return
        s = self.server
        if self.path == "/v1/models":
            self._json(dict(object="list", data=[dict(id=s.name, object="model", created=s.created, owned_by="ramo")]))
        elif self.path == "/v1/cluster":
            report = dict(model=s.name, requests=s.requests_served, completion_tokens=s.tokens,
                          remote_layers=s.plan.layers if s.plan else 0,
                          placement=asdict(s.plan) if s.plan else None)
            if s.expert_cache:
                try:
                    report["expert_cache"] = s.model.expert_cache_stats()
                except RamoError:
                    s.failed = True
                    self._error(503, "Expert cache statistics unavailable.")
                    return
            self._json(report)
        elif self.path == "/health":
            self._json(dict(status="ready"))
        else:
            self._error(404, "Unknown endpoint.")

    def do_POST(self):
        if not self._authorized():
            return
        chat = self.path == "/v1/chat/completions"
        if not chat and self.path != "/v1/completions":
            return self._error(404, "Unknown endpoint.")
        lengths = self.headers.get_all("Content-Length", [])
        size = int(lengths[0]) if len(lengths) == 1 and re.fullmatch(r"[0-9]{1,6}", lengths[0]) else 0
        if not 1 <= size <= 131072 or self.headers.get_content_type() != "application/json":
            self._error(400, "Send up to 128 KiB of JSON with Content-Length.")
            # Windows can reset a connection closed with unread input and
            # discard the response. Give an authenticated local sender a
            # bounded interval to finish, without parsing the rejected body.
            self.wfile.flush()
            deadline = time.monotonic() + 0.25
            while size and (remaining := deadline - time.monotonic()) > 0:
                try:
                    self.connection.settimeout(remaining)
                    chunk = self.rfile.read1(min(size, 16384))
                except OSError:
                    break
                if not chunk:
                    break
                size -= len(chunk)
            return
        try:
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError
            data = json.loads(body.decode())
            if not isinstance(data, dict):
                raise ValueError
            if data.get("model") != self.server.name:
                return self._error(404, "Select the loaded model from /v1/models.")
            prompt, limit, stream, usage = _input(data, chat, self.server.qwen)
        except (ValueError, RecursionError):
            return self._error(400, "Use plain text, one greedy completion and supported parameters.")
        self._complete(chat, prompt, limit, stream, usage)

    def _complete(self, chat, prompt, limit, stream, include_usage):
        s = self.server
        base = dict(id=("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex,
                    object=("chat.completion.chunk" if stream else "chat.completion") if chat else "text_completion",
                    created=int(time.time()), model=s.name)
        started = disconnected = False

        def event(value):
            nonlocal disconnected
            if disconnected:
                return
            try:
                self.wfile.write(b"data: " + (_json(value) if value is not None else b"[DONE]") + b"\n\n")
            except OSError:
                # Drain the bounded generation to keep the private worker in sync.
                disconnected = True

        def delta(text, finish=None):
            begin()
            part = dict(delta=dict(content=text) if text else {}) if chat else dict(text=text)
            event(dict(base, choices=[dict(index=0, finish_reason=finish, **part)],
                       **({"usage": None} if include_usage else {})))

        def begin():
            nonlocal started, disconnected
            if not started:
                try:
                    self._headers(200)
                except OSError:
                    disconnected = True
                started = True
                if chat:
                    event(dict(base, choices=[dict(index=0, finish_reason=None, delta=dict(role="assistant"))]))

        try:
            result = s.model.generate(prompt, max_tokens=limit, on_text=delta if stream else None)
        except ValueError:
            return self._error(400, "The input and output must fit the configured context.")
        except RamoError:
            s.failed = True
            if started:
                event(dict(error=dict(message="Generation interrupted.", type="server_error")))
                return
            return self._error(503, "Generation interrupted.")
        count = len(result.token_ids)
        finish = "length" if count == limit else "stop"
        usage = dict(prompt_tokens=result.prompt_tokens, completion_tokens=count, total_tokens=result.prompt_tokens + count)
        s.requests_served += 1
        s.tokens += count
        if stream:
            begin()
            delta("", finish)
            if include_usage:
                event(dict(base, choices=[], usage=usage))
            event(None)
        else:
            part = dict(message=dict(role="assistant", content=result.text)) if chat else dict(text=result.text)
            self._json(dict(base, choices=[dict(index=0, finish_reason=finish, **part)], usage=usage))


def configure_streaming(parser):
    parser.add_argument("--stream-experts", action="store_true", help="Stream Qwen3 MoE expert banks from disk")
    parser.add_argument("--resident-layers", type=int, metavar="N",
                        help="Keep the first N streamed expert banks in memory (1 to 255, default half rounded up)")
    parser.add_argument("--expert-cache-mib", type=int, default=0, metavar="MIB",
                        help="Local MLX streaming cache, 32 to 65536 MiB (default 0, off). "
                             "Requires --stream-experts and excludes --resident-layers and peer delegation.")
    parser.add_argument("--async-experts", action="store_true",
                        help="Overlap expert loading and computation with a positive --expert-cache-mib budget")
    parser.add_argument("--adaptive-cache", action="store_true",
                        help="Adjust local MLX memory between prompts, up to --expert-cache-mib")
    metal = parser.add_mutually_exclusive_group()
    metal.add_argument("--experimental-metal", action="store_true",
                       help="Enable experimental Metal decoding for local cached MLX at startup")
    metal.add_argument("--adaptive-metal", action="store_true",
                       help="Choose Metal decoding automatically for local cached MLX with bounded token verification")
    parser.add_argument("--mapped-layers", type=int, default=0, metavar="N",
                        help="Map 1–47 local Qwen3 MoE layers, reserving 324 MiB each plus 32 MiB for streaming")
    parser.add_argument("--native-metal", action="store_true",
                        help="Enable native Metal execution locally, optionally with --mapped-layers")
    reads = parser.add_argument_group("Expert reads with --native-metal and --async-experts")
    reads.add_argument("--readers", type=int, default=1, choices=(1, 2, 4),
                       help="Maximum concurrent reads of missing expert data (default 1)")
    reads.add_argument("--read-policy", default="rows", choices=_READ_POLICIES,
                       help="Divide work by row (default), by projection or adaptively with 2 or 4 readers")
    reads.add_argument("--hint-window", type=int, default=0, choices=_HINT_WINDOWS,
                       help="Skip read hints for experts among the last N rows loaded. "
                            "Always copy requested weights (default 0, no suppression).")
    reads.add_argument("--split-min", type=int, default=1, choices=range(1, 9),
                       help="Minimum misses to dispatch cached experts separately (default 1, 8 disables splitting)")
    reads.add_argument("--cost-aware", action="store_true",
                       help="Consider measured row loading time when retaining experts")
    parser.add_argument("--reserve-round", action="store_true",
                        help="Reserve expert cache space for one decode pass")
    parser.add_argument("--dynamic-reserve", action="store_true",
                        help="Reserve a decode pass only when repeated evictions are detected")
    parser.add_argument("--direct-groups", type=int, default=0, choices=range(9),
                        help="Directly map this many eight-row groups per streamed layer from --packed-experts")
    parser.add_argument("--prefill-guard", action="store_true",
                        help="Limit eviction of reusable experts during prompt processing")
    parser.add_argument("--packed-experts", metavar="PATH",
                        help="Use a trusted local .ramopack file for streamed experts")
    parser.add_argument("--mixed-experts", metavar="PATH",
                        help="Use a trusted local mixed-precision sidecar (changes weights, minimum cache 324 MiB)")


def local_cache_options(args, *, sharing):
    """Keep local streaming independent from the peer storage cache."""
    size = args.expert_cache_mib
    adaptive = getattr(args, "adaptive_cache", False)
    modes = _metal_options(size, async_experts=args.async_experts,
                           **{k: getattr(args, k) for k in _METAL_FIELDS if hasattr(args, k)})
    if size == 0:
        if adaptive:
            raise ValueError("--adaptive-cache requires a positive --expert-cache-mib budget.")
        if args.async_experts:
            raise ValueError("--async-experts requires a positive --expert-cache-mib budget.")
        return {}
    if not 32 <= size <= 65536:
        raise ValueError("Choose --expert-cache-mib 0 to disable the cache or 32 to 65536 MiB.")
    if args.backend != "mlx" or not args.gpu or not args.stream_experts:
        raise ValueError("--expert-cache-mib requires --backend mlx, --gpu and --stream-experts.")
    if sharing or args.resident_layers is not None:
        raise ValueError("--expert-cache-mib excludes --resident-layers and peer delegation.")
    options = dict(expert_cache_mib=size, async_experts=args.async_experts)
    if adaptive:
        options["adaptive_cache"] = True
    options.update(modes)
    return options


def configure(parser):
    parser.add_argument("--model", required=True, help="Trusted local checkpoint, never accepted over HTTP")
    parser.add_argument("--name", default="ramo", help="Public model alias (default ramo)")
    parser.add_argument("--backend", required=True, choices=("mlx", "llama"))
    parser.add_argument("--port", type=int, default=8080, help="Loopback port (default 8080)")
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--timeout", type=int, default=240, help="Per model operation, in seconds")
    parser.add_argument("--cpu", required=True, action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--gpu-layers", type=int, default=0, help="GGUF GPU layer count")
    parser.add_argument("--threads", type=int)
    configure_streaming(parser)
    _auto_options(parser)
    parser.add_argument("--link", help="A single trusted interface for automatic placement")
    parser.add_argument("--share-weights", action="store_true")
    parser.add_argument("--share-activations", action="store_true",
                        help="Allow the selected provider to see hidden states for every API request")
    parser.add_argument("--unlimited", action="store_true", help="Request a trusted grant without a time limit")
    parser.set_defaults(layer=0)


def serve(args):
    cache = local_cache_options(args, sharing=args.auto_stage is not None)
    _check_auto(args)
    if args.auto_stage:
        if not (args.link and args.share_weights and args.share_activations and args.backend == "mlx"
                and args.stream_experts and args.context <= 4096):
            raise ValueError("Use MLX, streamed experts, a link, both sharing flags and a context up to 4096.")
    elif args.share_weights or args.share_activations or args.link or args.unlimited or args.persistent or args.agent:
        raise ValueError("Peer options require --auto-stage.")
    if not 1024 <= args.port <= 65535:
        raise ValueError("Choose a port from 1024 to 65535.")
    # Keep the bearer credential out of both subprocess environments.
    key = os.environ.pop("RAMO_API_KEY", "")
    model = LocalModel(args.backend, args.model, cpu=args.cpu, gpu=args.gpu, gpu_layers=args.gpu_layers,
                       threads=args.threads, context=args.context, timeout=args.timeout,
                       stream=args.stream_experts, resident_layers=args.resident_layers, **cache)
    try:
        with ExitStack() as stack:
            server = stack.enter_context(Runtime(args.port, model, key, name=args.name, expert_cache=bool(cache)))
            if args.backend == "mlx":
                try:
                    config = json.loads((Path(args.model).expanduser() / "config.json").read_text(encoding="utf-8"))
                    if not isinstance(config, dict):
                        raise ValueError
                except (ValueError, RecursionError):
                    raise ValueError("Check the MLX model configuration.") from None
                server.qwen = config.get("model_type") in ("qwen3", "qwen3_moe")
                if (args.auto_stage or cache) and config.get("model_type") != "qwen3_moe":
                    raise ValueError("Select the supported Qwen3 MoE checkpoint.")
            stack.enter_context(model)
            if args.auto_stage:
                client = stack.enter_context(Client(args.agent, persistent=args.persistent, reconnect=args.persistent))
                terms = replace(_terms(args.auto_stage), unlimited=args.unlimited)
                print(f"Requesting {terms.mib} MiB. This peer can see weights and sensitive hidden states "
                      "from every request to this runtime.", flush=True)
                lease = _request(client, args.link, terms, adaptive=True)
                stack.callback(lease.close)
                plan = server.plan = _choose(args, lease)
                if plan.remote:
                    stack.enter_context(model.remote_stage(lease, layer=plan.layer, layers=plan.layers,
                                                          share_weights=True, share_activations=True))
                    server.lease = lease
                else:
                    lease.close()
                    if not client.budget["maximumMiB"]:
                        raise RamoError("No safe local memory headroom. Retry after freeing memory.")
            print(f"Ramo ready at http://127.0.0.1:{args.port}/v1 with model {args.name}. "
                  "Press Ctrl+C to stop.", flush=True)
            server.run()
    except KeyboardInterrupt:
        return 0
    except OSError:
        raise RamoError("Could not start the runtime. Check the local port, checkpoint and worker.") from None
    return 0
