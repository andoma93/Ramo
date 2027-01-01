"""Run independent text prompts as child sessions on a local OpenCode server.

Use --isolated for a fresh temporary server, or start OpenCode with the
dedicated Ramo profile in an empty directory. Existing servers save sessions
locally. Prompts can reach trusted cluster members.
Each argument is one task. Only pass text you intend to share.
Use --isolated with --qwen-coder for Qwen2.5 Coder or --qwen35 for Qwen3.5 9B.

Examples
  python3 integrations/opencode/parallel.py --isolated "Explain BFS" "Explain DFS"
  python3 integrations/opencode/parallel.py --isolated --q4 --max-tokens 256 "Implement BFS" "Implement DFS"
  python3 integrations/opencode/parallel.py --isolated --qwen-coder "Implement BFS" "Implement DFS"
  python3 integrations/opencode/parallel.py --port 4096 "Explain BFS" "Explain DFS"
"""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
import http.client
import json
import os
from pathlib import Path
import queue
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time


AGENT = "ramo-worker"
MODEL = {"providerID": "ramo", "modelID": "worker-deepseek-v2-lite-chat-bf16"}
MIXED_MODEL = {"providerID": "ramo", "modelID": "worker-deepseek-v2-lite-chat-mixed-q4"}
Q4_MODEL = {"providerID": "ramo", "modelID": "worker-deepseek-v2-lite-chat-q4"}
QWEN_CODER_MODEL = {"providerID": "ramo", "modelID": "worker-qwen2.5-coder-7b-instruct-q4-k-m"}
QWEN35_MODEL = {"providerID": "ramo", "modelID": "worker-qwen3.5-9b-q4-k-m"}
Q4_INSTRUCTION = "Complete the task in full."
CODER_PROMPT_TOKENS = 1536
CODER_CONTEXT = CODER_PROMPT_TOKENS + 512
Q4_TIMEOUT_MS = 1_800_000
DENY = [{"permission": "*", "pattern": "*", "action": "deny"}]
MAX_REPLY = 1 << 20


def worker_model(mixed_q4, q4, qwen_coder=False, qwen35=False):
    if sum(map(bool, (mixed_q4, q4, qwen_coder, qwen35))) > 1:
        raise ValueError("Choose one worker profile.")
    if qwen35:
        return QWEN35_MODEL
    if qwen_coder:
        return QWEN_CODER_MODEL
    if q4:
        return Q4_MODEL
    return MIXED_MODEL if mixed_q4 else MODEL


# OpenCode uses the alias in session receipts, and its id in API requests.
# Keep the real checkpoint and the output ceiling fixed for each alias.
SHARED_CAPS = (128, 256, 512)


def shared_model(model, cap):
    if model not in (QWEN_CODER_MODEL, QWEN35_MODEL) or type(cap) is not int or cap not in SHARED_CAPS:
        raise ValueError("Invalid shared OpenCode model or budget.")
    return dict(model, modelID=f"{model['modelID']}-budget-{cap}")


def shared_entry(entry, model, cap):
    return dict(entry, id=model["modelID"], limit=dict(entry["limit"], output=cap))


def request(port, path, body=None, *, password=None):
    """Talk directly to loopback without proxy discovery, redirects or retries."""
    headers = {"Content-Type": "application/json"}
    user = "opencode"
    if password is None:
        password = os.environ.get("OPENCODE_SERVER_PASSWORD")
        user = os.environ.get("OPENCODE_SERVER_USERNAME") or user
    if password:
        auth = base64.b64encode(f"{user}:{password}".encode()).decode("ascii")
        headers["Authorization"] = "Basic " + auth
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1810)
    try:
        if body is None:
            conn.request("GET", path, headers=headers)
        else:
            conn.request("POST", path, json.dumps(body).encode(), headers)
        res = conn.getresponse()
        if res.status != 200:
            raise ValueError(f"OpenCode returned HTTP {res.status}. Check the server and profile.")
        raw = res.read(MAX_REPLY + 1)
    finally:
        conn.close()
    if len(raw) > MAX_REPLY:
        raise ValueError("Oversized OpenCode response.")
    try:
        doc = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid OpenCode JSON.") from exc
    if not isinstance(doc, dict):
        raise ValueError("Invalid OpenCode response.")
    return doc


def check_profile(config, *, mixed_q4=False, q4=False, qwen_coder=False, qwen35=False, shared_cap=None):
    """Check routing and permissions before submitting any task text."""
    expected = worker_model(mixed_q4, q4, qwen_coder, qwen35)
    coder = qwen_coder or qwen35
    extended = q4 or coder
    instruction = Q4_INSTRUCTION if extended else "Answer briefly."
    try:
        worker = config["agent"][AGENT]
        provider = config["provider"]["ramo"]
        url = provider["options"]["baseURL"]
        model = provider["models"][expected["modelID"]]
        limit = model["limit"]["output"]
        host = re.fullmatch(r"http://127\.0\.0\.1:([0-9]{1,5})/v1", url)
        if (config["enabled_providers"] == ["ramo"] and config["share"] == "disabled"
                and provider["npm"] == "@ai-sdk/openai-compatible"
                and host and 1 <= int(host[1]) <= 65535 and worker["prompt"] == instruction
                and model["tool_call"] is False and type(limit) is int and 1 <= limit <= (512 if extended else 64)
                and model["limit"]["context"] == (CODER_CONTEXT if coder else 1024 if extended else 512)
                and worker["model"] == "ramo/" + expected["modelID"] and worker["mode"] == "subagent"
                and not worker.get("disable") and worker["permission"] == {"*": "deny"}
                and worker["tools"].get("*") is False and len(worker["tools"]) == 1
                and all(config["agent"][key]["disable"] is True for key in ("title", "summary"))):
            if shared_cap is None:
                return limit
            alias = shared_model(expected, shared_cap)
            configured = provider["models"][alias["modelID"]]
            if (limit == 512 and type(configured["limit"]["output"]) is int
                    and configured == shared_entry(model, expected, shared_cap)):
                return shared_cap
    except (TypeError, KeyError, AttributeError):
        pass
    raise ValueError("Use the dedicated Ramo profile with a loopback provider and text-only subagents.")


def session(send, title, parent=None):
    body = {"title": title, "permission": DENY}
    if parent:
        body["parentID"] = parent
    doc = send("/session", body)
    sid = doc.get("id")
    if (not isinstance(sid, str) or not re.fullmatch(r"ses_[a-zA-Z0-9]{1,80}", sid)
            or doc.get("parentID") != parent or doc.get("permission") != DENY):
        raise ValueError("Unexpected session identity or permissions.")
    return sid


def answer(doc, sid, limit, *, mixed_q4=False, q4=False, qwen_coder=False, qwen35=False, shared_cap=None):
    expected = worker_model(mixed_q4, q4, qwen_coder, qwen35)
    if shared_cap is not None:
        expected = shared_model(expected, shared_cap)
        if limit != shared_cap:
            raise ValueError("Unexpected shared model limit.")
    input_limit = CODER_PROMPT_TOKENS if qwen_coder or qwen35 else 448
    try:
        info, parts = doc["info"], doc["parts"]
        tokens = info["tokens"]
        if (info["sessionID"] != sid or info["role"] != "assistant" or info.get("error") is not None
                or info["agent"] != AGENT or any(info[k] != v for k, v in expected.items())
                or not re.fullmatch(r"msg_[a-zA-Z0-9]{1,80}", info["id"])
                or info["finish"] not in ("stop", "length")
                or type(tokens["input"]) is not int or not 1 <= tokens["input"] <= input_limit
                or type(tokens["output"]) is not int or not 1 <= tokens["output"] <= limit
                or not isinstance(parts, list)):
            raise ValueError("OpenCode did not complete the requested Ramo subagent task.")
        text = []
        for part in parts:
            if (part["type"] not in ("step-start", "step-finish", "text")
                    or part["sessionID"] != sid or part["messageID"] != info["id"]):
                raise ValueError("Unexpected tool or message part.")
            if part["type"] == "text":
                text.append(part["text"])
        result = "".join(text)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Incomplete OpenCode answer.") from exc
    if not result.strip():
        raise ValueError("Empty OpenCode answer.")
    return dict(session_id=sid, text=result, prompt_tokens=tokens["input"],
                completion_tokens=tokens["output"], finish=info["finish"])


def validate(prompts):
    if not 1 <= len(prompts) <= 8 or any(not p.strip() or len(p.encode()) > 4096 for p in prompts):
        raise ValueError("Provide 1 to 8 nonempty prompts of up to 4096 UTF-8 bytes each.")


def run(port, prompts, *, password=None, mixed_q4=False, q4=False, qwen_coder=False, qwen35=False,
        shared_cap=None):
    if not 1 <= port <= 65535:
        raise ValueError("Invalid OpenCode server port.")
    validate(prompts)
    profile = dict(mixed_q4=mixed_q4, q4=q4, qwen_coder=qwen_coder, qwen35=qwen35)
    model = worker_model(**profile)
    if shared_cap is not None:
        model = shared_model(model, shared_cap)
        profile["shared_cap"] = shared_cap
    send = partial(request, port, password=password) if password is not None else partial(request, port)
    start = time.monotonic()
    limit = check_profile(send("/config"), **profile)
    parent = session(send, "Ramo parallel tasks")
    children = [session(send, f"Ramo task {i + 1}", parent) for i in range(len(prompts))]
    if len(set([parent] + children)) != 1 + len(prompts):
        raise ValueError("OpenCode returned duplicate sessions.")

    def task(sid, prompt):
        sent = time.monotonic()
        doc = send(f"/session/{sid}/message", {
            "agent": AGENT, "model": model, "tools": {"*": False},
            "parts": [{"type": "text", "text": prompt}],
        })
        result = answer(doc, sid, limit, **profile)
        result["elapsed_ms"] = round((time.monotonic() - sent) * 1000)
        return result

    pool = ThreadPoolExecutor(max_workers=len(prompts))
    try:
        results = list(pool.map(task, children, prompts))
    finally:
        # On interruption let the caller stop the temporary server immediately.
        pool.shutdown(wait=False, cancel_futures=True)
    return dict(parent_id=parent, elapsed_ms=round((time.monotonic() - start) * 1000), results=results)


def server_port(server):
    """Wait for OpenCode's own loopback announcement without printing server logs."""
    ready = queue.Queue()

    def consume():
        with server.stdout:
            for line in server.stdout:
                match = re.fullmatch(rb"opencode server listening on http://127\.0\.0\.1:([0-9]{1,5})", line.strip())
                if match:
                    ready.put(int(match[1]))
            ready.put(None)

    threading.Thread(target=consume, daemon=True).start()
    try:
        port = ready.get(timeout=20)
    except queue.Empty as exc:
        raise ValueError("Timed out starting the temporary OpenCode server.") from exc
    if not port or port > 65535 or server.poll() is not None:
        raise ValueError("OpenCode did not start a loopback server.")
    return port


@contextmanager
def isolated(ramo_port=19427, *, max_tokens=None, mixed_q4=False, q4=False, qwen_coder=False, qwen35=False,
             shared=False):
    """Start a temporary, authenticated OpenCode server with a private session store."""
    if not 1 <= ramo_port <= 65535:
        raise ValueError("Invalid Ramo server port.")
    model = worker_model(mixed_q4, q4, qwen_coder, qwen35)
    coder = qwen_coder or qwen35
    if shared and (not coder or max_tokens != 512):
        raise ValueError("Shared OpenCode trials require a 512-token Qwen profile.")
    maximum = 512 if q4 or coder else 64
    if max_tokens is not None and (type(max_tokens) is not int or not 1 <= max_tokens <= maximum):
        raise ValueError(f"Choose a reply limit between 1 and {maximum} tokens.")
    executable = shutil.which("opencode")
    if not executable:
        raise ValueError("Install the OpenCode CLI to use --isolated.")
    config = json.loads(Path(__file__).with_name("opencode.json").read_text(encoding="utf-8"))
    check_profile(config)
    provider = config["provider"]["ramo"]
    provider["options"]["baseURL"] = f"http://127.0.0.1:{ramo_port}/v1"
    models = provider["models"]
    entry = models.pop(MODEL["modelID"])
    if q4 or coder:
        if qwen35:
            entry["name"] = "Qwen3.5 9B · Q4_K_M"
        elif qwen_coder:
            entry["name"] = "Qwen2.5 Coder 7B Instruct · Q4_K_M"
        else:
            entry["name"] = "DeepSeek V2 Lite Chat · Q4 experts"
        entry["limit"] = {"context": CODER_CONTEXT if coder else 1024, "output": 128}
        config["agent"][AGENT]["prompt"] = Q4_INSTRUCTION
        # A long reply can remain queued behind another child. No partial
        # answer reaches OpenCode while the worker is generating.
        provider["options"].update(timeout=Q4_TIMEOUT_MS, chunkTimeout=Q4_TIMEOUT_MS)
    elif mixed_q4:
        entry["name"] = "DeepSeek V2 Lite Chat · BF16 or routed Q4"
    if max_tokens is not None:
        entry["limit"]["output"] = max_tokens
    models[model["modelID"]] = entry
    config["agent"][AGENT]["model"] = "ramo/" + model["modelID"]
    profile = dict(mixed_q4=mixed_q4, q4=q4, qwen_coder=qwen_coder, qwen35=qwen35)
    check_profile(config, **profile)
    if shared:
        for cap in SHARED_CAPS:
            alias = shared_model(model, cap)
            models[alias["modelID"]] = shared_entry(entry, model, cap)
            check_profile(config, **profile, shared_cap=cap)
    password = secrets.token_urlsafe(32)
    with tempfile.TemporaryDirectory() as home:
        env = dict(HOME=home, TMPDIR=home, PATH="/usr/bin:/bin", NO_COLOR="1",
                   HTTP_PROXY="http://127.0.0.1:1", HTTPS_PROXY="http://127.0.0.1:1", NO_PROXY="127.0.0.1",
                   OPENCODE_CONFIG_CONTENT=json.dumps(config), OPENCODE_SERVER_PASSWORD=password)
        for key in ("config", "cache", "data", "state"):
            env[f"XDG_{key.upper()}_HOME"] = os.path.join(home, key)
        for key in ("AUTOUPDATE", "MODELS_FETCH", "SHARE", "PROJECT_CONFIG", "LSP_DOWNLOAD",
                    "DEFAULT_PLUGINS", "CLAUDE_CODE", "EXTERNAL_SKILLS"):
            env["OPENCODE_DISABLE_" + key] = "1"
        cmd = [os.path.abspath(executable), "serve", "--pure", "--hostname", "127.0.0.1", "--port", "0"]
        server = subprocess.Popen(cmd, cwd=home, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            yield server_port(server), password
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--port", type=int, default=4096, help="Local OpenCode server port (default 4096).")
    mode.add_argument("--isolated", action="store_true", help="Run OpenCode with temporary settings and sessions.")
    parser.add_argument("--ramo-port", type=int, help="Local Ramo port with --isolated (default 19427).")
    parser.add_argument("--max-tokens", type=int,
                        help="Limit per child with --isolated (1 to 64, or 1 to 512 with --q4 or either Qwen model).")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--mixed-q4", action="store_true",
                           help="Allow verified 4-bit routed experts on the Vulkan peer with --isolated. Answers may change.")
    precision.add_argument("--q4", action="store_true",
                           help="Require 4-bit routed experts on every worker with --isolated. Defaults to 128 reply tokens.")
    precision.add_argument("--qwen-coder", action="store_true",
                           help="Use Qwen2.5 Coder on Ramo with --isolated. Defaults to 512 reply tokens.")
    precision.add_argument("--qwen35", action="store_true",
                           help="Use Qwen3.5 9B on Ramo with --isolated. Defaults to 512 reply tokens.")
    parser.add_argument("prompts", nargs="+", help="One quoted prompt per subagent.")
    args = parser.parse_args(argv)
    try:
        if args.isolated:
            validate(args.prompts)
            port = 19427 if args.ramo_port is None else args.ramo_port
            profile = dict(mixed_q4=args.mixed_q4, q4=args.q4, qwen_coder=args.qwen_coder, qwen35=args.qwen35)
            limit = 512 if (args.qwen_coder or args.qwen35) and args.max_tokens is None else args.max_tokens
            with isolated(port, max_tokens=limit, **profile) as (port, password):
                result = run(port, args.prompts, password=password, **profile)
        else:
            if (args.ramo_port is not None or args.max_tokens is not None or args.mixed_q4
                    or args.q4 or args.qwen_coder or args.qwen35):
                parser.error("--ramo-port, --max-tokens and model options require --isolated.")
            result = run(args.port, args.prompts)
        print(json.dumps(result, indent=2))
    except ValueError as exc:
        parser.error(str(exc))
    except (OSError, http.client.HTTPException):
        parser.error("Cannot reach OpenCode. Check the local server and port.")


if __name__ == "__main__":
    main()
