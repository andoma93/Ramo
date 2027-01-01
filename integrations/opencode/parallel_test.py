"""Offline checks for parallel OpenCode child sessions."""

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import threading
import unittest
from unittest.mock import patch

import parallel


PROFILE = json.loads(Path(__file__).with_name("opencode.json").read_text(encoding="utf-8"))


def reply(sid, text="Done"):
    info = dict(parallel.MODEL, id="msg_1234", role="assistant", sessionID=sid, finish="stop",
                agent=parallel.AGENT, tokens={"input": 10, "output": 1})
    part = dict(sessionID=sid, messageID=info["id"])
    return dict(info=info, parts=[dict(part, type="step-start"), dict(part, type="text", text=text),
                                  dict(part, type="step-finish")])


class ParallelTests(unittest.TestCase):
    def test_isolated_server_environment_and_cleanup(self):
        output = io.StringIO()
        with patch.dict(os.environ, {"OPENCODE_SERVER_USERNAME": "other", "OPENCODE_SERVER_PASSWORD": "stale"}), \
                patch.object(parallel.shutil, "which", return_value="/bin/opencode"), \
                patch.object(parallel.subprocess, "Popen") as launch, \
                patch.object(parallel, "run", return_value={"results": []}) as run, \
                contextlib.redirect_stdout(output):
            server = launch.return_value
            server.poll.return_value = None
            server.stdout = io.BytesIO(b"opencode server listening on http://127.0.0.1:4141\n")
            parallel.main(["--isolated", "--ramo-port", "19428", "--max-tokens", "24", "One", "Two"])
        cmd, = launch.call_args.args
        self.assertEqual(cmd[1:], ["serve", "--pure", "--hostname", "127.0.0.1", "--port", "0"])
        kwargs = launch.call_args.kwargs
        env = kwargs["env"]
        self.assertEqual(env["HOME"], kwargs["cwd"])
        self.assertEqual(env["TMPDIR"], env["HOME"])
        self.assertFalse(Path(env["HOME"]).exists())
        self.assertEqual(env["PATH"], "/usr/bin:/bin")
        for key in ("config", "cache", "data", "state"):
            self.assertEqual(Path(env[f"XDG_{key.upper()}_HOME"]).parent, Path(env["HOME"]))
        self.assertEqual(env["HTTP_PROXY"], "http://127.0.0.1:1")
        self.assertEqual(env["HTTPS_PROXY"], env["HTTP_PROXY"])
        self.assertEqual(env["NO_PROXY"], "127.0.0.1")
        self.assertEqual(env["OPENCODE_DISABLE_MODELS_FETCH"], "1")
        self.assertEqual(env["OPENCODE_DISABLE_PROJECT_CONFIG"], "1")
        self.assertNotIn("OPENCODE_SERVER_USERNAME", env)
        password = env["OPENCODE_SERVER_PASSWORD"]
        self.assertNotEqual(password, "stale")
        self.assertNotIn(password, " ".join(cmd))
        self.assertNotIn(password, output.getvalue())
        run.assert_called_once_with(4141, ["One", "Two"], password=password,
                                    mixed_q4=False, q4=False, qwen_coder=False, qwen35=False)
        config = json.loads(env["OPENCODE_CONFIG_CONTENT"])
        self.assertEqual(parallel.check_profile(config), 24)
        self.assertEqual(config["provider"]["ramo"]["options"]["baseURL"], "http://127.0.0.1:19428/v1")
        server.terminate.assert_called_once()
        server.wait.assert_called_once()

    def test_routed_q4_requires_matching_opt_in_and_receipt(self):
        with patch.object(parallel.shutil, "which", return_value="/bin/opencode"), \
                patch.object(parallel.subprocess, "Popen") as launch:
            server = launch.return_value
            server.poll.return_value = None
            server.stdout = io.BytesIO(b"opencode server listening on http://127.0.0.1:4141\n")
            with parallel.isolated(mixed_q4=True, max_tokens=8):
                config = json.loads(launch.call_args.kwargs["env"]["OPENCODE_CONFIG_CONTENT"])
        self.assertEqual(parallel.check_profile(config, mixed_q4=True), 8)
        with self.assertRaises(ValueError):
            parallel.check_profile(config)
        with self.assertRaises(ValueError):
            parallel.check_profile(PROFILE, mixed_q4=True)
        doc = reply("ses_a")
        with self.assertRaises(ValueError):
            parallel.answer(doc, "ses_a", 8, mixed_q4=True)
        doc["info"].update(parallel.MIXED_MODEL)
        self.assertEqual(parallel.answer(doc, "ses_a", 8, mixed_q4=True)["text"], "Done")
        with self.assertRaises(ValueError):
            parallel.answer(doc, "ses_a", 8)

    def test_long_profile_limits_and_receipts(self):
        for profile, expected, other in [
                ({"q4": True}, parallel.Q4_MODEL, parallel.QWEN_CODER_MODEL),
                ({"qwen_coder": True}, parallel.QWEN_CODER_MODEL, parallel.Q4_MODEL),
                ({"qwen35": True}, parallel.QWEN35_MODEL, parallel.QWEN_CODER_MODEL)]:
            for cap in (None, 1, 128, 256, 512):
                with self.subTest(profile=profile, cap=cap), patch.object(parallel.shutil, "which", return_value="/bin/opencode"), \
                        patch.object(parallel.subprocess, "Popen") as launch, \
                        patch.object(parallel, "server_port", return_value=4141):
                    with parallel.isolated(max_tokens=cap, **profile):
                        config = json.loads(launch.call_args.kwargs["env"]["OPENCODE_CONFIG_CONTENT"])
                    context, budget = (1024, 448) if profile.get("q4") else (2048, 1536)
                    limit = cap or 128
                    self.assertEqual(parallel.check_profile(config, **profile), limit)
                    self.assertEqual(config["agent"]["ramo-worker"]["prompt"], "Complete the task in full.")
                    provider = config["provider"]["ramo"]
                    self.assertEqual(provider["options"]["timeout"], 1_800_000)
                    self.assertEqual(provider["options"]["chunkTimeout"], 1_800_000)
                    worker = provider["models"][expected["modelID"]]
                    self.assertEqual(worker["limit"], {"context": context, "output": limit})
                    self.assertEqual(provider["models"]["deepseek-v2-lite-chat-bf16"]["limit"]["output"], 64)
                    with self.assertRaises(ValueError):
                        parallel.check_profile(config, mixed_q4=True)
                    with self.assertRaises(ValueError):
                        parallel.check_profile(config)
                    doc = reply("ses_a")
                    doc["info"].update(expected, finish="length", tokens=dict(input=budget, output=limit))
                    parent = dict(id="ses_parent", permission=parallel.DENY)
                    child = dict(parent, id="ses_a", parentID=parent["id"])
                    with patch.object(parallel, "request", side_effect=[config, parent, child, doc]) as req:
                        result = parallel.run(4141, ["One"], **profile)
                    self.assertEqual(req.call_args.args[2]["model"], expected)
                    self.assertEqual(result["results"][0]["completion_tokens"], limit)
                    for bad in [dict(tokens=dict(input=budget, output=limit + 1)), dict(tokens=dict(input=budget + 1, output=1)),
                                parallel.MODEL, parallel.MIXED_MODEL, other]:
                        with self.assertRaises(ValueError):
                            parallel.answer(dict(doc, info=dict(doc["info"], **bad)), "ses_a", limit, **profile)
                    for change in [dict(context=512), dict(output=513), dict(output=True)]:
                        worker["limit"] = dict({"context": context, "output": limit}, **change)
                        with self.assertRaises(ValueError):
                            parallel.check_profile(config, **profile)

    def test_shared_model_aliases_pin_checkpoint_and_budget(self):
        for profile, model in [({"qwen_coder": True}, parallel.QWEN_CODER_MODEL),
                               ({"qwen35": True}, parallel.QWEN35_MODEL)]:
            with patch.object(parallel.shutil, "which", return_value="/bin/opencode"), \
                    patch.object(parallel.subprocess, "Popen") as launch, \
                    patch.object(parallel, "server_port", return_value=4141):
                with parallel.isolated(shared=True, max_tokens=512, **profile):
                    config = json.loads(launch.call_args.kwargs["env"]["OPENCODE_CONFIG_CONTENT"])
            for cap in (128, 256, 512):
                alias = parallel.shared_model(model, cap)
                selected = dict(profile, shared_cap=cap)
                self.assertEqual(parallel.check_profile(config, **selected), cap)
                entry = config["provider"]["ramo"]["models"][alias["modelID"]]
                self.assertEqual(entry["id"], model["modelID"])
                for key, value in [("id", "other"), ("tool_call", True), ("limit", {"context": 2048, "output": 1})]:
                    with patch.dict(entry, {key: value}), self.assertRaises(ValueError):
                        parallel.check_profile(config, **selected)
                doc = reply("ses_a")
                doc["info"].update(model)
                with self.assertRaises(ValueError):
                    parallel.answer(doc, "ses_a", cap, **selected)
                doc["info"].update(alias)
                parent = dict(id="ses_parent", permission=parallel.DENY)
                child = dict(parent, id="ses_a", parentID=parent["id"])
                with patch.object(parallel, "request", side_effect=[config, parent, child, doc]) as request:
                    parallel.run(1, ["A"], **selected)
                self.assertEqual(request.call_args.args[2]["model"], alias)
            with self.assertRaises(ValueError):
                parallel.shared_model(model, 64)
        with self.assertRaises(ValueError):
            parallel.shared_model(parallel.Q4_MODEL, 128)

    def test_qwen_coder_primary_is_opt_in_and_text_only(self):
        self.assertEqual(parallel.QWEN_CODER_MODEL["modelID"], "worker-qwen2.5-coder-7b-instruct-q4-k-m")
        model = parallel.QWEN_CODER_MODEL["modelID"]
        primary = PROFILE["agent"]["ramo-coder"]
        self.assertEqual(primary["model"], "ramo/" + model)
        self.assertEqual(primary["mode"], "primary")
        self.assertEqual(primary["prompt"], "Complete the task in full.")
        self.assertEqual(primary["permission"], {"*": "deny"})
        self.assertEqual(primary["tools"], {"*": False})
        entry = PROFILE["provider"]["ramo"]["models"][model]
        self.assertIs(entry["tool_call"], False)
        self.assertIs(entry["reasoning"], False)
        self.assertEqual(entry["limit"], {"context": 2048, "output": 512})
        self.assertEqual(PROFILE["default_agent"], "ramo")
        self.assertEqual(PROFILE["model"], "ramo/deepseek-v2-lite-chat-bf16")
        self.assertEqual(parallel.check_profile(PROFILE), 64)
        with self.assertRaises(ValueError):
            parallel.check_profile(PROFILE, qwen_coder=True)

    def test_qwen35_profile(self):
        agent = PROFILE["agent"]["ramo-qwen35"]
        model = parallel.QWEN35_MODEL["modelID"]
        self.assertEqual(agent["model"], "ramo/" + model)
        self.assertEqual(agent["permission"], {"*": "deny"})
        self.assertEqual(agent["tools"], {"*": False})
        self.assertEqual(agent["prompt"], parallel.Q4_INSTRUCTION)
        entry = PROFILE["provider"]["ramo"]["models"][model]
        self.assertEqual(entry["limit"], {"context": 2048, "output": 512})
        self.assertFalse(entry["reasoning"] or entry["tool_call"])

    def test_qwen_coder_isolated_cli(self):
        for flag, extra, limit in [("--qwen35", [], 512), ("--qwen35", ["--max-tokens", "200"], 200),
                                   ("--qwen-coder", [], 512), ("--qwen-coder", ["--max-tokens", "200"], 200)]:
            qwen35 = flag == "--qwen35"
            with self.subTest(flag=flag, limit=limit), \
                    patch.object(parallel.shutil, "which", return_value="/bin/opencode"), \
                    patch.object(parallel.subprocess, "Popen") as launch, \
                    patch.object(parallel, "server_port", return_value=4141), \
                    patch.object(parallel, "run", return_value={"results": []}) as run, \
                    contextlib.redirect_stdout(io.StringIO()):
                parallel.main(["--isolated", flag, *extra, "One", "Two"])
                env = launch.call_args.kwargs["env"]
                profile = json.loads(env["OPENCODE_CONFIG_CONTENT"])
                self.assertEqual(parallel.check_profile(profile, qwen_coder=not qwen35, qwen35=qwen35), limit)
                with self.assertRaises(ValueError):
                    parallel.check_profile(profile, qwen_coder=qwen35, qwen35=not qwen35)
                if qwen35:
                    entry = profile["provider"]["ramo"]["models"]["worker-qwen3.5-9b-q4-k-m"]
                    self.assertIn("Qwen3.5 9B", entry["name"])
                    self.assertFalse(entry["reasoning"])
                self.assertEqual(profile["provider"]["ramo"]["options"]["baseURL"], "http://127.0.0.1:19427/v1")
                run.assert_called_once_with(4141, ["One", "Two"], password=env["OPENCODE_SERVER_PASSWORD"],
                                            mixed_q4=False, q4=False, qwen_coder=not qwen35, qwen35=qwen35)

    def test_long_workloads_and_mismatched_profiles(self):
        tasks = json.loads(Path(__file__).with_name("long_workloads.json").read_text(encoding="utf-8"))
        self.assertEqual(set(tasks), {"128", "256", "512"})
        for prompts in tasks.values():
            parallel.validate(prompts)
            self.assertEqual(len(prompts), 4)
            self.assertEqual(len(set(prompts)), 4)
        with patch.object(parallel, "request") as req:
            with self.assertRaises(ValueError):
                parallel.run(4141, tasks["128"], mixed_q4=True, q4=True)
            with self.assertRaises(ValueError):
                parallel.run(4141, tasks["128"], qwen_coder=True, q4=True)
            with self.assertRaises(ValueError):
                parallel.run(4141, tasks["128"], qwen_coder=True, mixed_q4=True)
            with self.assertRaises(ValueError):
                parallel.run(4141, tasks["128"], qwen_coder=True, qwen35=True)
            req.assert_not_called()
        with patch.object(parallel, "request", return_value=PROFILE) as req:
            with self.assertRaises(ValueError):
                parallel.run(4141, tasks["128"], q4=True)
            req.assert_called_once_with(4141, "/config")

    def test_cleanup_on_launch_error_timeout_or_interrupt(self):
        for error in (ValueError, KeyboardInterrupt, TimeoutError):
            with patch.object(parallel.shutil, "which", return_value="/bin/opencode"), \
                    patch.object(parallel.subprocess, "Popen") as launch, \
                    patch.object(parallel, "server_port", return_value=4141) as startup:
                server = launch.return_value
                server.poll.return_value = None
                server.wait.side_effect = [subprocess.TimeoutExpired("serve", 5), 1]
                if error is ValueError:
                    startup.side_effect = error
                with self.assertRaises(error):
                    with parallel.isolated():
                        raise error()
                server.terminate.assert_called_once()
                server.kill.assert_called_once()
                self.assertFalse(Path(launch.call_args.kwargs["cwd"]).exists())

    def test_isolated_options_and_default_port(self):
        with patch.object(parallel.subprocess, "Popen") as launch, contextlib.redirect_stderr(io.StringIO()):
            for args in [["--qwen35"], ["--isolated", "--qwen35", "--qwen-coder"],
                         ["--isolated", "--qwen35", "--max-tokens", "513"], ["--qwen-coder"],
                         ["--mixed-q4"], ["--q4"], ["--isolated", "--q4", "--mixed-q4"],
                         ["--isolated", "--qwen-coder", "--mixed-q4"], ["--isolated", "--qwen-coder", "--q4"],
                         ["--isolated", "--qwen-coder", "--max-tokens", "0"],
                         ["--isolated", "--qwen-coder", "--max-tokens", "513"],
                         ["--isolated", "--q4", "--max-tokens", "0"], ["--isolated", "--q4", "--max-tokens", "513"],
                         ["--isolated", "--mixed-q4", "--max-tokens", "65"], ["--isolated", "--max-tokens", "65"],
                         ["--isolated", "--port", "4096"], ["--ramo-port", "19427"],
                         ["--isolated", "--ramo-port", "0"], ["--isolated", "--ramo-port", "65536"]]:
                with self.assertRaises(SystemExit):
                    parallel.main(args + ["One"])
            launch.assert_not_called()
        with patch.object(parallel, "run", return_value={}) as run, contextlib.redirect_stdout(io.StringIO()):
            parallel.main(["One"])
            run.assert_called_once_with(4096, ["One"])

    def test_concurrent_children_and_ordered_answers(self):
        barrier = threading.Barrier(3)
        created = []

        def fake(port, path, body=None):
            self.assertEqual(port, 4100)
            if path == "/config":
                return PROFILE
            if path == "/session":
                self.assertEqual(body["permission"], parallel.DENY)
                self.assertEqual(body.get("parentID"), "ses_0" if created else None)
                created.append(dict(body, id=f"ses_{len(created)}"))
                return created[-1]
            self.assertEqual(body["agent"], parallel.AGENT)
            self.assertEqual(body["model"], parallel.MODEL)
            self.assertEqual(body["tools"], {"*": False})
            sid = path.split("/")[2]
            self.assertEqual(path, f"/session/{sid}/message")
            self.assertEqual(body["parts"], [{"type": "text", "text": f"Task {sid[-1]}"}])
            barrier.wait(timeout=3)
            return reply(sid, f" {sid}\n")

        with patch.object(parallel, "request", side_effect=fake):
            result = parallel.run(4100, ["Task 1", "Task 2", "Task 3"])
        self.assertEqual(result["parent_id"], "ses_0")
        for i, row in enumerate(result["results"], 1):
            self.assertEqual(row["session_id"], f"ses_{i}")
            self.assertEqual(row["text"], f" ses_{i}\n")
            self.assertEqual((row["prompt_tokens"], row["completion_tokens"]), (10, 1))
            self.assertTrue(0 <= row["elapsed_ms"] <= result["elapsed_ms"])

    def test_invalid_input_never_connects(self):
        for port, tasks in [(0, ["A"]), (65536, ["A"]), (1, []), (1, ["A"] * 9),
                            (1, ["  "]), (1, ["é" * 2049])]:
            with patch.object(parallel, "request") as req:
                with self.assertRaises(ValueError):
                    parallel.run(port, tasks)
                req.assert_not_called()

    def test_refuse_unexpected_profile_before_creating_sessions(self):
        for key, value in [("mode", "primary"), ("permission", {"*": "allow"}),
                           ("tools", {"*": False, "read": True}), ("disable", True),
                           ("model", "other/model"), ("prompt", "Custom"), ("baseURL", "http://127.0.0.1:99999/v1"), ("baseURL", "http://127.0.0.1.example.org/v1")]:
            profile = copy.deepcopy(PROFILE)
            if key == "baseURL":
                profile["provider"]["ramo"]["options"][key] = value
            else:
                profile["agent"][parallel.AGENT][key] = value
            with patch.object(parallel, "request", return_value=profile) as req:
                with self.assertRaises(ValueError):
                    parallel.run(4096, ["Task"])
                req.assert_called_once_with(4096, "/config")

    def test_mismatched_parent_permissions_and_duplicate_sessions(self):
        parent = dict(id="ses_parent", permission=parallel.DENY)
        child = dict(parent, id="ses_child", parentID=parent["id"])
        for bad in [dict(child, parentID=None), dict(child, id="ses_bad/path"), dict(child, permission=[]), child]:
            with patch.object(parallel, "request", side_effect=[PROFILE, parent, child, bad]) as req:
                with self.assertRaises(ValueError):
                    parallel.run(4096, ["Task", "Another"])
                self.assertFalse(any("message" in call.args[1] for call in req.call_args_list))

    def test_errors_fallback_tools_and_invalid_usage(self):
        sid = "ses_abc"
        for section, fields in [
                ("info", dict(error={})), ("info", dict(agent="build")), ("info", dict(modelID="other")),
                ("info", dict(providerID="other")), ("info", dict(finish="tool-calls")),
                ("info", dict(sessionID="ses_wrong")), ("info", dict(tokens=dict(input=3, output=25))),
                ("info", dict(tokens=dict(input=True, output=1))), ("part", dict(sessionID="ses_other")),
                ("part", dict(messageID="msg_other")), ("part", dict(type="tool")), ("part", dict(text=" "))]:
            doc = reply(sid)
            (doc["info"] if section == "info" else doc["parts"][1]).update(fields)
            with self.assertRaises(ValueError):
                parallel.answer(doc, sid, 24)
        doc = reply(sid)
        doc["info"].update(finish="length", tokens=dict(input=32, output=24))
        self.assertEqual(parallel.answer(doc, sid, 24)["finish"], "length")

    def test_loopback_only_and_no_replay(self):
        for status, data in [(307, b""), (500, b""), (200, b"[]"), (200, b"invalid"),
                             (200, b"x" * (parallel.MAX_REPLY + 1))]:
            with patch.object(parallel.http.client, "HTTPConnection") as ctor, \
                    patch.dict(os.environ, {"OPENCODE_SERVER_PASSWORD": "test-only"}):
                conn = ctor.return_value
                response = conn.getresponse.return_value
                response.status = status
                response.read.return_value = data
                with self.assertRaises(ValueError):
                    parallel.request(4012, "/session", {})
                self.assertEqual(ctor.call_args.args, ("127.0.0.1", 4012))
                self.assertTrue(conn.request.call_args.args[3]["Authorization"].startswith("Basic "))
                conn.request.assert_called_once()
                conn.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
