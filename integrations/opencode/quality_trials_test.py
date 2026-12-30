"""Quality checks with fake Docker replies and an optional isolated reference suite."""

import contextlib
import io
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import quality_runner
import quality_trials as q
from quality_cases import CASES


def receipt(ms, remote, tokens=135):
    rows = [dict(text="code", finish="stop", prompt_tokens=i+14, completion_tokens=tokens)
            for i in range(4)]
    placements = [dict(remote=str(i < remote).lower(), prompt=str(i+14), slots="2",
                       parallel="true", hedge="false", recovered="false") for i in range(4)]
    return dict(elapsed_ms=ms, remote_jobs=remote, local_pair_available=True, results=rows,
                placements=placements)


class QualityTests(unittest.TestCase):
    def test_prompt_styles_are_separate(self):
        self.assertEqual(q.workload(128), q.workload(128, True))
        for cap in (256, 512):
            for base, concise in zip(q.workload(cap), q.workload(cap, True), strict=True):
                self.assertTrue(concise.startswith(base))
                self.assertIn("one short line", concise)
        with self.assertRaisesRegex(ValueError, "one prompt style"):
            q.summarize([{"style": "original"}, {"style": "concise"}])

    def test_prompts_match_cases(self):
        prompts = json.loads(Path(__file__).with_name("quality_workloads.json").read_text())
        self.assertEqual(set(prompts), {str(n) for n in CASES})
        for budget, tasks in CASES.items():
            self.assertEqual(len(prompts[str(budget)]), 4)
            self.assertEqual(len(tasks), 4)
            for prompt, (name, cases) in zip(prompts[str(budget)], tasks.items()):
                self.assertIn("function " + name + "(", prompt)
                self.assertEqual(len(cases), 7)

    @patch.object(q, "check", return_value=("pass", True, 7))
    def test_strict_gate(self, check):
        pairs = [q.score_pair(n, receipt(100, 0, t), receipt(59, 1, t), first)
                 for n, t in [(128, 62), (256, 150), (512, 390)]
                 for first in ("CLUSTER", "LOCAL")]
        summary = q.summarize(pairs)
        self.assertTrue(summary["stable_over_40_percent"])
        self.assertEqual(summary["local"]["solved"], 24)
        self.assertEqual(summary["local"]["solved_per_minute"], 2400)
        self.assertFalse(q.summarize(pairs[:-1])["stable_over_40_percent"])
        extra = q.score_pair(512, receipt(100, 0, 332), receipt(59, 1, 332), "LOCAL", suite=256)
        self.assertEqual(extra["local"]["tasks"][0]["task"], "unite")
        self.assertFalse(q.summarize(pairs[:-1] + [extra])["stable_over_40_percent"])
        for attr in ("comparable", "over_40_percent", "quality_preserved", "full_length", "identical_texts"):
            bad = pairs[:-1] + [dict(pairs[-1], **{attr: False})]
            self.assertFalse(q.summarize(bad)["stable_over_40_percent"])
        self.assertFalse(q.score_pair(256, receipt(100, 0), receipt(60, 2), "LOCAL")["over_40_percent"])
        a, b = receipt(100, 0), receipt(59, 1)
        for other in (receipt(59, 4), receipt(59, 0), dict(b, local_pair_available=False)):
            self.assertFalse(q.score_pair(256, a, other, "LOCAL")["comparable"])
        recovered = receipt(59, 1)
        recovered["placements"][0].update(hedge="true", recovered="true")
        self.assertFalse(q.score_pair(256, a, recovered, "LOCAL")["comparable"])
        for p in recovered["placements"]:
            p.update(slots="1", parallel="false", recovered="false")
        self.assertFalse(q.score_pair(256, a, recovered, "LOCAL")["comparable"])
        with self.assertRaises(ValueError):
            q.score_pair(256, a, dict(b, remote_jobs=2), "LOCAL")
        b["results"][0]["completion_tokens"] -= 10
        self.assertFalse(q.score_pair(256, a, b, "LOCAL")["comparable"])
        b["results"][0]["prompt_tokens"] += 1
        with self.assertRaises(ValueError):
            q.score_pair(256, a, b, "LOCAL")

    @patch.object(q, "check")
    def test_incomplete_or_wrong_answers(self, check):
        a = receipt(1000, 0)
        a["results"][0].update(finish="length", completion_tokens=256)
        a["results"][1]["text"] = "Example\n```python\nprivate\n```"
        check.side_effect = [("pass", True, 7), ("pass", False, 7), ("incorrect", True, 6)]
        score = q.score_group(256, a["results"], 1000)
        self.assertEqual(check.call_count, 3)
        self.assertNotIn("private", json.dumps(score))
        self.assertEqual(score["truncated"], 1)
        self.assertEqual(score["functional"], 2)
        self.assertEqual(score["solved"], 0)
        self.assertEqual(score["solved_per_minute"], 0)

    def test_cli_grades_only_after_all_groups_and_excludes_replies(self):
        calls = []

        def run(*args, **kwargs):
            calls.append("measured")
            self.assertTrue(kwargs["q4"])
            rows = receipt(100, 0)
            for row in rows["results"]:
                row["text"] = "private content"
            return rows

        def check(*args):
            self.assertEqual(calls, ["measured"] * 4)
            self.assertEqual(args[0], "local-image")
            return "pass", True, 7

        def lines(side):
            data = [f"MODE {side} pair=true available=6000"]
            for i in range(4):
                remote = "true" if i == 0 and side == "CLUSTER" else "false"
                data.append(f"PLACEMENT prompt={14+i} remote={remote} slots=2 parallel=true calibration=false "
                            "wait_ms=0 run_ms=1 reused=false hedge=false recovered=false")
                data.append(f"WORKER remote={remote} prompt={14+i} ms=1 q4=true bytes=0 read_ms=0")
            return data

        controls = [line for side in ("LOCAL", "CLUSTER", "CLUSTER", "LOCAL") for line in lines(side)]
        with patch.object(q, "resolve_image", return_value=("local-image", "amd64")), \
                patch.object(q.parallel, "isolated", return_value=contextlib.nullcontext((4141, "password"))), \
                patch.object(q.parallel, "run", side_effect=run), patch.object(q, "check", side_effect=check), \
                patch("builtins.input", side_effect=controls), contextlib.redirect_stderr(io.StringIO()), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            q.main(["--ramo-port", "4100", "--max-tokens", "256", "--image", "local-image"])
        self.assertNotIn("private content", out.getvalue())
        first, second = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual((first["first"], second["first"]), ("LOCAL", "CLUSTER"))
        self.assertEqual(first["cluster"]["remote_jobs"], 1)

    @patch.object(quality_runner, "_control")
    @patch.object(quality_runner, "_exchange")
    def test_locked_worker_and_cleanup(self, exchange, control):
        cid = "e"*64
        control.side_effect = ["sha256:" + "f"*64 + " linux arm64 null", cid, cid]
        exchange.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            quality_runner.check("python:3.13-slim", "x", [([12], "hidden")], "candidate")
        self.assertNotIn(b"hidden", exchange.call_args.args[1])
        args = control.call_args_list[1].args
        self.assertNotIn("candidate", args)
        for arg in ("--network=none", "--read-only", "--security-opt=no-new-privileges",
                    "--pull=never", "--user=65534:65534", "--pids-limit=8", "--cap-drop=ALL",
                    "--memory=128m", "--cpus=1", "--ulimit=cpu=2:2", "--no-healthcheck"):
            self.assertIn(arg, args)
        self.assertFalse(any(arg.startswith(("--volume", "--mount", "--privileged", "--device")) for arg in args))
        control.assert_called_with("rm", "--force", cid)


@unittest.skipUnless(os.getenv("RAMO_TEST_QUALITY_IMAGE"), "Select a local grading image for integration tests")
class IsolatedTests(unittest.TestCase):
    def test_answers(self):
        samples = {
            "compact": 'return [x for i,x in enumerate(a) if i == 0 or a[i-1] != x]',
            "rotate": 'k = b % len(a) if a else 0\nreturn a[-k:] + a[:-k]',
            "tags": 'return sorted({s.strip().lower() for s in a.split(",") if s.strip()})',
            "chunks": 'return [a[i:i+b] for i in range(0,len(a),b)] if b > 0 else []',
            "unite": '''out = []
for start, end in sorted(a):
    if start <= end:
        if out and out[-1][1] >= start:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start,end])
return out''',
            "streak": '''best = []
for x in sorted(set(a)):
    j = x
    while j in a:
        j += 1
    if not best or j-x > best[1]:
        best = [x,j-x]
return best''',
            "leaderboard": '''totals = {}
for k,v in a:
    totals[k] = totals.get(k,0)+v
return [[k,totals[k]] for k in sorted(totals,key=lambda k: (-totals[k],k))[:max(0,b)]]''',
            "missing": '''out = []
for x in range(b,c+1):
    if x not in a:
        if out and out[-1][1] == x-1:
            out[-1][1] = x
        else:
            out.append([x,x])
return out''',
            "replay": '''cache, reads = {}, []
for op,k,*v in b:
    old = cache.pop(k,None)
    if op == "get":
        reads.append(old)
        if old is not None:
            cache[k] = old
    if op == "put" and a > 0:
        cache[k] = v[0]
        if len(cache) > a:
            cache.pop(next(iter(cache)))
return {"reads":reads,"keys":list(cache)}''',
            "timetable": '''if b <= 0:
    return []
end, out = [0]*b, [None]*len(a)
for i in sorted(range(len(a)),key=lambda i:a[i][0]):
    w = end.index(min(end))
    start = max(a[i][0],end[w])
    end[w] = start+a[i][1]
    out[i] = [w,start,end[w]]
return out''',
            "reconcile": '''ok = []
for i,order in enumerate(b):
    next_stock = a.copy()
    for item,n in order:
        if n <= 0 or next_stock.get(item,0) < n:
            break
        next_stock[item] -= n
    else:
        if order:
            a = next_stock
            ok.append(i)
return {"accepted":ok,"stock":a}''',
            "summarize": '''out = []
if b >= 0:
    for u,t in sorted({tuple(r) for r in a}):
        if out and out[-1][0] == u and t-out[-1][2] <= b:
            out[-1][2] = t
            out[-1][3] += 1
        else:
            out.append([u,t,t,1])
return out''',
        }
        for tasks in CASES.values():
            for name, cases in tasks.items():
                with self.subTest(name=name):
                    args = ",".join("abc"[:len(cases[0][0])])
                    source = f'def {name}({args}):\n    """Sample."""\n    ' + samples[name].replace("\n", "\n    ")
                    score = quality_runner.check(os.environ["RAMO_TEST_QUALITY_IMAGE"], name, cases, source)
                    self.assertEqual(score, ("pass", True, 7))

    def test_disallowed_candidate(self):
        for body, reason in [('def x(a): return 3', 'incorrect'), ('def x(a): return (', 'syntax'),
                             ('def x(a): import math', 'unsupported'), ('def x(a): return 1/0', 'runtime')]:
            status, _, _ = quality_runner.check(os.environ["RAMO_TEST_QUALITY_IMAGE"], "x", [([1], 1)], body)
            self.assertEqual(status, reason)


if __name__ == "__main__":
    unittest.main()
