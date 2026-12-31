"""Offline checks for long-answer holdout fixtures, placement and scoring."""

import contextlib
from fractions import Fraction
import io
import json
import unittest
from unittest.mock import patch

import coder_holdout as holdout
import coder_validation as validation


# Trusted reference implementations for checking the fixtures. Model-generated
# code is only ever submitted to the existing isolated evaluator.
def openings(start, stop, busy, minimum):
    """Enumerate free minutes, collecting consecutive runs in O(window * entries)."""
    free = [t for t in range(start, stop) if not any(a <= t < b for a, b in busy)]
    runs = []
    for t in free:
        if runs and runs[-1][1] == t:
            runs[-1][1] += 1
        else:
            runs.append([t, t + 1])
    return {"minutes": len(free), "slots": [[a, b] for a, b in runs if b - a >= minimum]}


def rollout(deps):
    """Check all unmet dependencies per wave, O(services * (services + edges))."""
    missing = {name for requirements in deps.values() for name in requirements} - set(deps)
    waves, done = [], set()
    while True:
        ready = sorted(k for k, req in deps.items() if k not in done and set(req) <= done)
        if not ready:
            return {"waves": waves, "blocked": sorted(set(deps) - done), "missing": sorted(missing)}
        waves.append(ready)
        done.update(ready)


def read_fields(line):
    """Scan once, consuming escaped quotes in pairs. Time and space are linear."""
    fields, i = [], 0
    while True:
        value = []
        if i < len(line) and line[i] == '"':
            i += 1
            while i < len(line):
                if line[i] == '"':
                    i += 1
                    if i == len(line) or line[i] != '"':
                        break
                value.append(line[i])
                i += 1
            else:
                return []
        else:
            while i < len(line) and line[i] != '|':
                if line[i] == '"':
                    return []
                value.append(line[i])
                i += 1
        fields.append("".join(value))
        if i == len(line):
            return fields
        if line[i] != '|':
            return []
        i += 1


def equipment(events, quota):
    """Keep item owners and count active loans directly, O(events squared)."""
    owners, failed, peak = {}, [], 0
    for i, (action, user, item) in enumerate(events):
        if action == "clear":
            owners = {k: v for k, v in owners.items() if v != user}
        elif action == "borrow" and item not in owners and list(owners.values()).count(user) < quota:
            owners[item] = user
        elif action == "return" and owners.get(item) == user:
            del owners[item]
        else:
            failed.append(i)
        peak = max(peak, len(owners))
    loans = {user: sorted(k for k, v in owners.items() if v == user) for user in owners.values()}
    return {"failed": failed, "loans": loans, "peak": peak}


def apportion(total, weights):
    norm = sum(max(0, v) for v in weights.values())
    shares = {k: 0 for k in weights}
    extra = []
    if norm:
        exact = {k: Fraction(total * v, norm) for k, v in weights.items() if v > 0}
        shares.update({k: int(v) for k, v in exact.items()})
        order = sorted(exact, key=lambda k: (shares[k] - exact[k], k))
        extra = order[:total - sum(shares.values())]
        for k in extra:
            shares[k] += 1
    return dict(shares=shares, extra=extra, left=total - sum(shares.values()))


def cartons(weights, limit):
    boxes, skipped = [], []

    def room(box):
        return limit - sum(weights[i] for i in box)

    for i, size in enumerate(weights):
        if not 0 < size <= limit:
            skipped.append(i)
            continue
        target = next((b for b in boxes if room(b) >= size), None)
        if target is None:
            boxes.append([i])
        else:
            target.append(i)
    return dict(boxes=boxes, skipped=skipped, space=[room(b) for b in boxes])


def alerts(samples, high, low):
    result = []
    if high <= low:
        return result
    i = 0
    while i + 1 < len(samples):
        if all(x is not None and x >= high for x in samples[i:i+2]):
            end = next((j for j in range(i+2, len(samples)) if samples[j] is not None and samples[j] <= low),
                       len(samples))
            result.append([i, end, max(x for x in samples[i:end] if x is not None)])
            i = end
        i += 1
    return result


def edit(text, commands):
    left, right, erased = list(text), [], 0
    for op, arg in commands:
        if op == "insert":
            left.extend(arg)
            continue
        for _ in range(arg):
            side = left if op in ("left", "back") else right
            if side:
                c = side.pop()
                if op in ("back", "delete"):
                    erased += 1
                else:
                    (right if side is left else left).append(c)
    return dict(text="".join(left + right[::-1]), cursor=len(left), removed=erased)


def receipt():
    return dict(text="private answer", placement="local", finish="stop", prompt_tokens=200, completion_tokens=400)


class HoldoutTests(unittest.TestCase):
    def test_reference_grades(self):
        self.assertEqual(list(holdout.TASKS), list(holdout.CASES))
        self.assertEqual(len(set(holdout.PROMPTS)), 4)
        self.assertFalse(set(holdout.PROMPTS) & set(holdout.quality_trials.workload(512)))
        for reference in (openings, rollout, read_fields, equipment):
            name = reference.__name__
            self.assertIn(name + "(", holdout.TASKS[name])
            cases = holdout.CASES[name]
            self.assertEqual(len({json.dumps(args) for args, _ in cases}), 7)
            for args, expected in cases:
                with self.subTest(name=name, args=args):
                    self.assertEqual(reference(*args), expected)

    def test_independent_validation_examples(self):
        refs = (apportion, cartons, alerts, edit)
        self.assertEqual(validation.CAP, holdout.CAP)
        self.assertEqual(list(validation.TASKS), [f.__name__ for f in refs])
        self.assertEqual(list(validation.CASES), list(validation.TASKS))
        self.assertEqual(len(set(validation.PROMPTS)), 4)
        self.assertFalse(set(validation.PROMPTS) & set(holdout.PROMPTS + holdout.quality_trials.workload(512)))
        for ref, prompt in zip(refs, validation.PROMPTS, strict=True):
            self.assertIn(ref.__name__ + "(", prompt)
            cases = validation.CASES[ref.__name__]
            self.assertEqual(len({json.dumps(args) for args, _ in cases}), 7)
            for args, expected in cases:
                with self.subTest(name=ref.__name__, args=args):
                    self.assertEqual(ref(*args), expected)

    def test_pair_excludes_load_and_raw_text(self):
        self._check_pair(holdout, [])

    def test_validation_does_not_change_default(self):
        original = (holdout.TASKS, holdout.CASES, holdout.PROMPTS)
        self._check_pair(validation, ["--validation"])
        self.assertEqual((holdout.TASKS, holdout.CASES, holdout.PROMPTS), original)
        self._check_pair(holdout, [])

    @patch.object(holdout.quality_trials, "check", return_value=("pass", True, 7))
    def _check_pair(self, dataset, flags, check):
        all_tasks = dataset.PROMPTS + holdout.quality_trials.workload(512)
        sent = []

        def forward(port, local, prompt, cap):
            i = all_tasks.index(prompt)
            self.assertEqual((port, cap), (1 if local else 2, 512))
            sent.append((local, i))
            row = receipt()
            row.pop("placement")
            row["prompt_tokens"] += i
            return row, row, dict(placement="local" if local or i % 2 == 0 else "remote")

        def run(relay, prompts, **kwargs):
            return dict(results=[relay.dispatch(dict(
                model=holdout.native.MODEL, stream=True, max_tokens=512, stream_options={"include_usage": True},
                messages=[dict(role="system", content=holdout.parallel.Q4_INSTRUCTION), dict(role="user", content=p)]
            )) for p in prompts])

        out = io.StringIO()
        with patch.object(holdout.quality_trials, "resolve_image", return_value=("test", "arm64")), \
                patch.object(holdout.native.Relay, "server", lambda relay: contextlib.nullcontext((relay, ""))), \
                patch.object(holdout.native, "forward", side_effect=forward), \
                patch.object(holdout.parallel, "run", side_effect=run), contextlib.redirect_stdout(out):
            holdout.main(["--local-port", "1", "--cluster-port", "2", "--with-load", "--cluster-first", *flags])
        report = json.loads(out.getvalue())
        self.assertEqual(report["holdout_digest"], holdout.quality_trials.prompt_digest(dataset.PROMPTS))
        self.assertEqual([x["task"] for x in report["cluster"]["details"]], list(dataset.TASKS))
        for call in check.call_args_list:
            self.assertEqual(call.args[2], dataset.CASES[call.args[1]])
        self.assertEqual(report["first"], "cluster")
        self.assertCountEqual(sent, [(local, i) for local in (True, False) for i in range(8)])
        self.assertEqual(report["load_tasks"], 4)
        self.assertEqual(check.call_count, 8)
        self.assertEqual(report["local"]["solved"], 4)
        self.assertEqual(report["cluster"]["remote_completions"], 2)
        self.assertEqual(report["cluster"]["load_remote_completions"], 2)
        self.assertEqual(report["cluster"]["passed"], 28)
        self.assertEqual([x["prompt_tokens"] for x in report["cluster"]["details"]], [200, 201, 202, 203])
        for private in ("private answer", "Write one Python", "stable_over", "solved_per_minute", "gain_percent"):
            self.assertNotIn(private, out.getvalue())

    @patch.object(holdout.quality_trials, "check", return_value=("pass", True, 7))
    def test_strict_grading(self, check):
        sides = {side: (1, [receipt() for _ in range(4)]) for side in ("local", "cluster")}
        rows = sides["cluster"][1]
        rows[0].update(finish="length", completion_tokens=512)
        rows[1]["text"] = "Unrequested explanation\n```python\nprivate answer\n```"
        report = holdout.evaluate(sides, "test", False)
        self.assertEqual(check.call_count, 7)
        self.assertEqual(report["cluster"]["truncated"], 1)
        self.assertEqual(report["cluster"]["solved"], 2)
        self.assertEqual(report["regressions"], list(holdout.TASKS)[:2])
        check.return_value = ("pass", False, 7)
        report = holdout.evaluate(sides, "test", False)
        self.assertEqual(report["local"]["solved"], 0)

    def test_reject_mismatched_receipts_before_grading(self):
        for key, value in (("placement", "remote"), ("prompt_tokens", 201)):
            sides = {side: (1, [receipt() for _ in range(4)]) for side in ("local", "cluster")}
            sides["local"][1][0][key] = value
            with patch.object(holdout.quality_trials, "check") as check, self.assertRaises(holdout.native.TrialError):
                holdout.evaluate(sides, "test", False)
            check.assert_not_called()


if __name__ == "__main__":
    unittest.main()
