"""Small deterministic tests for per-task quality and throughput accounting."""

import json
import unittest
from unittest.mock import patch

import quality_rates as rates
import quality_trials


def score(suite=256, cap=256, first="LOCAL", *, ms=(60_000, 40_000), remote=1, outcomes=None):
    def group(duration, jobs):
        results = [dict(text="code", finish="stop", prompt_tokens=i+30, completion_tokens=60)
                   for i in range(4)]
        placements = [dict(remote=str(i < jobs).lower(), prompt=str(i+30), slots="2",
                           parallel="true", hedge="false", recovered="false") for i in range(4)]
        return dict(elapsed_ms=duration, remote_jobs=jobs, local_pair_available=True, results=results,
                    placements=placements)
    a, b = group(ms[0], 0), group(ms[1], remote)
    b["results"][0].update(text="other", completion_tokens=84)
    outcomes = outcomes or [7] * 8
    for result, count in zip(a["results"] + b["results"], outcomes):
        if count is None:
            result.update(finish="length", completion_tokens=cap)
    checks = [("pass" if n == 7 else "incorrect", True, n) for n in outcomes if n is not None]
    with patch.object(quality_trials, "check", side_effect=checks):
        return quality_trials.score_pair(cap, a, b, first, suite=suite)


def evaluate(pair, key="1", **changes):
    prompts = quality_trials.workload(pair["workload"])
    labels = dict(model="worker", build="build", local_id="local-" + key, cluster_id="cluster-" + key,
                  local_prompts=prompts, cluster_prompts=prompts)
    return rates.evaluate(pair, **dict(labels, **changes))


class RateTests(unittest.TestCase):
    def test_orders_scopes_and_unequal_lengths(self):
        rows = [evaluate(score(suite, cap, first), f"{suite}-{cap}-{first}")
                for suite, cap in ((128, 128), (256, 256), (512, 512), (256, 512))
                for first in ("LOCAL", "CLUSTER")]
        summary = rates.summarize(rows)
        self.assertTrue(summary["stable_over_40_percent"])
        self.assertTrue(summary["extended"]["stable_over_40_percent"])
        self.assertEqual(summary["overall"]["identical_texts"], 24)
        self.assertEqual(summary["overall"]["local"]["tasks"], 32)
        self.assertEqual(summary["overall"]["cluster"]["solved_per_minute"], 6)
        self.assertEqual(summary["overall"]["gain_percent"], 50)
        self.assertFalse(rows[0]["same_output_lengths"])
        self.assertNotIn("def compact", json.dumps(rows))
        short = rates.summarize(rows[:-2])
        self.assertTrue(short["standard"]["stable_over_40_percent"])
        self.assertIsNone(short["extended"])
        self.assertFalse(short["stable_over_40_percent"])
        self.assertFalse(rates.summarize(rows[:-1])["extended"]["stable_over_40_percent"])
        lost = evaluate(score(256, 512, ms=(70_000, 50_000)), key="slow")
        summary = rates.summarize(rows + [lost])
        self.assertTrue(summary["overall"]["over_40_percent"])
        self.assertFalse(summary["stable_over_40_percent"])

    def test_exact_ratio_and_pooled_rates(self):
        equal = evaluate(score(ms=(70_000, 50_000)))
        self.assertEqual(equal["gain_percent"], 40)
        self.assertFalse(equal["over_40_percent"])
        self.assertTrue(evaluate(score(ms=(70_001, 50_000)))["over_40_percent"])
        slower = evaluate(score(ms=(10_000, 20_000)), key="2")
        pooled = rates.summarize([equal, slower])["overall"]
        self.assertEqual(pooled["local"]["solved_per_minute"], 6)
        self.assertEqual(pooled["gain_percent"], 14.2857)
        self.assertFalse(pooled["both_orders"])

    def test_zero_baseline_or_zero_cluster(self):
        for count in (2, 7):
            row = evaluate(score(outcomes=[2]*4 + [count]*4))
            self.assertTrue(row["zero_baseline"])
            self.assertIsNone(row["gain_percent"])
            self.assertFalse(row["qualifies"])
            self.assertEqual(row["delta_per_minute"], 6 if count == 7 else 0)
            self.assertIsNone(rates.summarize([row])["overall"]["gain_percent"])
        self.assertEqual(evaluate(score(outcomes=[7]*4 + [0]*4))["gain_percent"], -100)

    def test_short_repeat_cannot_substitute_for_other_budgets(self):
        trial = rates.summarize([evaluate(score(128, 128, order), str(i))
                                 for i, order in enumerate(("LOCAL", "CLUSTER"))])
        self.assertTrue(trial["by_budget"][0]["stable_over_40_percent"])
        self.assertFalse(trial["standard"]["stable_over_40_percent"])
        self.assertFalse(trial["stable_over_40_percent"])

    def test_losses_cannot_be_hidden_by_other_tasks(self):
        for outcomes in ([7, 7, 0, 0, 7, 6, 7, 7], [7, 4, 0, 0, 7, 3, 7, 7],
                         [7, 0, None, 0, 7, None, 7, 7]):
            row = evaluate(score(outcomes=outcomes))
            self.assertEqual(row["regressions"], ["streak"])
            self.assertTrue(row["over_40_percent"])
            self.assertFalse(row["qualifies"])
        more = evaluate(score(ms=(60_000, 60_000), outcomes=[7, 7, 2, 2, 7, 7, 7, 2]))
        self.assertTrue(more["qualifies"])
        self.assertEqual(more["delta_per_minute"], 1)

    def test_placement_and_prompt_evidence(self):
        for jobs in (0, 4):
            self.assertFalse(evaluate(score(remote=jobs))["comparable"])
        pair = score()
        pair["cluster"].update(hedges=1, recovered=1, remote_completions=0)
        self.assertFalse(evaluate(pair)["qualifies"])
        pair = score()
        pair["local"]["local_max_slots"] = 1
        self.assertFalse(evaluate(pair)["comparable"])
        pair = score()
        self.assertFalse(evaluate(pair, local_prompts=None, cluster_prompts=None)["qualifies"])
        with self.assertRaises(ValueError):
            evaluate(pair, cluster_prompts=quality_trials.workload(256)[::-1])
        pair["local"]["prompt_tokens"][0] += 1
        with self.assertRaises(ValueError):
            evaluate(pair)

    def test_reject_invalid_or_duplicate_receipts(self):
        pair = score()
        for changes in (dict(elapsed_ms=0), dict(solved=3), dict(recovered=1), dict(model="other"),
                        dict(tasks=pair["local"]["tasks"][::-1]), dict(finish=["length"]*4)):
            with self.assertRaises(ValueError):
                evaluate(dict(pair, local=dict(pair["local"], **changes)))
        row = evaluate(pair)
        for changes in (dict(model="other"), dict(build="other"), dict(style="concise"),
                        dict(local_id=row["local_id"]), dict(cluster_id=row["local_id"])):
            with self.assertRaises(ValueError):
                rates.summarize([row, dict(evaluate(pair, "2"), **changes)])
        with self.assertRaises(ValueError):
            rates.summarize([])
        with self.assertRaises(ValueError):
            evaluate(pair, cluster_id="local-1")

    def test_build_tagged_cli_receipts(self):
        tagged = dict(score(), model=quality_trials.parallel.Q4_MODEL["modelID"], build="test",
                      pair_id="1" * 24, style="original",
                      prompt_digest=quality_trials.prompt_digest(quality_trials.workload(256)))
        self.assertTrue(rates.from_trials([tagged])["rows"][0]["inputs_verified"])
        for change in (dict(), dict(model="wrong"), dict(prompt_digest="changed"),
                       dict(pair_id="2" * 24, build="other")):
            with self.assertRaises(ValueError):
                rates.from_trials([tagged, dict(tagged, **change)])


if __name__ == "__main__":
    unittest.main()
