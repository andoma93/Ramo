"""Paired OpenCode timing and placement checks without a running model."""

import contextlib
import io
import json
import unittest
from unittest.mock import patch

import long_trials


LOCAL = "MODE LOCAL pair=true available=5000"
CLUSTER = "MODE CLUSTER pair=true available=5000"
FIRST = "WORKER remote=false prompt=17 ms=20 q4=true bytes=0 read_ms=0"
SECOND = "WORKER remote=false prompt=19 ms=10 q4=true bytes=0 read_ms=0"
PEER = "WORKER remote=true prompt=19 ms=10 q4=true bytes=100 read_ms=2"


def answer(elapsed, tokens=128):
    rows = [dict(session_id="test-session", text="test-answer", prompt_tokens=17,
                 completion_tokens=128, finish="length"),
            dict(session_id="test-session", text=f"test-answer-{tokens}", prompt_tokens=19,
                 completion_tokens=tokens, finish="stop")]
    return dict(parent_id="test-parent", elapsed_ms=elapsed, results=rows)


class LongTrialsTests(unittest.TestCase):
    def test_repeated_timing_target_requires_matched_work_and_offload(self):
        def sample(first, **updates):
            local = dict(local_pair_available=False, completion_tokens=[128, 128], remote_jobs=0)
            cluster = dict(local, remote_jobs=1)
            cluster.update(updates)
            return dict(first=first, local=local, cluster=cluster, children=2, over_40_percent=True,
                        same_output_lengths=local["completion_tokens"] == cluster["completion_tokens"])

        a, b = sample("LOCAL"), sample("CLUSTER")
        self.assertIn("unconfirmed", long_trials.time_target([a, a]))
        self.assertIn("met for these timings", long_trials.time_target([a, b]))
        self.assertEqual("missed", long_trials.time_target([a, dict(b, over_40_percent=False)]))
        for bad in (dict(remote_jobs=0), dict(remote_jobs=2), dict(local_pair_available=True),
                    dict(completion_tokens=[128, 127]), dict(completion_tokens=[128, 129])):
            self.assertIn("unconfirmed", long_trials.time_target([a, sample("CLUSTER", **bad)]))

    def test_orders_threshold_truncation_and_redaction(self):
        local, cluster = [LOCAL, SECOND, FIRST], [CLUSTER, FIRST, PEER]
        runs = [answer(100), answer(60, 127), answer(59), answer(100)]
        with patch.object(long_trials.parallel, "isolated", return_value=contextlib.nullcontext((4141, "test-password"))) as start, \
                patch.object(long_trials.parallel, "run", side_effect=runs) as run, \
                patch("builtins.input", side_effect=local + cluster + cluster + local), \
                contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()) as out:
            long_trials.main(["--ramo-port", "5000", "--max-tokens", "128", "--children", "2"])
        start.assert_called_once_with(5000, q4=True, max_tokens=128)
        self.assertEqual(run.call_count, 4)
        self.assertEqual(run.call_args.kwargs, {"password": "test-password", "q4": True})
        self.assertEqual(len(run.call_args.args[1]), 2)
        self.assertNotIn("test-", out.getvalue())
        self.assertNotIn(run.call_args.args[1][0], out.getvalue())
        a, b = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([a["first"], b["first"]], ["LOCAL", "CLUSTER"])
        self.assertEqual([a["time_saved_percent"], b["time_saved_percent"]], [40, 41])
        self.assertFalse(a["over_40_percent"])
        self.assertTrue(b["over_40_percent"])
        self.assertEqual(a["cluster"]["remote_jobs"], 1)
        self.assertEqual(a["local"]["finish"], ["length", "stop"])
        self.assertEqual(a["identical_texts"], 1)
        self.assertFalse(a["same_output_lengths"])
        self.assertTrue(b["same_output_lengths"])

    def test_mismatched_confirmations_and_receipts(self):
        for lines in [[CLUSTER], [LOCAL, FIRST, PEER], [LOCAL, FIRST, FIRST],
                      [LOCAL, FIRST, SECOND.replace("q4=true", "q4=false")]]:
            with patch.object(long_trials.parallel, "run", return_value=answer(100)) as run, \
                    patch("builtins.input", side_effect=lines), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(ValueError):
                    long_trials.measure(4141, "test-password", ["One", "Two"], "LOCAL")
                if lines == [CLUSTER]:
                    run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
