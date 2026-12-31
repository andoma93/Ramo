"""Validate the independent task fixtures with trusted reference solutions."""

import inspect
import json
import os
import unittest

import coder_holdout
import coder_transfer
import coder_validation
import quality_trials


def tickets(rides, fare, ceiling):
    """Track tickets by rider and day, retaining zero payments in expected linear time."""
    starts, totals, spent, charges = {}, {}, {}, []
    for minute, rider in rides:
        key = (minute // 1440, rider)
        charge = 0
        if key not in starts or minute >= starts[key] + 60:
            starts[key] = minute
            charge = min(fare, ceiling - spent.get(key, 0))
            spent[key] = spent.get(key, 0) + charge
        totals[rider] = totals.get(rider, 0) + charge
        charges.append(charge)
    return {"charges": charges, "totals": totals}


def finalists(attempts, cutoff):
    """Collect valid times and count faster teams directly, including ties in O(n squared)."""
    by_team = {}
    for team, seconds in attempts:
        if seconds > 0:
            by_team.setdefault(team, []).append(seconds)
    rows = []
    for team, times in by_team.items():
        best = min(times)
        rank = 1 + sum(min(other) < best for other in by_team.values())
        if rank <= cutoff:
            rows.append([rank, team, best, times.count(best)])
    return sorted(rows)


def rover(grid, start, commands):
    """Store the active path and all reached positions separately in expected linear time."""
    path = [tuple(start)]
    visited = set(path)
    rejected = []
    offsets = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
    for index, command in enumerate(commands):
        if command == "Z":
            if len(path) == 1:
                rejected.append(index)
            else:
                path.pop()
            continue
        r = path[-1][0] + offsets[command][0]
        c = path[-1][1] + offsets[command][1]
        if 0 <= r < len(grid) and 0 <= c < len(grid[0]) and grid[r][c] == ".":
            visited.add((r, c))
            path.append((r, c))
        else:
            rejected.append(index)
    return {"end": list(path[-1]), "visited": len(visited), "rejected": rejected}


def typeset(paragraphs, width):
    """Split overlong words first, then pack lines, preserving blank paragraphs in O(n squared)."""
    if width <= 0:
        return []
    output = []
    for paragraph in paragraphs:
        pieces = []
        for word in paragraph.split():
            for i in range(0, len(word), width):
                pieces.append(word[i:i+width])
        line = ""
        for piece in pieces:
            if len(line) + 1 + len(piece) <= width and line:
                line += " " + piece
            else:
                if line:
                    output.append(line)
                line = piece
        output.append(line)
    return output


REFERENCES = (tickets, finalists, rover, typeset)


class TransferTests(unittest.TestCase):
    def test_independent_tasks(self):
        self.assertEqual(coder_transfer.CAP, 512)
        self.assertEqual(coder_transfer.INSTRUCTIONS, coder_validation.INSTRUCTIONS)
        self.assertEqual(list(coder_transfer.TASKS), [ref.__name__ for ref in REFERENCES])
        self.assertEqual(list(coder_transfer.CASES), list(coder_transfer.TASKS))
        self.assertEqual(len(set(coder_transfer.PROMPTS)), 4)
        other = coder_holdout.PROMPTS + coder_validation.PROMPTS + quality_trials.workload(512)
        self.assertTrue(set(coder_transfer.PROMPTS).isdisjoint(other))
        for ref, prompt in zip(REFERENCES, coder_transfer.PROMPTS, strict=True):
            self.assertIn(ref.__name__ + str(inspect.signature(ref)), prompt)
            self.assertEqual(prompt, coder_transfer.TASKS[ref.__name__] + coder_transfer.INSTRUCTIONS)

    def test_reference_results(self):
        for ref in REFERENCES:
            cases = coder_transfer.CASES[ref.__name__]
            self.assertEqual(len(cases), 7)
            self.assertEqual(len({json.dumps(args) for args, _ in cases}), 7)
            for args, expected in cases:
                with self.subTest(function=ref.__name__, args=args):
                    self.assertEqual(ref(*args), expected)

    @unittest.skipUnless(os.environ.get("RAMO_TEST_QUALITY_IMAGE"), "requires a local evaluator image")
    def test_isolated_references(self):
        image, _ = quality_trials.resolve_image(os.environ["RAMO_TEST_QUALITY_IMAGE"])
        for ref in REFERENCES:
            with self.subTest(function=ref.__name__):
                self.assertEqual(quality_trials.check(image, ref.__name__, coder_transfer.CASES[ref.__name__],
                                                      inspect.getsource(ref)), ("pass", True, 7))


if __name__ == "__main__":
    unittest.main()
