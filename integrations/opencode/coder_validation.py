"""Fresh long coding exercises and evaluator samples for one independent check."""

CAP = 512
INSTRUCTIONS = (" Include a short docstring explaining the algorithm, edge cases and time complexity."
                " Only output the function, without imports, tests or prose.")
TASKS = {
    "apportion": (
        "Write one Python function apportion(total, weights) to divide a nonnegative integer budget among "
        "teams. The dictionary maps case-sensitive team names to integer weights. Only positive weights "
        "participate. First grant each eligible team its exact proportional share rounded down, using "
        "integer arithmetic. Then grant one unit each to as many teams as needed, in decreasing order "
        "of fractional remainder, breaking ties by ascending name. Return a dictionary with 'shares' mapping "
        "every input name to its final allocation, including zeros, 'extra' listing the names that received "
        "a rounding unit in award order, and 'left' giving the undistributed total. If there are no eligible "
        "teams the whole budget remains undistributed."
    ),
    "cartons": (
        "Write one Python function cartons(weights, limit) for packing items in boxes of integer capacity "
        "limit. The list weights contains integer item weights. Process items in their original order. Skip "
        "each item with nonpositive weight or weight above the capacity. For each valid item use the earliest "
        "opened box with enough remaining space, keeping all earlier boxes available. Open a new box only if "
        "none fits. Never move an item once placed. Return a dictionary with 'boxes' holding a list of lists "
        "of original zero-based item indices in placement order, 'space' holding the unused capacity in each "
        "box in the same opening order, and 'skipped' listing skipped item indices in input order. For a "
        "nonpositive limit skip every item."
    ),
    "alerts": (
        "Write one Python function alerts(samples, high, low) to detect overheating. Samples are integers or "
        "None. While inactive, two adjacent samples both at least high start an alert at the first of those "
        "two indices. A missing sample breaks this pair. Once active, stay active through missing samples "
        "and all readings above low. Close at the first reading at or below low, excluding that reading "
        "from the alert. For an unfinished alert use the length of samples as the exclusive end. Return a "
        "chronological list of [start, exclusive_end, peak] lists using zero-based indices and the greatest "
        "integer reading anywhere in each alert. Ignore an unconfirmed single high reading. If high <= low "
        "return []."
    ),
    "edit": (
        "Write one Python function edit(text, commands) to replay edits in a single line of text. Start "
        "with the cursor just after the final character. Each command is [operation, argument]. Operation "
        "'insert' places the argument string at the cursor and moves the cursor just after the inserted "
        "text. For the other operations the argument is an integer count. 'left' and 'right' move that many "
        "positions, stopping at the ends. 'back' removes up to count characters immediately to the left "
        "and moves the cursor to the start of the removal. 'delete' removes up to count characters immediately "
        "to the right without moving the cursor. Ignore nonpositive counts. Return a dictionary with 'text' "
        "giving the final string, 'cursor' the number of characters to its left, and 'removed' the total "
        "number of characters actually erased."
    ),
}
PROMPTS = [task + INSTRUCTIONS for task in TASKS.values()]

CASES = {
    "apportion": [
        ([7, {}], {"shares": {}, "extra": [], "left": 7}),
        ([9, {"x": 0, "y": -3}], {"shares": {"x": 0, "y": 0}, "extra": [], "left": 9}),
        ([0, {"q": 2}], {"shares": {"q": 0}, "extra": [], "left": 0}),
        ([10, {"a": 1, "b": 2}], {"shares": {"a": 3, "b": 7}, "extra": ["b"], "left": 0}),
        ([5, {"z": 1, "a": 1, "A": 1}], {"shares": {"z": 1, "a": 2, "A": 2}, "extra": ["A", "a"], "left": 0}),
        ([12, {"p": 3, "q": -1, "r": 1}], {"shares": {"p": 9, "q": 0, "r": 3}, "extra": [], "left": 0}),
        ([2, {"b": 1, "a": 3, "c": 2, "d": 4}], {"shares": {"a": 1, "b": 0, "c": 0, "d": 1},
                                                  "extra": ["d", "a"], "left": 0}),
    ],
    "cartons": [
        ([[], 4], {"boxes": [], "space": [], "skipped": []}),
        ([[0, -1, 2], 0], {"boxes": [], "space": [], "skipped": [0, 1, 2]}),
        ([[2, 3, 5], 5], {"boxes": [[0, 1], [2]], "space": [0, 0], "skipped": []}),
        ([[7, 6, 3, 4], 10], {"boxes": [[0, 2], [1, 3]], "space": [0, 0], "skipped": []}),
        ([[6, 8, 2, 3], 10], {"boxes": [[0, 2], [1], [3]], "space": [2, 2, 7], "skipped": []}),
        ([[8, 0, 2, -3, 1, 4], 3], {"boxes": [[2, 4]], "space": [0], "skipped": [0, 1, 3, 5]}),
        ([[3, 3, 3, 1, 1], 4], {"boxes": [[0, 3], [1, 4], [2]], "space": [0, 0, 1], "skipped": []}),
    ],
    "alerts": [
        ([[], 8, 3], []),
        ([[8, 9], 7, 7], []),
        ([[5, None, 6, 4, 5], 5, 2], []),
        ([[8, 8, 3, 8], 8, 3], [[0, 2, 8]]),
        ([[2, 11, 9, None, 7, 13, 3], 8, 4], [[1, 6, 13]]),
        ([[10, 8, 4, 5, 8, 9, None], 8, 4], [[0, 2, 10], [4, 7, 9]]),
        ([[-2, -3, -4, -5, -1], -3, -5], [[0, 3, -2]]),
    ],
    "edit": [
        (["sun", []], {"text": "sun", "cursor": 3, "removed": 0}),
        (["", [["insert", "hi"], ["back", 8]]], {"text": "", "cursor": 0, "removed": 2}),
        (["abc", [["left", 10], ["insert", "xy"]]], {"text": "xyabc", "cursor": 2, "removed": 0}),
        (["abcde", [["left", 3], ["delete", 2], ["insert", "Z"]]], {"text": "abZe", "cursor": 3, "removed": 2}),
        (["abc", [["left", 2], ["right", 8], ["delete", 9]]], {"text": "abc", "cursor": 3, "removed": 0}),
        (["xyz", [["back", -1], ["left", 0], ["delete", -2], ["right", -3]]],
         {"text": "xyz", "cursor": 3, "removed": 0}),
        (["abcdef", [["left", 2], ["back", 3], ["delete", 8], ["insert", "12"], ["left", 1]]],
         {"text": "a12", "cursor": 2, "removed": 5}),
    ],
}
