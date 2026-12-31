"""Four independent Python tasks for checking transfer to unfamiliar requests."""

CAP = 512
INSTRUCTIONS = (" Include a short docstring explaining the algorithm, edge cases and time complexity."
                " Only output the function, without imports, tests or prose.")
TASKS = {
    "tickets": (
        "Write one Python function tickets(rides, fare, ceiling) for public transit charges. Rides are "
        "[minute, rider] lists in nondecreasing time order. Minutes are nonnegative integers and rider "
        "names are case-sensitive strings. Each rider's first ride of a day starts a 60-minute ticket. "
        "A ride less than 60 minutes after that start is a free transfer and does not extend the ticket. "
        "Otherwise start a new ticket. At each multiple of 1440 minutes reset all tickets and daily totals "
        "before processing that day's rides. Each new ticket costs the nonnegative integer fare, reduced "
        "as needed to keep that rider's daily charges within the nonnegative integer ceiling. Return a "
        "dictionary with 'charges' holding one charge per ride in sequence and 'totals' mapping every "
        "rider, even those who paid zero, to their total across all days."
    ),
    "finalists": (
        "Write one Python function finalists(attempts, cutoff) to rank teams in a timed competition. "
        "Each attempt is a list [team, seconds] where team is a case-sensitive string and seconds is "
        "an integer. Ignore nonpositive times. For each team keep the fastest valid time and the number "
        "of times the team achieved that exact result. A team with no valid result cannot qualify. Its "
        "attempts do not count toward any rank. Rank each eligible team one plus the number of teams "
        "strictly faster than it. Return all teams whose rank is at most the integer cutoff, including "
        "every tie at the cutoff. Return a list of [rank, team, time, count] lists in ascending rank "
        "order, with teams at the same rank ordered by ascending name. Return [] if cutoff is nonpositive."
    ),
    "rover": (
        "Write one Python function rover(grid, start, commands) for a warehouse robot. The rectangular "
        "grid is a nonempty list of strings with '.' for floor and '#' for wall. Start is a valid floor "
        "position [row, column] with zero-based coordinates from the top left. Commands is a string of "
        "U, D, L, R and Z characters. Move one cell up, down, left or right respectively for the first "
        "four commands. Reject moves into walls or outside the grid. Z undoes the most recent successful "
        "move that has not already been undone. Reject Z if none remains. Rejected commands change "
        "nothing. Return a dictionary with 'end' giving the final [row, column] list, 'visited' counting "
        "distinct positions ever occupied, including the start and positions later undone, and 'rejected' "
        "listing zero-based rejected command indices in chronological order."
    ),
    "typeset": (
        "Write one Python function typeset(paragraphs, width) to format receipts. Each string in the "
        "list paragraphs starts a fresh line. Split each paragraph into words on whitespace, collapsing "
        "whitespace between words to a single space and dropping leading and trailing spaces. A paragraph "
        "without words yields exactly one empty line. Put each word on the current line if it fits within "
        "width characters including any separating space. Otherwise finish the current nonempty line and "
        "start the word on a new line. For a word longer than width, emit full lines of width characters "
        "from the start of that word, then keep any remaining suffix as the start of the next line, which "
        "can also hold following words. Do not insert hyphens or extra blank lines. Return a flat list of "
        "line strings, or [] if the integer width is nonpositive."
    ),
}
PROMPTS = [task + INSTRUCTIONS for task in TASKS.values()]

CASES = {
    "tickets": [
        ([[], 4, 10], {"charges": [], "totals": {}}),
        ([[[0, "a"], [59, "a"], [60, "a"]], 3, 10], {"charges": [3, 0, 3], "totals": {"a": 6}}),
        ([[[3, "A"], [3, "a"], [3, "A"], [62, "a"]], 5, 9], {"charges": [5, 5, 0, 0], "totals": {"A": 5, "a": 5}}),
        ([[[9, "a"], [69, "a"], [130, "a"], [131, "b"]], 6, 8], {"charges": [6, 2, 0, 6], "totals": {"a": 8, "b": 6}}),
        ([[[1439, "t"], [1440, "t"], [1499, "t"], [4321, "t"]], 4, 3], {"charges": [3, 3, 0, 3], "totals": {"t": 9}}),
        ([[[4, "a"], [65, "b"]], 3, 0], {"charges": [0, 0], "totals": {"a": 0, "b": 0}}),
        ([[[5, "x"], [80, "x"], [90, "x"], [1440, "y"]], 0, 100], {"charges": [0, 0, 0, 0], "totals": {"x": 0, "y": 0}}),
    ],
    "finalists": [
        ([[], 3], []),
        ([[["a", 9]], 0], []),
        ([[["slow", -9], ["fast", 0]], 1], []),
        ([[["b", 7], ["a", 7], ["c", 8]], 2], [[1, "a", 7, 1], [1, "b", 7, 1]]),
        ([[["x", 6], ["x", 6], ["x", 5], ["x", 9], ["x", 5], ["x", 5]], 1], [[1, "x", 5, 3]]),
        ([[["Z", 5], ["z", 5], ["q", 3], ["t", -1]], 2], [[1, "q", 3, 1], [2, "Z", 5, 1], [2, "z", 5, 1]]),
        ([[["d", 3], ["c", 1], ["d", 0], ["a", 1], ["b", 7]], 7],
         [[1, "a", 1, 1], [1, "c", 1, 1], [3, "d", 3, 1], [4, "b", 7, 1]]),
    ],
    "rover": [
        ([["."], [0, 0], ""], {"end": [0, 0], "visited": 1, "rejected": []}),
        ([["."], [0, 0], "ULDRZ"], {"end": [0, 0], "visited": 1, "rejected": [0, 1, 2, 3, 4]}),
        ([[".#.", "..."], [0, 0], "RDRRU"], {"end": [0, 2], "visited": 5, "rejected": [0]}),
        ([["...", ".#."], [0, 1], "LDRZZZ"], {"end": [0, 1], "visited": 3, "rejected": [2, 5]}),
        ([["...", "..."], [1, 1], "URDL"], {"end": [1, 1], "visited": 4, "rejected": []}),
        ([["..."], [0, 1], "RZLZR"], {"end": [0, 2], "visited": 3, "rejected": []}),
        ([[".", ".", "."], [1, 0], "ZDDZZU"], {"end": [0, 0], "visited": 3, "rejected": [0, 2, 4]}),
    ],
    "typeset": [
        ([[], 5], []),
        ([["hi", ""], 0], []),
        ([["", " \t ", "  a  b\tc  "], 5], ["", "", "a b c"]),
        ([["ab cd", "e", "f g"], 4], ["ab", "cd", "e", "f g"]),
        ([["a abcdefg b"], 5], ["a", "abcde", "fg b"]),
        ([["abcdef", "xyzxyz a"], 3], ["abc", "def", "xyz", "xyz", "a"]),
        ([[" a bcd ", "", "ef"], 1], ["a", "b", "c", "d", "", "e", "f"]),
    ],
}
