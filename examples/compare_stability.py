"""Merge matching expert_stability.py runs against the first run's token IDs."""

import argparse
import csv
from pathlib import Path
import re
import sys


def combine(runs):
    baseline = None
    expected = {}
    fields = None
    for label, rows in runs:
        if not rows or not re.fullmatch(r"[a-zA-Z0-9_-]+", label):
            raise ValueError("Provide nonempty CSVs named with short public labels.")
        if fields is None:
            fields = list(rows[0])
            if "comparable" in fields or "run" in fields:
                raise ValueError("Supply the raw benchmark files.")
        steps = [(r["case"], r["prompt"], r["prompt_tokens"]) for r in rows]
        if baseline is None:
            baseline = steps
        if steps != baseline:
            raise ValueError(f"{label} has a different schedule or prompt lengths.")
        for i, row in enumerate(rows):
            if (list(row) != fields or None in row or None in row.values()
                    or (row["sdk"], row["policy"]) != (rows[0]["sdk"], rows[0]["policy"])
                    or int(row["step"]) != i or int(row["tokens"]) < 2
                    or not re.fullmatch("[0-9a-f]{64}", row["token_sha256"])):
                raise ValueError(f"Invalid record in {label} at step {i}.")
            if row["pressure_before"] != "1" or row["pressure_after"] != "1":
                raise ValueError(f"Memory pressure in {label} at step {i}.")
            result = row["tokens"], row["token_sha256"]
            reference = expected.setdefault(row["prompt"], result)
            yield dict(run=label, comparable=int(result == reference), **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="Reference first, then matching schedules")
    parser.add_argument("--mark-mismatches", action="store_true",
                        help="Keep mismatched rows marked comparable=0 for inspection")
    args = parser.parse_args()
    if len(set(file.stem for file in args.files)) != len(args.files):
        parser.error("Choose distinct public file names. Stems become run labels.")
    runs = []
    for file in args.files:
        with file.open(newline="") as source:
            runs.append((file.stem, list(csv.DictReader(source))))
    try:
        rows = list(combine(runs))
    except (ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    mismatches = [row for row in rows if not row["comparable"]]
    for row in mismatches:
        print(f"Output mismatch in {row['run']} at step {row['step']}.", file=sys.stderr)
    if mismatches and not args.mark_mismatches:
        parser.error("Token IDs differ. Exclude mismatched rows from comparisons.")
    writer = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
