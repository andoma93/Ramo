"""Measure one local and one physical placement in both orders.

Use the same explicit sharing flags as parallel_banks.py. Each run starts in
a fresh process. Output contains measurements only, never the command line.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parallel_banks as bench
from qualify_cluster import qualify


def measure(flags):
    tool = Path(__file__).with_name("parallel_banks.py")
    started = time.monotonic()
    child = subprocess.run([sys.executable, "-I", "-B", str(tool), *flags],
                           stdout=subprocess.PIPE, text=True)
    if child.returncode:
        raise ValueError("Incomplete trial. No calibration produced.")
    elapsed = time.monotonic() - started
    record = json.loads(child.stdout)
    record["process_s"] = elapsed
    return record


def compare(local_mode, flags):
    args = bench.options(flags)
    if (args.mode not in bench.REMOTE or args.helper or not args.require_transport
            or args.calibration or args.control or args.candidate):
        raise ValueError("Choose an explicit physical mode and a required transport.")
    control = ["--model", str(args.model), "--mode", local_mode, "--cpu", "--gpu",
               "--cache-mib", str(args.cache_mib)]
    runs = []
    for index, commands in enumerate((control, flags, flags, control), 1):
        print(f"Starting trial {index}/4", file=sys.stderr, flush=True)
        record = measure(commands)
        bench.check_run(record, args.cache_mib)
        if record["name"] != (local_mode if index in (1, 4) else args.mode):
            raise ValueError("Unexpected placement.")
        runs.append(record)
    verdict = qualify(*runs, transport=args.require_transport)
    return dict(runs=runs, verdict=verdict)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--against", choices=("local", "grouped"), required=True)
    args, flags = parser.parse_known_args()
    try:
        result = compare(args.against, flags)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error) if type(error) is ValueError else "Check the selected trial and trusted files.")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
