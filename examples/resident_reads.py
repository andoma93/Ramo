"""Measure Native Metal expert copies from pre-touched synthetic Qwen3 pages.

Run with the installed SDK's python -I -B examples/resident_reads.py --readers 4.
Each row reports one batch size and policy. Times are wall-clock microseconds
per batch. The queued measurement waits immediately for the only worker, with
no competing inference. Handoff includes submission, scheduling and wakeup.
Native times include the binding and the synchronous join of all copy lanes.
No model, file advice, GPU inference or cache eviction is involved.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from importlib.metadata import version
from statistics import median
import sys
from time import perf_counter_ns


POLICIES = ("rows", "projections", "adaptive")
BATCHES = (1, 2, 4, 8)
WARMUPS = 6


def synthetic_bank():
    """Allocate eight complete 4-bit experts and eight shared destination slots."""
    import mlx.core as mx
    import numpy as np
    from ramo import _native
    from ramo._expert_wire import LAYOUTS

    layout = LAYOUTS[2]
    count = max(BATCHES)
    spans, tables, tensors = [], [], []
    for field, (_, key, shape, size) in enumerate(layout.tensors()):
        width = size // layout.count
        # Writing every source byte and destination slot faults them in before
        # the timer. Each expert in each plane has a distinct nonzero value.
        plane = b"".join(bytes([1 + field * count + i]) * width for i in range(count))
        spans.append((plane, 0, width))
        table = np.full((count, width), 255, dtype=np.uint8)
        tables.append(table)
        dtype = mx.uint32 if key == "weight" else mx.bfloat16
        tensors.append(mx.from_dlpack(table).view(dtype).reshape(count, *shape[1:]))
    bank = _native._load().Bank(spans, tables, tensors, count)

    def verify(fresh):
        source = {slot: expert for expert, slot in fresh.items()}
        for field, table in enumerate(tables):
            for slot, row in enumerate(table):
                expected = 1 + field * count + source[slot] if slot in source else 255
                if not (row == expected).all():
                    raise RuntimeError("Unexpected expert data. Discard these measurements.")
            table.fill(255)

    return bank.read, verify, layout.bank_bytes // layout.count


def native_time(read, fresh, lanes, projections):
    start = perf_counter_ns()
    read(fresh, lanes, False, projections)
    return perf_counter_ns() - start


def sample(pool, request, queued_first):
    """Measure equivalent inline and queued copies, alternating which is first."""
    if not queued_first:
        inline = native_time(*request)
    start = perf_counter_ns()
    native = pool.submit(native_time, *request).result()
    queued = perf_counter_ns() - start
    if queued_first:
        inline = native_time(*request)
    return inline, native, queued - native, queued


def summary(samples):
    result = {}
    for key, times in zip(("inline", "queued_native", "handoff", "queued"), zip(*samples), strict=True):
        result[key + "_p50_us"] = round(median(times) / 1000, 3)
        result[key + "_p95_us"] = round(sorted(times)[(95 * len(times) - 1) // 100] / 1000, 3)
    return result


def benchmark(iterations, readers):
    from ramo._resident import read_plan

    read, verify, row_bytes = synthetic_bank()
    sdk = version("ramo-sdk")
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="ramo-read") as pool:
        for misses in BATCHES:
            fresh = {i: misses - 1 - i for i in range(misses)}
            jobs = {p: (read, fresh, *read_plan(readers, p, misses)) for p in POLICIES}
            samples = {p: [] for p in POLICIES}
            for p in POLICIES:
                native_time(*jobs[p])
                verify(fresh)
            # Rotate policy order to balance position and alternate the two
            # timing paths. A complete balanced cycle takes six iterations.
            for step in range(-WARMUPS, iterations):
                offset = step % len(POLICIES)
                for p in POLICIES[offset:] + POLICIES[:offset]:
                    result = sample(pool, jobs[p], step % 2)
                    if step >= 0:
                        samples[p].append(result)
            verify(fresh)
            for p in POLICIES:
                _, _, lanes, projections = jobs[p]
                yield dict(sdk=sdk, readers=readers, read_policy=p, misses=misses, lanes=lanes,
                           projections=int(projections), copy_bytes=row_bytes * misses,
                           warmups=WARMUPS, iterations=iterations, **summary(samples[p]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=120,
                        help="Measured pairs per configuration. Multiples of six balance run order.")
    parser.add_argument("--readers", type=int, choices=(2, 4), default=4)
    args = parser.parse_args()
    if not 1 <= args.iterations <= 10000:
        parser.error("Choose between 1 and 10000 iterations.")
    rows = list(benchmark(args.iterations, args.readers))
    output = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator="\n")
    output.writeheader()
    output.writerows(rows)


if __name__ == "__main__":
    main()
