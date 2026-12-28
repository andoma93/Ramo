"""One MLX owner and one serialized bank connection for independent requests."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import threading
import time


class BankQueue:
    """Open, use and close a single grant on its original SDK thread.

    Only frozen request bytes go to the background evaluator. The owner
    materializes every activation and merges returned BF16 data into MLX.
    """

    def __init__(self, executor, lease, owner):
        self._executor, self._lease, self._owner = executor, lease, owner
        self.exchanges = []
        self._failed = False

    @classmethod
    @contextmanager
    def open(cls, factory):
        def start():
            context = factory()
            return context, context.__enter__(), threading.current_thread()

        with ThreadPoolExecutor(1, thread_name_prefix="ramo-bank") as executor:
            context, lease, owner = executor.submit(start).result()
            queue = cls(executor, lease, owner)
            try:
                yield queue
            except BaseException as error:
                executor.submit(context.__exit__, type(error), error, error.__traceback__).result()
                raise
            else:
                executor.submit(context.__exit__, None, None, None).result()

    def status(self):
        return self._executor.submit(self._lease.status).result()

    def close(self):
        self._executor.submit(self._lease.close).result()

    def _call(self, op, **fields):
        # Upload and release are synchronous, and run outside of evaluation.
        if threading.current_thread() is self._owner:
            return self._lease._call(op, **fields)
        return self._executor.submit(self._lease._call, op, **fields).result()

    def submit(self, evaluate, request):
        def run():
            if self._failed:
                raise RuntimeError("The previous bank call failed.")
            start = time.monotonic_ns()
            try:
                result = evaluate(*request)
            except BaseException:
                self._failed = True
                raise
            self.exchanges.append((start, time.monotonic_ns()))
            return result
        return self._executor.submit(run)

    def drain(self):
        # A failed owner must still wait for admitted work before releasing
        # the bank. The next request cannot begin until the previous one ends.
        self._executor.submit(lambda: None).result()


def pipeline(tasks, begin, finish):
    """Keep up to two independent sequences active, one operation each."""
    if not 1 <= len(tasks) <= 2:
        raise ValueError("Provide one or two independent sequences.")
    pending = deque((task, begin(task)) for task in tasks)
    while pending:
        task, state = pending.popleft()
        if not finish(task, state):
            pending.append((task, begin(task)))


def overlap_ns(activity, exchanges):
    """Intersect two sorted sets of internally disjoint wall intervals."""
    i = j = total = 0
    while i < len(activity) and j < len(exchanges):
        a, b = activity[i]
        c, d = exchanges[j]
        total += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return total
