"""Offline DeepSeek V2 Lite BF16 full-model regression on Linux, Python 3.11+."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import signal
import struct
import time


# The public prompts from macOS/Tests/VulkanReference.py and eight greedy
# predictions per prompt from the pinned Metal checkpoint.
CASES = (
    ((100000, 5726, 25, 37727, 185, 185, 77398, 25),
     (37727, 0, 1724, 481, 304, 1345, 340, 3571)),
    ((100000, 5726, 25, 2461, 487, 82, 207, 19, 16, 10, 16, 30, 243, 10044, 226, 102,
      350, 222, 10044, 227, 119, 207, 610, 109, 4865, 185, 185, 77398, 25),
     (207, 19, 16, 919, 207, 16, 403, 207)),
    ((100000, 5726, 25, 58861, 6, 51, 3070, 13, 188, 185, 184, 26506, 587, 300, 948,
      226, 948, 227, 18, 13, 185, 185, 77398, 25),
     (207, 8629, 39931, 71356, 16108, 573, 25465, 19304)),
)


def verify(helper, files, index):
    prompt, expected = CASES[index]
    with ExitStack() as stack:
        def pipe():
            r, w = os.pipe()
            return stack.enter_context(os.fdopen(r, "rb")), stack.enter_context(os.fdopen(w, "wb"))

        incoming, send = pipe()
        receive, outgoing = pipe()
        actions = [(os.POSIX_SPAWN_DUP2, incoming.fileno(), 0), (os.POSIX_SPAWN_DUP2, outgoing.fileno(), 1)]
        actions.extend((os.POSIX_SPAWN_DUP2, f.fileno(), i) for i, f in enumerate(files, 3))
        pid = os.posix_spawn(helper, [helper, "--agent-model"],
                             {"MESA_SHADER_CACHE_DISABLE": "true"}, file_actions=actions)
        try:
            incoming.close()
            outgoing.close()

            def exchange(body, size):
                send.write(struct.pack("<I", len(body)) + body)
                send.flush()
                if receive.read(5) != struct.pack("<IB", size, 1):
                    raise ValueError("Invalid Vulkan response")
                return receive.read(size-1)

            exchange(struct.pack("<BBBHH", 4, 0, 27, 512, len(prompt)-1), 1)
            begin = time.monotonic()
            token = None
            for i, want in enumerate((0xffffffff,) * (len(prompt)-1) + expected):
                value = prompt[i] if i < len(prompt) else token
                token, = struct.unpack("<I", exchange(struct.pack("<I", value), 5))
                if token != want:
                    raise ValueError(f"Case {index}, position {i} differs from Metal")
                if i == len(prompt)-1:
                    first = time.monotonic()
            end = time.monotonic()
            send.close()
            _, status = os.waitpid(pid, 0)
            pid = None
            if status != 0:
                raise RuntimeError("Unexpected helper exit")
            print(f"Case {index} matched {len(prompt)+7} positions, 8 greedy tokens. "
                  f"First token {first-begin:.2f} s, decode {7/(end-first):.3f} tokens/s.", flush=True)
        finally:
            if pid is not None:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helper", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--case", type=int, choices=range(len(CASES)))
    args = parser.parse_args()
    manifest = Path(__file__).resolve().parents[1] / "agent/modelstore/manifest.json"
    model = next(m for m in json.loads(manifest.read_bytes())["models"] if m["id"] == "deepseek-v2-lite-chat-bf16")
    with ExitStack() as stack:
        files = []
        for item in model["files"]:
            f = stack.enter_context((args.checkpoint / item["name"]).open("rb"))
            if (os.fstat(f.fileno()).st_size != item["size"] or
                    hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]):
                raise ValueError("Checkpoint does not match the catalog")
            if item["name"].endswith(".safetensors"):
                files.append(f)
        if len(files) != 4:
            raise ValueError("Expected four shards")
        print("Verified local DeepSeek checkpoint.", flush=True)
        for index in range(len(CASES)) if args.case is None else [args.case]:
            verify(args.helper.resolve(), files, index)


if __name__ == "__main__":
    main()
