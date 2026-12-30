"""Verify DeepSeek V2 Lite BF16, then test generation or pack routed experts on Linux, Python 3.11+."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import stat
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


def check_predictions(exchange, index):
    prompt, expected = CASES[index]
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
    print(f"Case {index} matched {len(prompt)+7} positions, 8 greedy tokens. "
          f"First token {first-begin:.2f} s, decode {7/(end-first):.3f} tokens/s.", flush=True)


def verify(helper, files, indices):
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

            for position, index in enumerate(indices):
                skip = len(CASES[index][0]) - 1
                if position == 0:
                    exchange(struct.pack("<BBBHH", 4, 0, 27, 512, skip), 1)
                    if len(indices) > 1:
                        # Exercise both bounds and consecutive resets before any token.
                        for count in (447, 0, skip):
                            exchange(struct.pack("<BH", 0x52, count), 1)
                else:
                    exchange(struct.pack("<BH", 0x52, skip), 1)
                    print("Reset acknowledged by the same helper.", flush=True)
                check_predictions(exchange, index)
            send.close()
            _, status = os.waitpid(pid, 0)
            pid = None
            if status != 0:
                raise RuntimeError("Unexpected helper exit")
        finally:
            if pid is not None:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)


def q4_destination(checkpoint):
    raw = os.environ.get("RAMO_DEEPSEEK_Q4_DIR", "")
    directory = Path(raw)
    if str(directory.resolve()) != raw or directory.is_relative_to(checkpoint.resolve()):
        raise ValueError("Set RAMO_DEEPSEEK_Q4_DIR to an absolute, separate private directory")
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise ValueError("The provider must own the Q4 directory with mode 0700")
    output = directory / "deepseek.q4"
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a new directory to avoid replacing deepseek.q4")
    if shutil.disk_usage(directory).free < 8_996_782_080 + (5 << 30):
        raise ValueError("The Q4 file needs 8.38 GiB plus 5 GiB free")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--helper", type=Path)
    mode.add_argument("--pack-q4", type=Path, metavar="CONVERTER",
                      help="Create deepseek.q4 in RAMO_DEEPSEEK_Q4_DIR using the local ramo-pack-q4 executable.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--case", type=int, choices=range(len(CASES)))
    parser.add_argument("--reset", action="store_true",
                        help="Run the selected cases in one helper and repeat the first after reset.")
    args = parser.parse_args()
    if args.pack_q4 and (args.case is not None or args.reset):
        parser.error("--case and --reset require --helper")
    if args.pack_q4:
        output = q4_destination(args.checkpoint)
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
        if args.pack_q4:
            # Keep the verified descriptors open. The converter reads them
            # with pread, independently of the hash pass and path changes.
            converter = args.pack_q4.resolve(strict=True)
            actions = [(os.POSIX_SPAWN_DUP2, f.fileno(), i) for i, f in enumerate(files, 3)]
            pid = os.posix_spawn(converter, [converter, output], {}, file_actions=actions)
            if os.waitpid(pid, 0)[1] != 0:
                raise RuntimeError("Could not pack DeepSeek routed experts")
            print("Created deepseek.q4. Ramo verifies the output before inference.")
            return
        indices = list(range(len(CASES))) if args.case is None else [args.case]
        if args.reset:
            verify(args.helper.resolve(), files, indices + indices[:1])
        else:
            for index in indices:
                verify(args.helper.resolve(), files, [index])


if __name__ == "__main__":
    main()
