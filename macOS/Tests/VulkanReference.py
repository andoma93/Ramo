"""Generate private Linux reference files on Metal using a local pinned model."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

from LargeStageTests import worker


# Public test questions from the DeepSeek reference tokenizer regression.
CASES = (
    (100000, 5726, 25, 37727, 185, 185, 77398, 25),
    (100000, 5726, 25, 2461, 487, 82, 207, 19, 16, 10, 16, 30, 243, 10044, 226, 102,
     350, 222, 10044, 227, 119, 207, 610, 109, 4865, 185, 185, 77398, 25),
    (100000, 5726, 25, 58861, 6, 51, 3070, 13, 188, 185, 184, 26506, 587, 300, 948,
     226, 948, 227, 18, 13, 185, 185, 77398, 25),
)


def reference(helper, shards, ids, path):
    with worker(helper, shards) as prefix, worker(helper, shards) as suffix, \
            path.with_suffix(".input").open("xb") as inputs, path.with_suffix(".expected").open("xb") as expected:
        def record(body, length):
            inputs.write(struct.pack("<I", len(body)) + body)
            result = suffix(body, length)
            expected.write(struct.pack("<IB", length, 1) + result)
            return result

        prefix(struct.pack("<BBBH", 4, 0, 23, 512), 1)
        record(struct.pack("<BBBHH", 4, 23, 27, 512, len(ids)-1), 1)
        tokens = list(ids)
        for i in range(len(ids)+7):
            hidden = prefix(struct.pack("<I", tokens[i]), 4097)
            token, = struct.unpack("<I", record(hidden, 5))
            if i+1 < len(ids):
                if token != 0xffffffff:
                    raise RuntimeError("Unexpected prompt prediction")
            else:
                if token >= 102400:
                    raise RuntimeError("Invalid generated token")
                tokens.append(token)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helper", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = Path(__file__).resolve().parents[2] / "agent/modelstore/manifest.json"
    files = next(x["files"] for x in json.loads(manifest.read_bytes())["models"]
                 if x["id"] == "deepseek-v2-lite-chat-bf16")
    shards = []
    for item in files:
        if item["name"].endswith(".safetensors"):
            path = args.checkpoint / item["name"]
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]:
                    raise ValueError("Unexpected DeepSeek shard")
            shards.append(path)
    args.out.mkdir(mode=0o700)
    for i, ids in enumerate(CASES):
        reference(args.helper.resolve(), shards, ids, args.out / f"case{i}")
        print(f"Case {i} recorded {len(ids)+7} positions")


if __name__ == "__main__":
    main()
