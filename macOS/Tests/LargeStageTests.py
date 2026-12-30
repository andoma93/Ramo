"""Offline developer test for --large-stage on Apple silicon and APFS.

Use MLX 0.33.0, mlx-lm 0.32.2 and NumPy. Example from the repository root:

    python3 macOS/Tests/LargeStageTests.py --helper "$RAMO_TEST_EXPERT" \
        --qwen "$QWEN_8BIT" --deepseek "$DEEPSEEK_BF16"

Pass one or both local checkpoint directories. Only config.json and the
safetensors headers are read. The exact JSON header bytes saved separately
as <shard>.head (without the length field) also work. Test tensors are
generated in temporary sparse files. No downloads or checkpoint code.

For the sandboxed Q4 worker only, add --packed-only to the DeepSeek
invocation. It needs only the Python standard library. Use --packed-window
to also run 448 prompt and 512 reply tokens through the entire model.
"""

import argparse
import hashlib
import json
import os
import signal
import struct
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def raw(tensor):
    return memoryview(np.asarray(mx.contiguous(tensor).view(mx.uint16))).cast("B")


def reset(skip=0):
    return struct.pack("<BH", 0x52, skip)


class Fixture:
    """Retain the production header and shard sizes but no production weights."""

    def __init__(self, source, scratch, model_id):
        manifest = Path(__file__).resolve().parents[2] / "agent/modelstore/manifest.json"
        models = json.loads(manifest.read_bytes())["models"]
        entry = next(item for item in models if item["id"] == model_id)
        files = {f["name"]: f for f in entry["files"]}
        config = (source / "config.json").read_bytes()
        check(hashlib.sha256(config).hexdigest() == files["config.json"]["sha256"], "Unexpected config")
        self.config = json.loads(config)
        self.shards = []
        self.tensors = {}
        for name, file in sorted(files.items()):
            if not name.endswith(".safetensors"):
                continue
            if (source / name).is_file():
                with (source / name).open("rb") as stream:
                    size, = struct.unpack("<Q", stream.read(8))
                    check(0 < size <= 1 << 20, "Unexpected header length")
                    header = stream.read(size)
                    check(len(header) == size, "Truncated header")
            else:
                header = (source / (name + ".head")).read_bytes()
                check(0 < len(header) <= 1 << 20, "Unexpected header length")
            path = scratch / name
            with path.open("xb") as stream:
                stream.write(struct.pack("<Q", len(header)))
                stream.write(header)
                stream.truncate(file["size"])
            self.shards.append(path)
            for key, tensor in json.loads(header).items():
                if key == "__metadata__":
                    continue
                start, end = tensor["data_offsets"]
                check(0 <= start < end <= file["size"] - len(header) - 8, "Unexpected offsets")
                self.tensors[key] = (path, start + len(header) + 8, end - start, tensor["shape"])

    def write(self, name, data, row=None):
        path, pos, size, shape = self.tensors[name]
        if row is not None:
            check(0 <= row < shape[0] and size % shape[0] == 0, "Invalid synthetic row")
            size //= shape[0]
            pos += row * size
        check(len(data) == size, "Wrong tensor size for " + name)
        with path.open("r+b") as stream:
            stream.seek(pos)
            stream.write(data)


@contextmanager
def worker(helper, paths, reject=False, *, packed=False):
    """Match the agent's read-only ExtraFiles ordering even if MLX holds FDs."""
    with ExitStack() as stack:
        def pipe():
            r, w = os.pipe()
            return stack.enter_context(os.fdopen(r, "rb")), stack.enter_context(os.fdopen(w, "wb"))

        incoming, send = pipe()
        receive, outgoing = pipe()
        sources = [incoming, outgoing] + [stack.enter_context(path.open("rb")) for path in paths]
        destinations = [0, 1, *range(3, 3 + len(paths))]
        actions = [(os.POSIX_SPAWN_DUP2, src.fileno(), dst) for src, dst in zip(sources, destinations)]
        mode = "--large-stage-q4" if packed else "--large-stage"
        child = os.posix_spawn(helper, [helper, mode], {}, file_actions=actions)
        incoming.close()
        outgoing.close()
        try:
            def exchange(body, size, *, truncated=False):
                send.write(struct.pack("<I", len(body)) + (body[:-1] if truncated else body))
                send.flush()
                if truncated:
                    send.close()
                if not size:
                    check(receive.read(1) == b"", "Bad request was accepted")
                    return
                check(receive.read(4) == struct.pack("<I", size), "Invalid response length")
                data = receive.read(size)
                check(len(data) == size and data[:1] == b"\x01", "Invalid response body")
                return data[1:]

            yield exchange
            send.close()
            _, status = os.waitpid(child, 0)
            child = None
            check(os.waitstatus_to_exitcode(status) == int(reject), "Unexpected helper exit")
        finally:
            if child is not None:
                os.kill(child, signal.SIGKILL)
                os.waitpid(child, 0)


def packed_deepseek(helper, fixture, full_window=False):
    # Keep the original file order and all sizes. The synthetic zero blocks
    # must leave the same residual as the zero BF16 experts.
    sidecar = fixture.shards[0].parent / "deepseek.q4"
    with sidecar.open("xb") as stream:
        stream.truncate(26 * 64 * 3 * 1408 * 2048 // 32 * 20)
    paths = fixture.shards + [sidecar]
    ready = struct.pack("<BBBH", 4, 0, 27, 1024)
    token = struct.pack("<I", 42)
    if full_window:
        with worker(helper, paths, True, packed=True) as child:
            child(ready + struct.pack("<H", 447), 1)
            for position in range(447 + 512):
                expected = bytes([255]) * 4 if position < 447 else token
                check(child(bytes(4), 5) == expected, f"Wrong Q4 result at {position}")
            child(bytes(4), 0)  # Reject a 513th prediction even with unused KV rows.
    with worker(helper, paths, packed=True) as child:
        child(ready, 1)
        child(reset(447), 1)
        child(reset(1), 1)
        check(child(bytes(4), 5) == bytes([255]) * 4, "Q4 ignored skip")
        check(child(bytes(4), 5) == token, "Wrong Q4 token")
        child(reset(), 1)
        check(child(bytes(4), 5) == token, "Wrong Q4 token after reset")
    for config in [struct.pack("<BBBH", 4, 0, 27, 512), struct.pack("<BBBH", 4, 1, 27, 1024),
                   struct.pack("<BBBH", 4, 0, 26, 1024), ready + struct.pack("<H", 448)]:
        with worker(helper, paths, True, packed=True) as child:
            child(config, 0)
    with worker(helper, paths, True, packed=True) as child:
        child(ready, 1)
        child(reset(448), 0)
    with worker(helper, fixture.shards, True, packed=True) as child:
        child(ready, 0)
    with sidecar.open("wb") as stream:
        stream.truncate(64)
    with worker(helper, paths, True, packed=True) as child:
        child(ready, 0)


def identity_fixture(fixture, model):
    # All zero layers preserve the residual. Only logit 42 is positive.
    part = ".biases" if model == 3 else ".weight"
    ones = b"\x80\x3f" * 2048
    row = ones[:64] if model == 3 else ones
    fixture.write("model.embed_tokens" + part, row, 0)
    fixture.write("model.norm.weight", ones)
    fixture.write("lm_head" + part, row, 42)
    return ones


def exercise(helper, fixture, model):
    layers = fixture.config["num_hidden_layers"]
    split = (layers * 3 + 2) // 5

    def request(begin, end, count=2):
        return struct.pack("<BBBH", model, begin, end, count)

    ones = identity_fixture(fixture, model)
    if model == 4:
        packed_deepseek(helper, fixture)
    token = struct.pack("<I", 42)
    with worker(helper, fixture.shards) as whole:
        whole(request(0, layers, 511), 1)
        # A helper can be returned unused and then checked out again.
        whole(reset(447), 1)
        whole(reset(), 1)
        check(whole(bytes(4), 5) == token, "Wrong full-stage token")
        # A four-byte token whose low byte matches the opcode remains a token.
        check(whole(struct.pack("<I", 0x52), 5) == bytes(4), "Reset confused with token ID")
    with worker(helper, fixture.shards) as prefix, worker(helper, fixture.shards, True) as suffix:
        prefix(request(0, split, 64), 1)
        suffix(request(split, layers, 65), 1)
        hidden = prefix(bytes(4), 4097)
        check(hidden == ones and suffix(hidden, 5) == token, "Wrong split-stage output")
        prefix(reset(), 1)
        suffix(reset(1), 1)
        check(prefix(bytes(4), 4097) == hidden, "Warm prefix changed the hidden row")
        check(suffix(hidden, 5) == b"\xff" * 4, "Warm suffix ignored skip")
        check(suffix(hidden, 5) == token, "Warm suffix changed the token")
        suffix(b"\xc0\x7f" + hidden[2:], 0)
    skip = struct.pack("<H", 1)
    with worker(helper, fixture.shards) as agent:
        agent(request(0, layers) + skip, 1)
        check(agent(bytes(4), 5) == bytes([255]) * 4, "Expected skipped full-model logits")
        check(agent(bytes(4), 5) == token, "Wrong agent response after prompt")
    suffix = request(split, layers)
    for invalid in [request(0, layers, 513), request(1, layers - 1), request(0, layers + 1),
                    request(0, split) + skip, request(0, layers, 1) + skip, suffix + bytes(2),
                    suffix + struct.pack("<H", 2), suffix + struct.pack("<H", 65535)]:
        with worker(helper, fixture.shards, True) as child:
            child(invalid, 0)
    with worker(helper, fixture.shards[::-1], True) as child:
        child(request(0, layers), 0)
    with worker(helper, fixture.shards, True) as child:
        child(request(0, 1), 1)
        child(struct.pack("<I", fixture.config["vocab_size"]), 0)
    prefix = request(0, 1, 512)
    for config, invalid in [
        (prefix, b""), (prefix, b"\x52"), (prefix, reset()[:2]), (prefix, reset() + bytes(2)),
        (prefix, b"\x53\x00\x00"), (prefix, reset(1)),
        (request(0, 1, 63), reset()), (request(0, layers, 64), reset(1)),
        (request(0, layers, 512), reset(448)), (request(split, layers, 512), reset(65535)),
        (request(split, layers, 512), reset() + bytes(1)),
    ]:
        with worker(helper, fixture.shards, True) as child:
            child(config, 1)
            child(invalid, 0)
    with worker(helper, fixture.shards, True) as child:
        child(prefix, 1)
        child(reset(), 0, truncated=True)
    with worker(helper, fixture.shards, True) as child:
        child(reset(), 0)  # Reset is never a substitute for stage initialization.


def prompt_cache(helper, fixture, model):
    # Positive random value and output projections make the all-zero last
    # input select token 42 only if earlier positive rows populated the KV.
    layers = fixture.config["num_hidden_layers"]
    base = f"model.layers.{layers - 1}."
    ones = b"\x80\x3f" * 2048
    zeros = bytes(4096)
    fixture.write(base + "input_layernorm.weight", ones)
    if model == 3:
        projections = [("v_proj.biases", 2048), ("o_proj.biases", 4096)]
    else:
        fixture.write(base + "self_attn.kv_a_layernorm.weight", ones[:1024])
        projections = [("kv_a_proj_with_mqa.weight", 2048), ("kv_b_proj.weight", 512), ("o_proj.weight", 2048)]
    for name, width in projections:
        key = base + "self_attn." + name
        shape = fixture.tensors[key][-1]
        weights = mx.random.uniform(low=0, high=2 / width, shape=shape).astype(mx.bfloat16)
        fixture.write(key, raw(weights))

    config = struct.pack("<BBBH", model, layers - 1, layers, 66)
    with worker(helper, fixture.shards) as control:
        control(config, 1)
        check(control(zeros, 5) == bytes(4), "Unexpected empty-cache token")
    with worker(helper, fixture.shards) as control, worker(helper, fixture.shards) as skipped:
        control(config, 1)
        skipped(config + struct.pack("<H", 2), 1)
        for i, row in enumerate((ones, zeros, zeros, zeros)):
            token = control(row, 5)
            check(token == struct.pack("<I", 42), "Missing prior token in reference cache")
            expected = bytes([255]) * 4 if i < 2 else token
            check(skipped(row, 5) == expected, "Skipped prediction changed the next token")
        skipped(reset(), 1)
        check(skipped(zeros, 5) == bytes(4), "Suffix reused the previous sequence's KV")
        skipped(reset(2), 1)
        for i, row in enumerate((ones, zeros, zeros)):
            expected = b"\xff" * 4 if i < 2 else token
            check(skipped(row, 5) == expected, "Warm suffix failed to rebuild prompt KV")

    with worker(helper, fixture.shards) as full:
        full(struct.pack("<BBBH", model, 0, layers, 512), 1)
        zero_input = struct.pack("<I", 1)
        cold = full(zero_input, 5)
        check(cold == bytes(4), "Unexpected cold token")
        full(reset(1), 1)
        check(full(bytes(4), 5) == b"\xff" * 4, "Warm full model ignored skip")
        check(full(zero_input, 5) == struct.pack("<I", 42), "Warm full model missed its prompt")
        full(reset(), 1)
        check(full(zero_input, 5) == cold, "Full model leaked prior KV into the next prompt")


def parity(helper, fixture, model, steps):
    """Compare every BF16 component, including attention at nonzero offsets."""
    qwen = model == 3
    module = qwen3_moe if qwen else deepseek_v2
    decoder = qwen3_moe.Qwen3MoeDecoderLayer if qwen else deepseek_v2.DeepseekV2DecoderLayer
    args = module.ModelArgs.from_dict(fixture.config)
    inputs = mx.random.normal((steps, 2048)).astype(mx.bfloat16)
    if qwen:
        packed = mx.quantize(inputs, group_size=64, bits=8)
        parts = zip(("weight", "scales", "biases"), packed)
        inputs = mx.dequantize(*packed, group_size=64, bits=8)
    else:
        parts = [("weight", inputs)]
    for suffix, plane in parts:
        for i in range(steps):
            fixture.write("model.embed_tokens." + suffix, raw(plane[i]), i + 1)

    layers = []
    # The first DeepSeek layer is dense. Include the next layer for its
    # routed and shared experts. Qwen uses routed experts from layer zero.
    for index in range(1 if qwen else 2):
        layer = decoder(args, index)
        layer.set_dtype(mx.bfloat16)
        if qwen:
            nn.quantize(layer, bits=8, group_size=64)
        for name, value in tree_flatten(layer.parameters()):
            key = f"model.layers.{index}.{name}"
            mx.eval(value)
            if not qwen and "switch_mlp" in key:
                for expert in range(args.n_routed_experts):
                    fixture.write(key.replace("switch_mlp", f"experts.{expert}"), raw(value[expert]))
            else:
                fixture.write(key, raw(value))
        layers.append((layer, KVCache()))

    reference = []
    with worker(helper, fixture.shards, True) as child:
        child(struct.pack("<BBBH", model, 0, len(layers), steps), 1)
        for i in range(steps):
            x = inputs[None, i, None, :]
            for layer, cache in layers:
                x = layer(x, cache=cache)
            got = child(struct.pack("<I", i + 1), 4097)
            check(got == raw(x), f"BF16 mismatch at token {i}")
            if i < 3:
                reference.append(got)
        child(bytes(4), 0)  # Reject a step past the negotiated context.
    # Prime a different route, then reconstruct the original prefix. Check
    # every byte, including routing order, as resident expert slots are reused.
    with worker(helper, fixture.shards) as warm:
        warm(struct.pack("<BBBH", model, 0, len(layers), 512), 1)
        warm(bytes(4), 4097)
        for _ in range(2):
            warm(reset(), 1)
            for i, expected in enumerate(reference):
                got = warm(struct.pack("<I", i + 1), 4097)
                check(got == expected, f"Warm BF16 mismatch at token {i}")


def main():
    global mx, nn, np, tree_flatten, deepseek_v2, qwen3_moe, KVCache
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helper", type=Path, required=True)
    parser.add_argument("--qwen", type=Path)
    parser.add_argument("--deepseek", type=Path)
    parser.add_argument("--steps", type=int, default=512)
    packed = parser.add_mutually_exclusive_group()
    packed.add_argument("--packed-only", action="store_true", help="Run the DeepSeek Q4 frame checks only.")
    packed.add_argument("--packed-window", action="store_true", help="Include the complete 959-step Q4 window.")
    args = parser.parse_args()
    if not (args.qwen or args.deepseek) or not 1 <= args.steps <= 512:
        parser.error("Choose at least one checkpoint and 1 to 512 positions")
    helper = str(args.helper.resolve(strict=True))
    if args.packed_only or args.packed_window:
        if not args.deepseek or args.qwen:
            parser.error("Choose only the DeepSeek checkpoint for Q4 checks")
        if args.packed_window:
            signal.alarm(1200)
        with tempfile.TemporaryDirectory() as scratch:
            fixture = Fixture(args.deepseek, Path(scratch), "deepseek-v2-lite-chat-bf16")
            identity_fixture(fixture, 4)
            packed_deepseek(helper, fixture, args.packed_window)
        print("DeepSeek Q4 passed full-stage frames, reset and input limits")
        return

    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from mlx.utils import tree_flatten
    from mlx_lm.models import deepseek_v2, qwen3_moe
    from mlx_lm.models.cache import KVCache

    mx.set_cache_limit(32 << 20)
    for model, source, name in [(3, args.qwen, "qwen3-30b-a3b-instruct-2507-8bit"),
                                (4, args.deepseek, "deepseek-v2-lite-chat-bf16")]:
        if not source:
            continue
        mx.random.seed(123)
        with tempfile.TemporaryDirectory() as scratch:
            fixture = Fixture(source, Path(scratch), name)
            exercise(helper, fixture, model)
            prompt_cache(helper, fixture, model)
            parity(helper, fixture, model, args.steps)
            print(f"{name} passed cold and warm split and full stages and {args.steps} BF16 positions")


def timeout(*_):
    raise TimeoutError("Stage test timed out")


if __name__ == "__main__":
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(300)
    main()
