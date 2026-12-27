"""Offline cold-expert sidecar for one local affine Qwen3 MoE checkpoint.

A fixed little-endian header contains only geometry, a source digest and
ascending hot IDs for each layer. Cold IDs are implicit in ascending order.
Each layer stores gate/up/down, each as weight, scales, biases, with one
contiguous row per cold expert. A final SHA-256 covers header and payload.
Checksums detect mismatches and corruption. Use trusted local files only.
"""

from contextlib import ExitStack
import hashlib
import json
import mmap
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile

from ._expert_wire import LAYOUTS


_SHAPE = LAYOUTS[2]
_LAYERS = 48
_GROUP = 64
_BATCH = 8
_MAGIC = b"RAMOMIX1"
_PREFIX = struct.Struct("<8s8H32s")
_HEADER = 16384
_DIGEST = 32
_CHUNK = 4 * 1024**2
_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_FIELDS = ("weight", "scales", "biases")


def _options(bits, hot):
    if type(bits) is not int or bits not in (2, 3):
        raise ValueError("Choose 2 or 3 bits for cold experts.")
    if type(hot) is not int or not 1 <= hot < _SHAPE.count:
        raise ValueError("Keep at least one hot and one cold expert per layer.")


def _geometry():
    return _LAYERS, _SHAPE.count, _SHAPE.width, _SHAPE.inner, _SHAPE.top, _GROUP


def _fields(bits):
    # This order is shared with _ExpertBank. Keep 3-bit columns packed in
    # whole 32-bit words. Both input dimensions are divisible by 64.
    for proj in _PROJECTIONS:
        rows, cols = _SHAPE.inner, _SHAPE.width
        if proj == "down_proj":
            rows, cols = cols, rows
        for key in _FIELDS:
            packed = key == "weight"
            width = cols * bits // 32 if packed else cols // _GROUP
            yield proj, key, rows, width, rows * width * (4 if packed else 2)


def _json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key.")
            result[key] = value
        return result

    try:
        return json.loads(raw, object_pairs_hook=pairs)
    except (UnicodeError, RecursionError, json.JSONDecodeError):
        raise ValueError("Malformed local JSON.") from None


def _small(path):
    with path.open("rb") as f:
        data = f.read(1024**2 + 1)
    if len(data) > 1024**2:
        raise ValueError("Configuration or calibration file too large.")
    return data


def _select(frequencies, hot):
    if (type(frequencies) is not list or len(frequencies) != _LAYERS
            or any(type(row) is not list or len(row) != _SHAPE.count
                   or any(type(v) is not int or v < 0 for v in row) for row in frequencies)):
        raise ValueError("Expected one nonnegative integer frequency per layer and expert.")
    # Stable ties favor the lower global expert ID. No prompt or frequencies
    # are included in the exported file.
    return [sorted(sorted(range(_SHAPE.count), key=lambda i: -row[i])[:hot]) for row in frequencies]


def _hash_bytes(f, digest, length):
    while length:
        chunk = f.read(min(length, _CHUNK))
        if not chunk:
            raise ValueError("Truncated local weight file.")
        length -= len(chunk)
        digest.update(chunk)


def _size(f):
    info = os.fstat(f.fileno())
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Expected a regular local file.")
    return info.st_size


def _source(model, stack=None):
    raw = _small(model / "config.json")
    config = _json(raw)
    expected = dict(model_type="qwen3_moe", num_hidden_layers=_LAYERS, num_experts=_SHAPE.count,
                    num_experts_per_tok=_SHAPE.top, hidden_size=_SHAPE.width,
                    moe_intermediate_size=_SHAPE.inner)
    if not isinstance(config, dict) or any(config.get(k) != v or type(config.get(k)) is not type(v)
                                          for k, v in expected.items()):
        raise ValueError("Expected Qwen3-30B-A3B expert dimensions.")
    quant = config.get("quantization", config.get("quantization_config"))
    if (not isinstance(quant, dict) or quant.get("mode", "affine") != "affine"
            or quant.get("bits") != 4 or quant.get("group_size") != _GROUP
            or any("switch_mlp" in k for k in quant)):
        raise ValueError("Expected a group-64 affine 4-bit MLX checkpoint.")
    digest = hashlib.sha256(struct.pack("<Q", len(raw)) + raw)
    shards = sorted(model.glob("model*.safetensors"))
    if not shards:
        raise ValueError("Missing local model shards.")
    index = {}
    for path in shards:
        with path.open("rb") as f:
            size = _size(f)
            digest.update(struct.pack("<Q", size))
            _hash_bytes(f, digest, size)
            if stack is not None:
                data = stack.enter_context(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
                _index(data, index)
    return digest.digest(), index


def _index(data, index):
    size = int.from_bytes(data[:8], "little")
    if not 0 < size <= min(len(data) - 8, 100_000_000):
        raise ValueError("Invalid safetensors header length.")
    base = 8 + size
    fields = _json(data[8:base])
    if not isinstance(fields, dict):
        raise ValueError("Invalid safetensors header.")
    ranges = []
    for name, info in fields.items():
        if name == "__metadata__":
            continue
        offsets = info.get("data_offsets") if isinstance(info, dict) else None
        if (type(offsets) is not list or len(offsets) != 2 or any(type(i) is not int for i in offsets)
                or not 0 <= offsets[0] <= offsets[1] <= len(data) - base):
            raise ValueError("Invalid safetensors offsets.")
        ranges.append(tuple(offsets))
        if ".mlp.switch_mlp." in name:
            if name in index:
                raise ValueError("Duplicate expert tensor.")
            index[name] = data, base + offsets[0], info
    start = 0
    for a, b in sorted(ranges):
        if a != start:
            raise ValueError("Overlapping or missing safetensors ranges.")
        start = b
    if start != len(data) - base:
        raise ValueError("Unexpected safetensors payload length.")


def _validate(index):
    if len(index) != _LAYERS * 9:
        raise ValueError("Incomplete expert index.")
    for layer in range(_LAYERS):
        for proj, key, rows, width, n in _fields(4):
            name = f"model.layers.{layer}.mlp.switch_mlp.{proj}.{key}"
            if name not in index:
                raise ValueError("Missing expert tensor.")
            _, _, info = index[name]
            start, end = info["data_offsets"]
            if (info.get("shape") != [_SHAPE.count, rows, width]
                    or any(type(v) is not int for v in info["shape"])
                    or info.get("dtype") != ("U32" if key == "weight" else "BF16")
                    or end - start != _SHAPE.count * n):
                raise ValueError("Unexpected affine expert tensor layout.")


def _header(bits, hot, selected, digest):
    data = _PREFIX.pack(_MAGIC, *_geometry(), bits, hot, digest)
    return (data + b"".join(bytes(ids) for ids in selected)).ljust(_HEADER, b"\0")


class Mixed:
    """Validated read-only rows. The caller owns the optional read-ahead manager."""

    def __init__(self, path, model, advice=None):
        with Path(path).open("rb") as f:
            size = _size(f)
            header = f.read(_HEADER)
            if len(header) != _HEADER:
                raise ValueError("Truncated mixed expert header.")
            magic, *geometry, bits, hot, expected = _PREFIX.unpack_from(header)
            if magic != _MAGIC or tuple(geometry) != _geometry():
                raise ValueError("Unsupported mixed expert format or geometry.")
            _options(bits, hot)
            self.bits, self.hot, self.cold = bits, hot, _SHAPE.count - hot
            self.lookup = []
            at = _PREFIX.size
            for _ in range(_LAYERS):
                ids = header[at:at + hot]
                at += hot
                if list(ids) != sorted(set(ids)) or ids[-1] >= _SHAPE.count:
                    raise ValueError("Invalid hot expert IDs.")
                slots = [-1] * _SHAPE.count
                for pos, i in enumerate(i for i in range(_SHAPE.count) if i not in ids):
                    slots[i] = pos
                self.lookup.append(slots)
            sizes = [item[-1] for item in _fields(bits)]
            payload = sum(sizes) * self.cold * _LAYERS
            if any(header[at:]) or size != _HEADER + payload + _DIGEST:
                raise ValueError("Unexpected mixed expert file length or padding.")
            if _source(Path(model))[0] != expected:
                raise ValueError("Mixed weights were prepared for a different source.")
            digest = hashlib.sha256(header)
            _hash_bytes(f, digest, payload)
            if f.read(_DIGEST) != digest.digest() or f.read(1):
                raise ValueError("Mixed expert checksum mismatch.")
            self.source_digest = expected
            self.data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            if advice is not None:
                advice.register(self.data, f)
        self.spans = []
        offset = _HEADER
        for _ in range(_LAYERS):
            spans = []
            for n in sizes:
                spans.append((self.data, offset, n))
                offset += n * self.cold
            self.spans.append(spans)

    def close(self):
        self.data.close()


def _convert(mx, np, index, layer, proj, ids, bits):
    tensors = []
    for key in _FIELDS:
        name = f"model.layers.{layer}.mlp.switch_mlp.{proj}.{key}"
        data, offset, info = index[name]
        shape = info["shape"]
        raw = np.ndarray(shape, dtype="<u4" if key == "weight" else "<u2", buffer=data, offset=offset)
        part = mx.array(raw[ids])
        tensors.append(part if key == "weight" else part.view(mx.bfloat16))
    dense = mx.dequantize(*tensors, bits=4, group_size=_GROUP, mode="affine")
    result = mx.quantize(dense, bits=bits, group_size=_GROUP, mode="affine")
    valid = mx.all(mx.isfinite(dense)) & mx.all(mx.isfinite(result[1])) & mx.all(mx.isfinite(result[2]))
    mx.eval(*result, valid)
    if not valid.item():
        raise ValueError("Nonfinite expert weights.")
    return [np.asarray(t.view(mx.uint8)).tobytes() for t in result]


def _write(f, mx, np, index, selected, bits, hot, source):
    digest = hashlib.sha256()

    def emit(chunk):
        f.write(chunk)
        digest.update(chunk)

    emit(_header(bits, hot, selected, source))
    for layer, kept in enumerate(selected):
        cold = [i for i in range(_SHAPE.count) if i not in kept]
        for proj in _PROJECTIONS:
            # Write packed weights immediately. Hold only the smaller scale
            # and bias planes for one projection to keep file writes sequential.
            scales, biases = bytearray(), bytearray()
            for start in range(0, len(cold), _BATCH):
                ids = cold[start:start + _BATCH]
                w, s, b = _convert(mx, np, index, layer, proj, ids, bits)
                emit(w)
                scales.extend(s)
                biases.extend(b)
            emit(scales)
            emit(biases)
    if f.tell() != _HEADER + sum(t[-1] for t in _fields(bits)) * len(cold) * _LAYERS:
        raise ValueError("Unexpected mixed expert conversion size.")
    f.write(digest.digest())


def prepare_mixed(model, calibration, output, *, bits=3, hot=32, cpu=False, gpu=False):
    """Export a new file without changing the model or overwriting an existing file."""
    if cpu is not True or gpu is not True:
        raise ValueError("Explicit CPU and GPU consent is required.")
    _options(bits, hot)
    if sys.byteorder != "little":
        raise ValueError("Mixed conversion requires a little-endian MLX host.")
    model, output = Path(model), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a new output file.")
    selected = _select(_json(_small(Path(calibration))), hot)
    import mlx.core as mx
    import numpy as np

    with ExitStack() as stack:
        source, index = _source(model, stack)
        _validate(index)
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
            stack.callback(Path(tmp.name).unlink, missing_ok=True)
            _write(tmp, mx, np, index, selected, bits, hot, source)
        # A link publishes the complete file without replacing a concurrent writer.
        os.link(tmp.name, output)
    return output.stat().st_size
