"""Lossless local Qwen3 expert pack. No model execution or tensor conversion.

A 16 KiB little-endian header identifies the geometry and source checkpoint.
Rows follow in layer order, then expert ID. Each row stores gate, up and down
projections, each as weight, scales, biases. The trailing SHA-256 covers both
header and payload. Use trusted, immutable local inputs throughout conversion
and inference. The digest checks consistency, not publisher identity.
"""

from contextlib import ExitStack
import hashlib
import mmap
import os
from pathlib import Path
import shutil
import struct
import tempfile

from . import _mixed


_MAGIC = b"RAMOPK01"
_PREFIX = struct.Struct("<8s7HI32s")
_HEADER = 16_384
_DIGEST = 32


def _row_bytes():
    return sum(field[-1] for field in _mixed._fields(4))


def _payload_bytes():
    return _mixed._LAYERS * _mixed._SHAPE.count * _row_bytes()


def _header(source):
    raw = _PREFIX.pack(_MAGIC, *_mixed._geometry(), 4, _row_bytes(), source)
    return raw.ljust(_HEADER, b"\0")


def _write(f, source, index):
    digest = hashlib.sha256()

    def emit(chunk):
        if f.write(chunk) != len(chunk):
            raise OSError("Short write while preparing packed experts.")
        digest.update(chunk)

    emit(_header(source))
    for layer in range(_mixed._LAYERS):
        planes = []
        for proj, key, _, _, width in _mixed._fields(4):
            name = f"model.layers.{layer}.mlp.switch_mlp.{proj}.{key}"
            data, offset, _ = index[name]
            planes.append((data, offset, width))
        for expert in range(_mixed._SHAPE.count):
            for data, offset, width in planes:
                start = offset + expert * width
                # Release each export even on I/O failure before closing the maps.
                with memoryview(data)[start:start + width] as row:
                    if len(row) != width:
                        raise ValueError("Incomplete expert field.")
                    emit(row)
    if f.tell() != _HEADER + _payload_bytes():
        raise ValueError("Unexpected packed expert size.")
    if f.write(digest.digest()) != _DIGEST:
        raise OSError("Short write while finishing packed experts.")


def prepare_packed(model, output, *, cpu=False):
    """Copy the original bytes into a new private pack. Return the file length."""
    if cpu is not True:
        raise ValueError("Explicit CPU consent is required.")
    model, output = Path(model), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a new output file.")
    if output.suffix != ".ramopack":
        raise ValueError("Choose a new .ramopack file.")
    length = _HEADER + _payload_bytes() + _DIGEST
    if shutil.disk_usage(output.parent).free < length:
        raise OSError("Insufficient free space for packed experts.")
    with ExitStack() as stack:
        source, index = _mixed._source(model, stack)
        _mixed._validate(index)
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
            stack.callback(Path(tmp.name).unlink, missing_ok=True)
            _write(tmp, source, index)
            tmp.flush()
            os.fsync(tmp.fileno())
        # Publish only the finished file. A concurrent creator keeps its file.
        os.link(tmp.name, output)
    return length


class Packed:
    """Read-only expert rows. The caller owns the optional read-ahead manager."""

    def __init__(self, path, model, advice=None):
        self.offset = _HEADER
        self.size = _row_bytes()
        payload = _payload_bytes()
        with Path(path).open("rb") as f:
            if _mixed._size(f) != _HEADER + payload + _DIGEST:
                raise ValueError("Unexpected packed expert file length.")
            header = f.read(_HEADER)
            if len(header) != _HEADER:
                raise ValueError("Truncated packed expert header.")
            source = _PREFIX.unpack_from(header)[-1]
            if header != _header(source):
                raise ValueError("Unsupported packed expert format, geometry or padding.")
            if _mixed._source(Path(model))[0] != source:
                raise ValueError("Packed experts were prepared for a different source.")
            digest = hashlib.sha256(header)
            _mixed._hash_bytes(f, digest, payload)
            if f.read(_DIGEST) != digest.digest() or f.read(1):
                raise ValueError("Packed expert checksum mismatch.")
            self.source_digest = source
            self.data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            if advice is not None:
                try:
                    advice.register(self.data, f)
                except BaseException:
                    self.data.close()
                    raise

    def close(self):
        self.data.close()
