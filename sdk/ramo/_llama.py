"""One trusted local GGUF model per isolated worker. Optional dependency loaded on demand."""

import ctypes
import re
import struct
from collections.abc import Iterator
from pathlib import Path


_SHARD = re.compile(r"-[0-9]+-of-[0-9]+\.gguf$", re.IGNORECASE)
# GGUF v2/v3 scalar type IDs. Strings and arrays carry their own lengths.
_WIDTH = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _single_file(path: Path) -> Path:
    if (not isinstance(path, Path) or str(path).startswith(("//", "\\\\"))
            or path.suffix.lower() != ".gguf" or _SHARD.search(path.name)):
        raise ValueError("Select one trusted local .gguf file. Split models are unsupported.")
    path = path.resolve(strict=True)
    if (str(path).startswith(("//", "\\\\")) or path.suffix.lower() != ".gguf"
            or _SHARD.search(path.name) or not path.is_file()):
        raise ValueError("Expected one regular local GGUF file.")

    # Reject split metadata even if a shard was renamed. The native loader
    # could otherwise open additional files before the model is returned.
    size = path.stat().st_size
    with path.open("rb") as stream:
        def read(n):
            data = stream.read(n)
            if len(data) != n:
                raise ValueError("Truncated GGUF metadata.")
            return data

        def length():
            return int.from_bytes(read(8), "little")

        def skip(n):
            if n > size - stream.tell():
                raise ValueError("Truncated GGUF metadata.")
            stream.seek(n, 1)

        magic, version, tensors, fields = struct.unpack("<4sIQQ", read(24))
        if (magic != b"GGUF" or version not in (2, 3) or not 1 <= tensors <= size // 24
                or not 1 <= fields <= size // 13):
            raise ValueError("Expected a GGUF v2 or v3 model with tensors and metadata.")
        for _ in range(fields):
            n = length()
            if not 1 <= n <= 65535:
                raise ValueError("Invalid GGUF metadata key.")
            key = read(n)
            if key.startswith(b"split."):
                raise ValueError("Split GGUF models are unsupported.")
            kind = int.from_bytes(read(4), "little")
            count = 1
            if kind == 9:  # Array
                kind = int.from_bytes(read(4), "little")
                count = length()
            if kind == 8:  # String
                for _ in range(count):
                    skip(length())
            elif kind in _WIDTH:
                skip(count * _WIDTH[kind])
            else:
                raise ValueError("Unsupported GGUF metadata type.")
        if size - stream.tell() < 24 * tensors:
            raise ValueError("Truncated GGUF tensor directory.")
    return path


def _load_native(api, path, context, layers, threads):
    options = dict(model_path=str(path), n_ctx=context, n_batch=min(context, 128),
                   n_gpu_layers=layers, split_mode=api.LLAMA_SPLIT_MODE_NONE,
                   offload_kqv=bool(layers), op_offload=bool(layers), flash_attn=False,
                   logits_all=False, verbose=False)
    if threads:
        options.update(n_threads=threads, n_threads_batch=threads)
    if not layers:
        return api.Llama(**options), 0
    if not api.llama_supports_gpu_offload():
        raise ValueError("This runtime cannot offload GGUF layers.")
    # llama-cpp-python 0.3.38 exposes build support, but a GPU build can
    # still load a CPU-only model. Accept only the loader's offload count.
    # This process owns one model. Keep the callback local to its load.
    previous, user = api.llama_log_callback(), ctypes.c_void_p()
    api.llama_log_get(ctypes.byref(previous), ctypes.byref(user))
    actual = total = 0

    @api.llama_log_callback
    def capture(level, message, data):
        nonlocal actual, total
        if message:
            match = re.search(rb"offloaded ([0-9]{1,5})/([0-9]{1,5}) layers to GPU", message)
            if match:
                actual, total = int(match[1]), int(match[2])

    api.llama_log_set(capture, None)
    try:
        model = api.Llama(**options)
    finally:
        api.llama_log_set(previous, user)
    if not 1 <= actual <= total or (layers == -1 and actual != total):
        model.close()
        raise ValueError("The runtime did not confirm the requested GPU offload.")
    return model, actual


class LlamaBackend:
    """Raw UTF-8 tokenization and greedy decoding using llama-cpp-python 0.3.38."""

    def __init__(self, path: Path, context: int, gpu_layers=0, threads=None):
        if type(context) is not int or not 1 <= context <= 2**31 - 1:
            raise ValueError("Context must be a positive integer.")
        path = _single_file(path)
        import llama_cpp

        self._api = llama_cpp
        self._context = context
        self._generating = False
        self._model, self.offloaded = _load_native(llama_cpp, path, context, gpu_layers, threads)
        try:
            self._size = self._model.n_vocab()
            self._vocab = llama_cpp.llama_model_get_vocab(self._model.model)
            if not self._vocab or self._size <= 0 or self._model.n_ctx() < context:
                raise ValueError("The model cannot provide the requested context and vocabulary.")
        except BaseException:
            self.close()
            raise

    def _open(self):
        if self._model is None:
            raise RuntimeError("The GGUF backend is closed.")
        return self._model

    def _ids(self, ids):
        if (not isinstance(ids, list) or len(ids) > self._context
                or any(type(i) is not int or not 0 <= i < self._size for i in ids)):
            raise ValueError("Expected valid model token IDs within the configured context.")

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise ValueError("The prompt must be text.")
        ids = self._open().tokenize(text.encode("utf-8"), add_bos=True, special=False)
        self._ids(ids)
        return ids

    def tokens(self, prompt: list[int], limit: int) -> Iterator[int]:
        model = self._open()
        self._ids(prompt)
        if not prompt or type(limit) is not int or not 0 <= limit <= self._context - len(prompt):
            raise ValueError("Supply a nonempty prompt and a generation limit that fits the context.")
        if self._generating:
            raise RuntimeError("Finish or close the previous generation first.")
        self._generating = True
        try:
            # Llama.generate may reuse a matching prefix. Explicitly invalidate
            # both its token cursor and native memory before every new request.
            model.reset()
            memory = self._api.llama_get_memory(model.ctx)
            if memory:
                self._api.llama_memory_clear(memory, True)
            eos = model.token_eos()
            stream = model.generate(list(prompt), temp=0.0, repeat_penalty=1.0, reset=False)
            try:
                for _ in range(limit):
                    self._open()
                    token = next(stream, None)
                    if token is None:
                        return
                    self._ids([token])
                    if token == eos or self._api.llama_vocab_is_eog(self._vocab, token):
                        return
                    yield token
            finally:
                stream.close()
        finally:
            self._generating = False

    def decode(self, ids: list[int]) -> str:
        model = self._open()
        self._ids(ids)
        return model.detokenize(ids, special=False).decode("utf-8", errors="replace") if ids else ""

    def close(self) -> None:
        model, self._model = self._model, None
        if model is not None:
            model.close()

    def peak_bytes(self) -> int | None:
        # llama.cpp exposes no reliable peak allocation for this model alone.
        return None
