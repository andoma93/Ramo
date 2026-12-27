"""Offline MLX-LM inference and optional paging of a single Qwen3 MoE layer."""

import json
import mmap
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.generate import generate_step, generation_stream, wired_limit
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU
from mlx_lm.utils import load_model
from tokenizers import Tokenizer


class MLXBackend:
    def __init__(self, path: Path, context: int, stream=False):
        if not mx.metal.is_available():
            raise ValueError("Metal unavailable.")
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if (config.get("model_type") not in ("qwen3", "qwen3_moe", "llama")
                or config.get("model_file") or config.get("auto_map")
                or context > config["max_position_embeddings"]):
            raise ValueError("Unsupported local checkpoint.")
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        if stream and config["model_type"] != "qwen3_moe":
            raise ValueError("Select a Qwen3 MoE checkpoint for expert streaming.")
        if stream:
            # Large prefills touch many more experts than single-token decode.
            # Return the large temporary gather buffers to the OS promptly.
            mx.set_cache_limit(128 * 1024**2)
        self.model, config = load_model(path, lazy=stream, trust_remote_code=False)
        self.files = []
        if stream:
            # Drop the lazy tensors before evaluating the resident half.
            index = {}
            for file in path.glob("model*.safetensors"):
                with file.open("rb") as source:
                    data = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
                self.files.append(data)
                size = int.from_bytes(data[:8], "little")
                if not 0 < size <= min(len(data) - 8, 100_000_000):
                    raise ValueError("Invalid safetensors header.")
                for name, info in json.loads(data[8:8+size]).items():
                    if ".mlp.switch_mlp." in name:
                        if name in index:
                            raise ValueError("Duplicate expert tensor.")
                        index[name] = (data, 8 + size, info)
            layers = self.model.model.layers
            for i in range((len(layers) + 1) // 2, len(layers)):
                mlp = layers[i].mlp
                mlp.switch_mlp = _MappedExperts(mlp.switch_mlp, mlp.num_experts, index, i)
            mx.eval(self.model.parameters())
            mx.clear_cache()
        self.vocab = config["vocab_size"]
        eos = config.get("eos_token_id", [])
        self.eos = set(eos if isinstance(eos, list) else [eos])

    def encode(self, text):
        return self.tokenizer.encode(text).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def peak_bytes(self):
        return mx.get_peak_memory()

    def tokens(self, prompt, limit):
        if any(not 0 <= t < self.vocab for t in prompt):
            raise ValueError("Invalid prompt ID.")
        mx.reset_peak_memory()
        # The stock generator makes a new KV cache. It may evaluate one extra
        # token ahead. Its traffic and final synchronization count in elapsed_ms.
        with wired_limit(self.model, [generation_stream]):
            for token, _ in generate_step(mx.array(prompt), self.model, max_tokens=limit):
                if token in self.eos:
                    break
                yield int(token)
        if self.files:
            mx.clear_cache()

    def attach(self, layer, upload, fetch):
        if self.model.model_type != "qwen3_moe":
            raise ValueError("Expected Qwen3 MoE.")
        mlp = self.model.model.layers[layer].mlp
        mlp.switch_mlp = _PagedExperts(mlp.switch_mlp, mlp.num_experts, upload, fetch)
        mx.clear_cache()

    def close(self):
        mx.synchronize()
        for data in self.files:
            data.close()


class _ExpertBank:
    """Keep router and compute local. Only raw, verified matrix bytes cross the link."""

    def __init__(self, bank, count):
        if not isinstance(bank, SwitchGLU) or not 1 <= count <= 256:
            raise ValueError("Unsupported expert layout.")
        self.bank = bank
        self.fields = []
        self.size = 0
        for name in ("gate_proj", "up_proj", "down_proj"):
            proj = bank[name]
            if (not isinstance(proj, QuantizedSwitchLinear) or proj.mode != "affine"
                    or proj.bits != 4 or proj.group_size != 64 or "bias" in proj):
                raise ValueError("Expected affine 4-bit projection.")
            for key, dtype in (("weight", mx.uint32), ("scales", mx.bfloat16), ("biases", mx.bfloat16)):
                tensor = proj[key]
                if tensor.ndim != 3 or tensor.shape[0] != count or tensor.dtype != dtype:
                    raise ValueError("Unexpected projection tensor.")
                n = tensor.nbytes // count
                self.fields.append((proj, key, self.size, n, tensor.shape[1:], dtype, name))
                self.size += n
        if self.size > 16 * 1024**2:
            raise ValueError("Expert exceeds record limit.")

    def _drop(self):
        for proj, key, *_ in self.fields:
            del proj[key]

    def __call__(self, x, indices):
        # Preserve the order of the routing slots, including ties. Compact
        # expert IDs are monotonic so SwitchGLU's sorted prefill stays valid.
        active, mapping = np.unique(np.asarray(indices), return_inverse=True)
        self._select(active)
        try:
            return self.bank(x, mx.array(mapping.reshape(indices.shape), dtype=indices.dtype))
        finally:
            # The lazy graph keeps the selected slices until their last use.
            self._drop()


class _PagedExperts(_ExpertBank):
    def __init__(self, bank, count, upload, fetch):
        super().__init__(bank, count)
        self.fetch = fetch
        upload((self._pack(i) for i in range(count)), count, self.size)
        self._drop()

    def _pack(self, index):
        # View BF16 as bytes. Never dequantize or round the original tensors.
        return b"".join(np.asarray(proj[key][index].view(mx.uint8)).tobytes()
                        for proj, key, *_ in self.fields)

    def _select(self, active):
        records = [self.fetch(int(i), self.size) for i in active]
        for proj, key, start, n, shape, dtype, _ in self.fields:
            raw = b"".join(memoryview(record)[start:start + n] for record in records)
            proj[key] = mx.array(np.frombuffer(raw, dtype=np.uint8)).view(dtype).reshape(len(active), *shape)


class _MappedExperts(_ExpertBank):
    """Gather exactly the requested rows from read-only local safetensors."""

    def __init__(self, bank, count, index, layer):
        super().__init__(bank, count)
        self.sources = []
        for _, key, _, n, shape, dtype, name in self.fields:
            data, base, info = index[f"model.layers.{layer}.mlp.switch_mlp.{name}.{key}"]
            start, end = info["data_offsets"]
            if (info["shape"] != [count, *shape] or type(start) is not int or type(end) is not int
                    or start < 0 or end - start != count * n or end > len(data) - base
                    or info["dtype"] != ("U32" if dtype == mx.uint32 else "BF16")):
                raise ValueError("Expert tensor and model layout disagree.")
            self.sources.append((data, base + start, count))
        self._drop()

    def _select(self, active):
        for field, (data, offset, count) in zip(self.fields, self.sources):
            proj, key, _, n, shape, dtype, _ = field
            raw = np.frombuffer(data, np.uint8, count=count * n, offset=offset).reshape(count, n)
            selected = raw if len(active) == count else raw[active]
            proj[key] = mx.array(selected).view(dtype).reshape(len(active), *shape)
