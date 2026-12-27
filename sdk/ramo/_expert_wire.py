"""Fixed tensor layouts for Qwen3 expert banks and complete decoder stages."""

from dataclasses import dataclass

CHUNK = 262144
MAX_ROWS = 32


@dataclass(frozen=True)
class Layout:
    count: int
    width: int
    inner: int
    top: int

    def tensors(self):
        for name in ("gate_proj", "up_proj", "down_proj"):
            a, b = self.width, self.inner
            if name == "down_proj":
                a, b = b, a
            for key, group, size in (("weight", 8, 4), ("scales", 64, 2), ("biases", 64, 2)):
                yield name, key, (self.count, b, a // group), self.count * b * (a // group) * size

    @property
    def bank_bytes(self):
        return sum(n for _, _, _, n in self.tensors())

    def request_bytes(self, rows):
        return rows * (self.width * 2 + self.top * 3)


LAYOUTS = {1: Layout(8, 128, 128, 2), 2: Layout(128, 2048, 768, 8)}

STAGE_GRANTS = (448, 768, 1120, 1440)
STAGE_CONTEXT = 4096


def stage_tensors():
    """Names, shape and dtype in upload order for one Qwen3-30B-A3B layer."""
    for path, n in (("input_layernorm", 2048), ("post_attention_layernorm", 2048),
                    ("self_attn.q_norm", 128), ("self_attn.k_norm", 128)):
        yield path, "weight", (n,), "bfloat16"
    for path, columns, rows in (("self_attn.q_proj", 2048, 4096), ("self_attn.k_proj", 2048, 512),
                                 ("self_attn.v_proj", 2048, 512), ("self_attn.o_proj", 4096, 2048),
                                 ("mlp.gate", 2048, 128)):
        yield path, "weight", (rows, columns // 8), "uint32"
        for key in ("scales", "biases"):
            yield path, key, (rows, columns // 64), "bfloat16"
    for path, key, shape, _ in LAYOUTS[2].tensors():
        yield "mlp.switch_mlp." + path, key, shape, "uint32" if key == "weight" else "bfloat16"


@dataclass(frozen=True)
class StageLayout:
    layers: int
    width = 2048

    @property
    def bank_bytes(self):
        return self.layers * 350_511_616

    def request_bytes(self, rows):
        return rows * self.width * 2
