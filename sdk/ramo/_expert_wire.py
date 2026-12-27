"""The two fixed wire layouts of qwen3-mlx-q4-v1. No peer-defined shapes."""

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
