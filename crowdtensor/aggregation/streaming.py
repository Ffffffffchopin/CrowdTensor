"""Small dependency-free streaming vector codec used by the CPU gate.

Production tensor backends can implement the same protocol without importing
anything into ``crowdtensor.core``.
"""
from __future__ import annotations
import math, struct
from pathlib import Path
from typing import Iterable

class Int8BlockwiseCodec:
    def __init__(self, block_size: int = 256): self.block_size = block_size
    def encode(self, values: Iterable[float], path: Path) -> None:
        vals = list(float(x) for x in values); out = bytearray(struct.pack("<II", self.block_size, len(vals)))
        for i in range(0, len(vals), self.block_size):
            block = vals[i:i+self.block_size]; scale = max((abs(x) for x in block), default=0.0) / 127.0 or 1.0
            out.extend(struct.pack("<f", scale)); out.extend(struct.pack("<" + "b"*len(block), *(max(-127, min(127, round(x/scale))) for x in block)))
        path.write_bytes(out)
    def decode(self, path: Path) -> list[float]:
        raw = path.read_bytes(); block, count = struct.unpack_from("<II", raw); pos, result = 8, []
        while len(result) < count:
            scale = struct.unpack_from("<f", raw, pos)[0]; pos += 4; n = min(block, count-len(result))
            result.extend(x*scale for x in struct.unpack_from("<" + "b"*n, raw, pos)); pos += n
        return result

def aggregate_vectors(base: list[float], updates: list[tuple[list[float], float]], *, lr: float = 1.0, momentum: float = 0.0, velocity: list[float] | None = None) -> tuple[list[float], list[float]]:
    if not updates or any(len(x) != len(base) for x, _ in updates): raise ValueError("invalid_update_shape")
    total = sum(w for _, w in updates)
    grad = [sum(x[i]*w for x, w in updates)/total for i in range(len(base))]
    old = velocity or [0.0] * len(base); new_v = [momentum*old[i] + grad[i] for i in range(len(base))]
    return [base[i] - lr*(grad[i] + momentum*new_v[i]) for i in range(len(base))], new_v
