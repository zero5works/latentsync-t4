"""Chunk plan and cache keys.

Chunks own `chunk` consecutive 25 fps frames (default 320 = 20 groups of 16). Group boundaries are global
multiples of 16, so a chunk boundary is always also a model group boundary: splitting adds no seam the model
doesn't already have every 0.64 s. Only the last chunk can be short; its frame list is padded to a multiple of 16
by repeating the last frame, and the padding is dropped on output.

Every group draws its noise from a generator seeded by (seed, global group index), so a chunked run produces the
same frames as an unchunked one (tests/test_worker_cpu.py checks this bit for bit on CPU).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import List

GROUP = 16


@dataclass
class Chunk:
    index: int
    start: int        # first owned 25 fps frame
    end: int          # exclusive
    frames: List[int]  # frame indices fed to the model (owned + tail padding), len % 16 == 0
    first_group: int   # global group index of frames[0]

    @property
    def name(self) -> str:
        return f"c{self.index:04d}"

    @property
    def owned(self) -> int:
        return self.end - self.start

    def to_dict(self) -> dict:
        return asdict(self)


def plan_chunks(n25: int, chunk: int = 320) -> List[Chunk]:
    if n25 <= 0:
        raise ValueError("nothing to generate")
    if chunk <= 0 or chunk % GROUP:
        raise ValueError(f"chunk must be a positive multiple of {GROUP}")
    out = []
    for k, s in enumerate(range(0, n25, chunk)):
        e = min(s + chunk, n25)
        padded = -(-(e - s) // GROUP) * GROUP
        frames = [min(s + i, n25 - 1) for i in range(padded)]
        out.append(Chunk(index=k, start=s, end=e, frames=frames, first_group=s // GROUP))
    return out


def cache_key(**parts) -> str:
    """sha256 over a canonical JSON of everything that determines a chunk's output."""
    blob = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(blob).hexdigest()
