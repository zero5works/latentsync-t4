"""Atomic, checksummed chunk outputs.

A chunk is complete only when its meta file exists, names the expected cache key, and the array's sha256 matches.
The array is written first (temp file, fsync, rename), then the meta file the same way, so the meta file is the
commit marker: a crash at any point leaves either a complete chunk or no chunk.
"""
from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np

from .media import sha256_file, write_json


def paths(chunks_dir: str, name: str):
    return os.path.join(chunks_dir, f"{name}.npy"), os.path.join(chunks_dir, f"{name}.json")


def save(chunks_dir: str, name: str, arr: np.ndarray, key: str, meta: dict) -> dict:
    os.makedirs(chunks_dir, exist_ok=True)
    npy, js = paths(chunks_dir, name)
    tmp = f"{npy}.tmp-{os.getpid()}.npy"
    with open(tmp, "wb") as f:
        np.save(f, arr)
        f.flush()
        os.fsync(f.fileno())
    digest = sha256_file(tmp)
    os.replace(tmp, npy)
    full = {**meta, "key": key, "sha256": digest, "shape": list(arr.shape), "dtype": str(arr.dtype)}
    write_json(js, full)
    return full


def load_meta(chunks_dir: str, name: str) -> Optional[dict]:
    _, js = paths(chunks_dir, name)
    if not os.path.exists(js):
        return None
    try:
        return json.load(open(js))
    except (OSError, ValueError):
        return None


def is_complete(chunks_dir: str, name: str, key: str, verify: bool = True) -> bool:
    meta = load_meta(chunks_dir, name)
    npy, _ = paths(chunks_dir, name)
    if meta is None or meta.get("key") != key or not os.path.exists(npy):
        return False
    return (not verify) or sha256_file(npy) == meta.get("sha256")


def load(chunks_dir: str, name: str, mmap: bool = True) -> np.ndarray:
    npy, _ = paths(chunks_dir, name)
    return np.load(npy, mmap_mode="r" if mmap else None)
