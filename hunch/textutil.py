"""Small text helpers shared by prompts, skills, and the mock policy."""

from __future__ import annotations

import hashlib
import re

import numpy as np


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def token_count(text: str) -> int:
    return len(text.split())


def hash_embed(text: str, dim: int) -> np.ndarray:
    """Bag-of-tokens hashing encoder. CPU stand-in for a sentence embedder."""
    vec = np.zeros(dim, dtype=np.float64)
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        digest = hashlib.sha256(tok.encode()).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec.astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()
