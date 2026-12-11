"""Embedding backends.

- `fastembed` (default): BAAI/bge-small-en-v1.5 running locally on CPU via ONNX.
  No API key, ~130 MB download on first use.
- `hashing`: dependency-free hashed bag of words and bigrams. Deterministic and
  offline; used in unit tests and as a fallback when the model can't be downloaded.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Protocol

import numpy as np

TOKEN = re.compile(r"[a-z0-9_.\-]+")


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    def __init__(self, dim: int = 4096):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        toks = TOKEN.findall(text.lower())
        feats = Counter(toks + [f"{a} {b}" for a, b in zip(toks, toks[1:], strict=False)])
        v = np.zeros(self.dim, dtype=np.float32)
        for f, c in feats.items():
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += (1.0 if (h >> 63) & 1 else -1.0) * (1 + math.log(c))
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


class FastEmbedEmbedder:
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model)
        self.name = f"fastembed:{model}"

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), np.float32)
        v = np.array(list(self.model.embed(texts)), dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def get_embedder(name: str) -> Embedder:
    if name.startswith("hashing"):
        return HashingEmbedder()
    if name.startswith("fastembed"):
        model = name.split(":", 1)[1] if ":" in name else "BAAI/bge-small-en-v1.5"
        return FastEmbedEmbedder(model)
    raise ValueError(f"unknown embedder {name!r}")
