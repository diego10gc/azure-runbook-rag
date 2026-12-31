"""Embedding backends.

- `fastembed` (default): BAAI/bge-small-en-v1.5 running locally on CPU via ONNX.
  No API key, downloaded on first use. Another model: `fastembed:<model>`. A `+query` suffix puts the
  search instruction that the bge and snowflake-arctic models were trained with in front of questions.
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

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
# The same wording in the model cards of bge-*-en-v1.5 and snowflake-arctic-embed-*. Questions only, never passages.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
QUERY_SUFFIX = "+query"

TOKEN = re.compile(r"[a-z0-9_.\-]+")


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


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

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class FastEmbedEmbedder:
    def __init__(self, model: str = DEFAULT_MODEL, query_instruction: bool = False):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model)
        self.query_prefix = QUERY_INSTRUCTION if query_instruction else ""
        self.name = f"fastembed:{model}{QUERY_SUFFIX if query_instruction else ''}"

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), np.float32)
        v = np.array(list(self.model.embed(texts)), dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([self.query_prefix + text])[0]


def get_embedder(name: str) -> Embedder:
    if name.startswith("hashing"):
        return HashingEmbedder()
    if name.startswith("fastembed"):
        model = name.split(":", 1)[1] if ":" in name else DEFAULT_MODEL
        return FastEmbedEmbedder(model.removesuffix(QUERY_SUFFIX), query_instruction=model.endswith(QUERY_SUFFIX))
    raise ValueError(f"unknown embedder {name!r}")
