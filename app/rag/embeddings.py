"""Modular embedding providers for the RAG pipeline."""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """Abstract interface allowing embedding backends to be swapped cleanly."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensionality of output vectors."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents into dense float vectors."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""
        vectors = self.embed_documents([text])
        return vectors[0] if vectors else [0.0] * self.dimension


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Dense embeddings powered by sentence-transformers (default: all-MiniLM-L6-v2)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._dim = 384

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            dim = self._model.get_sentence_embedding_dimension()
            if dim:
                self._dim = int(dim)
        return self._model

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return [vec.tolist() for vec in vectors]


class DeterministicHashEmbeddingProvider(EmbeddingProvider):
    """Lightweight deterministic dense embeddings for offline unit testing."""

    _TOKEN_RE = re.compile(r"[a-z0-9+.#]+")

    def __init__(self, dimension: int = 128) -> None:
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = self._TOKEN_RE.findall((text or "").lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        features = list(tokens) + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        for token in features:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]
