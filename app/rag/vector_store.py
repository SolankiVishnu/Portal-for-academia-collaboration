"""Modular vector database abstraction backed by ChromaDB."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from app.rag.chunking import DocumentChunk, TextChunker
from app.rag.document_loader import RagDocument
from app.rag.embeddings import EmbeddingProvider


@dataclass(frozen=True)
class RetrievedChunk:
    """Single retrieved chunk with similarity score and source metadata."""

    chunk_id: str
    doc_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorStoreProvider(ABC):
    """Abstract vector database interface so ChromaDB can be swapped later."""

    @abstractmethod
    def upsert_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Insert or update chunks in the vector store."""

    @abstractmethod
    def delete_by_doc_id(self, doc_id: str) -> None:
        """Remove all indexed chunks associated with a source record."""

    @abstractmethod
    def query(
        self,
        query_text: str,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top_k semantically similar chunks matching metadata filters."""

    @abstractmethod
    def count(self) -> int:
        """Return total number of stored chunks."""

    @abstractmethod
    def reset(self) -> None:
        """Clear all stored vectors and metadata."""

    def upsert_documents(self, documents: list[RagDocument], chunker: TextChunker) -> int:
        """Delete stale chunks for each document and upsert fresh chunks."""
        all_chunks: list[DocumentChunk] = []
        for doc in documents:
            self.delete_by_doc_id(doc.doc_id)
            all_chunks.extend(chunker.chunk_document(doc))
        return self.upsert_chunks(all_chunks)


class ChromaVectorStore(VectorStoreProvider):
    """ChromaDB-backed vector store using an injected EmbeddingProvider."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        persist_dir: str | None = None,
        collection_name: str = "portal_knowledge",
        client: Any = None,
    ) -> None:
        import chromadb

        self.embedding_provider = embedding_provider
        self.collection_name = collection_name
        self._lock = threading.RLock()
        if client is not None:
            self._client = client
        elif persist_dir:
            self._client = chromadb.PersistentClient(path=persist_dir)
        else:
            self._client = chromadb.EphemeralClient()

        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(self, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0
        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedding_provider.embed_documents(texts)
        ids = [chunk.chunk_id for chunk in chunks]
        metadatas = [dict(chunk.metadata) for chunk in chunks]

        with self._lock:
            self._collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )
        return len(chunks)

    def delete_by_doc_id(self, doc_id: str) -> None:
        if not doc_id:
            return
        with self._lock:
            try:
                self._collection.delete(where={"doc_id": doc_id})
            except Exception:
                pass

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        if not query_text or not query_text.strip() or top_k < 1:
            return []

        with self._lock:
            total = self._collection.count()
            if total == 0:
                return []
            n_results = min(top_k, total)
            query_embedding = self.embedding_provider.embed_query(query_text)
            kwargs: dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": n_results,
                "include": ["documents", "metadatas", "distances"],
            }
            if where:
                kwargs["where"] = where

            try:
                raw = self._collection.query(**kwargs)
            except Exception:
                return []

        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for idx, chunk_id in enumerate(ids_list):
            text = docs_list[idx] if idx < len(docs_list) and docs_list[idx] else ""
            meta = dict(metas_list[idx]) if idx < len(metas_list) and metas_list[idx] else {}
            dist = float(dists_list[idx]) if idx < len(dists_list) and dists_list[idx] is not None else 1.0
            similarity = round(max(0.0, min(1.0, 1.0 - dist)), 4)
            results.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    doc_id=str(meta.get("doc_id", chunk_id.split("#", 1)[0])),
                    text=text,
                    score=similarity,
                    metadata=meta,
                )
            )
        return results

    def count(self) -> int:
        with self._lock:
            return int(self._collection.count())

    def reset(self) -> None:
        with self._lock:
            try:
                self._client.delete_collection(name=self.collection_name)
            except Exception:
                pass
            self._collection = self._get_or_create_collection()
