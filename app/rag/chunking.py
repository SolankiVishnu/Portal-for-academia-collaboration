"""Text chunking utilities preserving document provenance and metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.rag.document_loader import RagDocument


@dataclass(frozen=True)
class DocumentChunk:
    """Single searchable chunk derived from a RagDocument."""

    chunk_id: str
    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _normalize_metadata(meta: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Ensure metadata only uses Chroma-compatible primitive scalar values."""
    clean: dict[str, str | int | float | bool] = {}
    for key, value in meta.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            clean[key] = value
        elif isinstance(value, (list, tuple, set)):
            clean[key] = ", ".join(str(item) for item in value)
        else:
            clean[key] = str(value)
    return clean


class TextChunker:
    """Split documents into overlapping chunks on paragraph/word boundaries."""

    def __init__(self, chunk_size: int = 700, chunk_overlap: int = 120) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> list[str]:
        cleaned = (text or "").strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        chunks: list[str] = []
        start = 0
        length = len(cleaned)
        while start < length:
            end = min(length, start + self.chunk_size)
            if end < length:
                split_at = cleaned.rfind("\n\n", start + self.chunk_size // 2, end)
                if split_at == -1:
                    split_at = cleaned.rfind("\n", start + self.chunk_size // 2, end)
                if split_at == -1:
                    split_at = cleaned.rfind(" ", start + self.chunk_size // 2, end)
                if split_at > start:
                    end = split_at

            piece = cleaned[start:end].strip()
            if piece:
                chunks.append(piece)

            if end >= length:
                break
            next_start = max(start + 1, end - self.chunk_overlap)
            # Snap next_start forward to whitespace so words are not split awkwardly
            if next_start > start and next_start < length and not cleaned[next_start - 1].isspace():
                ws = cleaned.find(" ", next_start, end)
                if ws != -1:
                    next_start = ws + 1
            start = next_start
        return chunks

    def chunk_document(self, document: RagDocument) -> list[DocumentChunk]:
        pieces = self.split_text(document.text)
        total = len(pieces)
        base_meta = _normalize_metadata(document.metadata)
        base_meta["doc_id"] = document.doc_id

        result: list[DocumentChunk] = []
        for idx, piece in enumerate(pieces):
            meta = dict(base_meta)
            meta["chunk_index"] = idx
            meta["total_chunks"] = total
            result.append(
                DocumentChunk(
                    chunk_id=f"{document.doc_id}#chunk-{idx}",
                    doc_id=document.doc_id,
                    text=piece,
                    metadata=meta,
                )
            )
        return result

    def chunk_documents(self, documents: list[RagDocument]) -> list[DocumentChunk]:
        all_chunks: list[DocumentChunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks
