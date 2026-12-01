"""Modular Retrieval-Augmented Generation (RAG) package for Portal."""

from app.rag.chunking import DocumentChunk, TextChunker
from app.rag.document_loader import (
    RagDocument,
    application_to_document,
    company_to_document,
    extract_text_from_upload,
    internship_to_document,
    load_all_documents,
    load_career_guidance_documents,
    student_to_document,
)
from app.rag.embeddings import (
    DeterministicHashEmbeddingProvider,
    EmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
)
from app.rag.rag_chain import (
    PortalRAGChain,
    RagQueryResult,
    RagSource,
    build_groq_chat_model,
    format_retrieved_context,
    sanitize_context_snippet,
)
from app.rag.retriever import PortalRetriever, build_rbac_where, is_chunk_authorized
from app.rag.vector_store import ChromaVectorStore, RetrievedChunk, VectorStoreProvider

__all__ = [
    "ChromaVectorStore",
    "DeterministicHashEmbeddingProvider",
    "DocumentChunk",
    "EmbeddingProvider",
    "PortalRAGChain",
    "PortalRetriever",
    "RagDocument",
    "RagQueryResult",
    "RagSource",
    "RetrievedChunk",
    "SentenceTransformerEmbeddingProvider",
    "TextChunker",
    "VectorStoreProvider",
    "application_to_document",
    "build_groq_chat_model",
    "build_rbac_where",
    "company_to_document",
    "extract_text_from_upload",
    "format_retrieved_context",
    "internship_to_document",
    "is_chunk_authorized",
    "load_all_documents",
    "load_career_guidance_documents",
    "sanitize_context_snippet",
    "student_to_document",
]
