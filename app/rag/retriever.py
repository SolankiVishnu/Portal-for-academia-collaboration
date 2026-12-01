"""RBAC-enforced retriever and SQLAlchemy-to-Chroma synchronization service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.auth import AuthUser
from app.models import Application, Company, Internship, Student
from app.rag.chunking import TextChunker
from app.rag.document_loader import (
    RagDocument,
    application_to_document,
    company_to_document,
    internship_to_document,
    load_all_documents,
    student_to_document,
)
from app.rag.vector_store import RetrievedChunk, VectorStoreProvider


def build_rbac_where(
    user: AuthUser | None,
    doc_types: list[str] | None = None,
) -> dict[str, Any]:
    """Construct ChromaDB metadata filters enforcing strict role-based isolation."""
    if user is None:
        access_filter: dict[str, Any] = {"visibility": "public"}
    elif user.role == "student":
        access_filter = {
            "$or": [
                {"visibility": "public"},
                {"$and": [{"visibility": "private"}, {"student_id": int(user.id)}]},
            ]
        }
    elif user.role == "company":
        access_filter = {
            "$or": [
                {"visibility": "public"},
                {"doc_type": "student_profile"},
                {"$and": [{"doc_type": "application"}, {"company_id": int(user.id)}]},
            ]
        }
    else:
        access_filter = {"visibility": "public"}

    cleaned_types = [dt.strip() for dt in (doc_types or []) if dt and dt.strip()]
    if not cleaned_types:
        return access_filter
    type_filter: dict[str, Any] = (
        {"doc_type": cleaned_types[0]}
        if len(cleaned_types) == 1
        else {"doc_type": {"$in": cleaned_types}}
    )
    return {"$and": [access_filter, type_filter]}


def is_chunk_authorized(chunk: RetrievedChunk, user: AuthUser | None) -> bool:
    """Defense-in-depth authorization check on retrieved chunk metadata."""
    meta = chunk.metadata or {}
    visibility = meta.get("visibility", "public")
    doc_type = meta.get("doc_type", "")
    if visibility == "public":
        return True
    if user is None:
        return False
    if user.role == "student":
        return meta.get("student_id") == int(user.id)
    if user.role == "company":
        if doc_type == "student_profile":
            return True
        if doc_type == "application":
            return meta.get("company_id") == int(user.id)
        return False
    return False


class PortalRetriever:
    """Manages indexing, incremental sync, deletion, and authorized retrieval."""

    def __init__(
        self,
        vector_store: VectorStoreProvider,
        chunker: TextChunker | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.chunker = chunker or TextChunker()

    def sync_all(
        self,
        db: Session,
        knowledge_dir: Path | None = None,
        reset: bool = False,
    ) -> int:
        """Index all database records and career guidance documents."""
        if reset:
            self.vector_store.reset()
        documents = load_all_documents(db, knowledge_dir=knowledge_dir)
        return self.vector_store.upsert_documents(documents, self.chunker)

    def sync_document(self, doc: RagDocument) -> int:
        return self.vector_store.upsert_documents([doc], self.chunker)

    def sync_student(self, student: Student) -> int:
        return self.sync_document(student_to_document(student))

    def sync_company(self, company: Company) -> int:
        return self.sync_document(company_to_document(company))

    def sync_internship(self, internship: Internship) -> int:
        return self.sync_document(internship_to_document(internship))

    def sync_application(self, application: Application) -> int:
        return self.sync_document(application_to_document(application))

    def delete_record(self, doc_id: str) -> None:
        self.vector_store.delete_by_doc_id(doc_id)

    def retrieve(
        self,
        query: str,
        user: AuthUser | None,
        top_k: int = 5,
        doc_types: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve relevant, authorization-checked chunks for a user query."""
        where = build_rbac_where(user, doc_types=doc_types)
        # Fetch extra candidates before defense-in-depth verification
        raw_hits = self.vector_store.query(query, top_k=max(top_k, top_k * 2), where=where)
        allowed = [chunk for chunk in raw_hits if is_chunk_authorized(chunk, user)]
        if doc_types:
            type_set = set(doc_types)
            allowed = [chunk for chunk in allowed if chunk.metadata.get("doc_type") in type_set]
        return allowed[:top_k]
