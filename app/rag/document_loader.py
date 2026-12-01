"""Document loaders converting database records, resumes, and guidance files into RAG documents."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.models import Application, Company, Internship, Student

DEFAULT_KNOWLEDGE_DIR = Path(__file__).resolve().parent / "knowledge"
ALLOWED_UPLOAD_EXTENSIONS = {".txt", ".md", ".pdf"}
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass(frozen=True)
class RagDocument:
    """Normalized source record ready for chunking and vector indexing."""

    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def sanitize_text(value: str) -> str:
    """Strip unsafe control characters and collapse excessive blank lines."""
    if not value:
        return ""
    cleaned = _CONTROL_CHARS_RE.sub(" ", value)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_text_from_upload(
    filename: str,
    content: bytes,
    max_bytes: int = 2 * 1024 * 1024,
) -> str:
    """Safely extract plain text from an uploaded .txt, .md, or .pdf resume."""
    if not filename:
        raise ValueError("Uploaded file must have a valid filename")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_UPLOAD_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{suffix}'. Allowed types: {allowed}")
    if not content:
        raise ValueError("Uploaded file is empty")
    if len(content) > max_bytes:
        raise ValueError(f"Uploaded file exceeds maximum allowed size of {max_bytes // 1024} KB")

    if suffix in {".txt", ".md"}:
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            text = content.decode("latin-1", errors="replace")
        cleaned = sanitize_text(text)
        if not cleaned:
            raise ValueError("Uploaded document contains no readable text")
        return cleaned

    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - pypdf is listed in requirements
        raise RuntimeError("PDF parsing requires the 'pypdf' package") from exc

    try:
        reader = PdfReader(io.BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:
        raise ValueError("Failed to parse PDF file; ensure it is a valid text-based PDF") from exc

    cleaned = sanitize_text("\n\n".join(pages))
    if not cleaned:
        raise ValueError("No extractable text found in the uploaded PDF")
    return cleaned


def student_to_document(student: Student) -> RagDocument:
    """Convert a Student ORM record into a private RagDocument."""
    skills = ", ".join(student.skills or []) or "Not listed"
    coursework = ", ".join(student.coursework or []) or "Not listed"
    resume = sanitize_text(student.resume_text or "") or "No resume text provided yet."
    text = (
        f"Student Profile: {student.name}\n"
        f"Academic Background: {student.degree or 'Degree not set'} in {student.major or 'Major not set'}, "
        f"Year: {student.year or 'N/A'}, GPA: {student.gpa if student.gpa is not None else 'N/A'}\n"
        f"Skills: {skills}\n"
        f"Coursework: {coursework}\n"
        f"Resume:\n{resume}"
    )
    return RagDocument(
        doc_id=f"student:{student.id}",
        text=text,
        metadata={
            "doc_id": f"student:{student.id}",
            "doc_type": "student_profile",
            "visibility": "private",
            "student_id": int(student.id),
            "title": student.name,
            "major": student.major or "",
            "degree": student.degree or "",
            "source": f"student:{student.id}",
        },
    )


def company_to_document(company: Company) -> RagDocument:
    """Convert a Company ORM record into a public RagDocument."""
    text = (
        f"Company Profile: {company.name}\n"
        f"Industry: {company.industry or 'Not specified'}\n"
        f"Website: {company.website or 'Not specified'}"
    )
    return RagDocument(
        doc_id=f"company:{company.id}",
        text=text,
        metadata={
            "doc_id": f"company:{company.id}",
            "doc_type": "company",
            "visibility": "public",
            "company_id": int(company.id),
            "title": company.name,
            "industry": company.industry or "",
            "source": f"company:{company.id}",
        },
    )


def internship_to_document(internship: Internship) -> RagDocument:
    """Convert an Internship ORM record into a public RagDocument."""
    req_skills = ", ".join(internship.required_skills or []) or "General"
    pref_majors = ", ".join(internship.preferred_majors or []) or "All majors"
    company_name = internship.company_name or f"Company #{internship.company_id}"
    description = sanitize_text(internship.description or "") or "No description provided."
    text = (
        f"Internship Role: {internship.title} at {company_name}\n"
        f"Location: {internship.location or 'Remote'} | Stipend: {internship.stipend or 'Not specified'} | "
        f"Duration: {internship.duration_weeks} weeks | Openings: {internship.openings}\n"
        f"Minimum Year: {internship.min_year if internship.min_year is not None else 'Any'}\n"
        f"Required Skills: {req_skills}\n"
        f"Preferred Majors: {pref_majors}\n"
        f"Description:\n{description}"
    )
    return RagDocument(
        doc_id=f"internship:{internship.id}",
        text=text,
        metadata={
            "doc_id": f"internship:{internship.id}",
            "doc_type": "internship",
            "visibility": "public",
            "internship_id": int(internship.id),
            "company_id": int(internship.company_id),
            "company_name": company_name,
            "title": internship.title,
            "location": internship.location or "",
            "min_year": int(internship.min_year) if internship.min_year is not None else 0,
            "source": f"internship:{internship.id}",
        },
    )


def application_to_document(application: Application) -> RagDocument:
    """Convert an Application ORM record into a private RagDocument."""
    internship = application.internship
    student = application.student
    title = internship.title if internship is not None else f"Internship #{application.internship_id}"
    company_name = internship.company_name if internship is not None else "Unknown Company"
    company_id = int(internship.company_id) if internship is not None else 0
    student_name = student.name if student is not None else f"Student #{application.student_id}"
    note = sanitize_text(application.note or "") or "None"
    text = (
        f"Placement Application #{application.id}\n"
        f"Student: {student_name} (ID {application.student_id})\n"
        f"Internship: {title} at {company_name} (Internship ID {application.internship_id})\n"
        f"Current Status: {application.status}\n"
        f"Note: {note}"
    )
    return RagDocument(
        doc_id=f"application:{application.id}",
        text=text,
        metadata={
            "doc_id": f"application:{application.id}",
            "doc_type": "application",
            "visibility": "private",
            "application_id": int(application.id),
            "student_id": int(application.student_id),
            "company_id": company_id,
            "internship_id": int(application.internship_id),
            "status": application.status,
            "title": f"{title} ({application.status})",
            "source": f"application:{application.id}",
        },
    )


def load_career_guidance_documents(knowledge_dir: Path | None = None) -> list[RagDocument]:
    """Load markdown and text career guidance documents from disk."""
    target_dir = knowledge_dir or DEFAULT_KNOWLEDGE_DIR
    if not target_dir.exists():
        return []

    documents: list[RagDocument] = []
    for path in sorted(target_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".md", ".txt"}:
            continue
        raw = sanitize_text(path.read_text(encoding="utf-8"))
        if not raw:
            continue
        first_line = raw.splitlines()[0].lstrip("# ").strip()
        title = first_line or path.stem.replace("_", " ").title()
        doc_id = f"guidance:{path.stem}"
        documents.append(
            RagDocument(
                doc_id=doc_id,
                text=raw,
                metadata={
                    "doc_id": doc_id,
                    "doc_type": "career_guidance",
                    "visibility": "public",
                    "title": title,
                    "source": f"knowledge/{path.name}",
                },
            )
        )
    return documents


def load_all_documents(
    db: Session,
    knowledge_dir: Path | None = None,
) -> list[RagDocument]:
    """Collect all relational records and career guidance docs for indexing."""
    docs: list[RagDocument] = []

    students = db.scalars(select(Student).order_by(Student.id)).all()
    for student in students:
        docs.append(student_to_document(student))

    companies = db.scalars(select(Company).order_by(Company.id)).all()
    for company in companies:
        docs.append(company_to_document(company))

    internships = (
        db.scalars(select(Internship).options(joinedload(Internship.company)).order_by(Internship.id))
        .unique()
        .all()
    )
    for internship in internships:
        docs.append(internship_to_document(internship))

    applications = (
        db.scalars(
            select(Application)
            .options(
                joinedload(Application.internship).joinedload(Internship.company),
                joinedload(Application.student),
            )
            .order_by(Application.id)
        )
        .unique()
        .all()
    )
    for application in applications:
        docs.append(application_to_document(application))

    docs.extend(load_career_guidance_documents(knowledge_dir))
    return docs
