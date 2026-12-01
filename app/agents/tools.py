"""Backend tools for the LangGraph agent with strict RBAC and structured telemetry."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import BaseTool, tool
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.auth import AuthUser
from app.matching import (
    InternshipProfile,
    StudentProfile,
    collected_skills,
    compute_student_skill_gap,
    recommend,
    score_pair,
    semantic_scores,
    student_document,
    internship_document,
)
from app.models import Application, Internship, Student
from app.rag.rag_chain import format_retrieved_context, sanitize_context_snippet
from app.rag.retriever import PortalRetriever
from app.taxonomy import extract_skills, normalize_skills


@dataclass
class AgentContext:
    """Per-request execution context shared across all tools invoked by the agent."""

    db: Session
    user: AuthUser
    retriever: PortalRetriever
    selected_internship_id: int | None = None
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    recommendations: list[dict[str, Any]] = field(default_factory=list)
    skill_gap: dict[str, Any] | None = None
    sources: list[dict[str, Any]] = field(default_factory=list)
    applications: list[dict[str, Any]] = field(default_factory=list)

    def record_tool(self, tool_name: str, summary: str) -> None:
        self.tool_trace.append({"tool": tool_name, "summary": summary})


def _to_student_profile(student: Student) -> StudentProfile:
    return StudentProfile(
        major=student.major or None,
        degree=student.degree or None,
        year=student.year,
        skills=list(student.skills or []),
        resume_text=student.resume_text or "",
        coursework=list(student.coursework or []),
        name=student.name,
        id=student.id,
        email=student.email,
        gpa=student.gpa,
    )


def _to_internship_profile(internship: Internship) -> InternshipProfile:
    return InternshipProfile(
        id=internship.id,
        title=internship.title,
        company=internship.company_name,
        description=internship.description or "",
        location=internship.location or "",
        required_skills=list(internship.required_skills or []),
        preferred_majors=list(internship.preferred_majors or []),
        min_year=internship.min_year,
        stipend=internship.stipend or "",
    )


def _load_internships(db: Session) -> list[Internship]:
    return list(
        db.scalars(select(Internship).options(joinedload(Internship.company)).order_by(Internship.id)).unique()
    )


def _get_authorized_student(ctx: AgentContext, student_id: int | None = None) -> Student | None:
    if ctx.user.role == "student":
        if student_id is not None and student_id != ctx.user.id:
            return None
        return ctx.db.get(Student, ctx.user.id)
    if ctx.user.role == "company" and student_id is not None:
        return ctx.db.get(Student, student_id)
    return None


def get_student_profile_payload(ctx: AgentContext, student_id: int | None = None) -> dict[str, Any]:
    """Tool 1 core logic: retrieve authenticated student's profile and extracted skills."""
    if ctx.user.role == "student" and student_id is not None and student_id != ctx.user.id:
        return {"error": "Access denied: students can only view their own profile."}
    student = _get_authorized_student(ctx, student_id)
    if student is None:
        return {"error": "No matching student profile found for the current account."}
    profile = _to_student_profile(student)
    all_skills = collected_skills(profile)
    resume_skills = extract_skills(student.resume_text or "")
    return {
        "student_id": student.id,
        "name": student.name,
        "email": student.email,
        "major": student.major,
        "degree": student.degree,
        "year": student.year,
        "gpa": student.gpa,
        "listed_skills": list(student.skills or []),
        "extracted_resume_skills": resume_skills,
        "all_effective_skills": all_skills,
        "coursework": list(student.coursework or []),
        "resume_text": sanitize_context_snippet(student.resume_text or ""),
    }


def search_internships_payload(
    ctx: AgentContext,
    query: str = "",
    skills: list[str] | None = None,
    location: str = "",
    internship_id: int | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Tool 2 core logic: search internships by keywords, skills, location, or eligibility."""
    rows = _load_internships(ctx.db)
    target_id = internship_id or ctx.selected_internship_id
    if internship_id is not None:
        rows = [r for r in rows if r.id == internship_id]
    elif target_id is not None and not query and not skills and not location:
        matched_id = [r for r in rows if r.id == target_id]
        if matched_id:
            rows = matched_id

    if location.strip():
        loc_lower = location.strip().lower()
        rows = [r for r in rows if loc_lower in (r.location or "").lower()]

    norm_skills = {s.lower() for s in normalize_skills(skills or [])}
    if norm_skills:
        rows = [
            r for r in rows
            if norm_skills & {sk.lower() for sk in (r.required_skills or [])}
        ]

    if query.strip():
        terms = [t for t in query.strip().lower().split() if len(t) > 1]
        scored_rows: list[tuple[int, Internship]] = []
        for r in rows:
            haystack = " ".join([
                r.title,
                r.company_name,
                r.description or "",
                " ".join(r.required_skills or []),
                " ".join(r.preferred_majors or []),
                r.location or "",
            ]).lower()
            hits = sum(1 for term in terms if term in haystack)
            if hits > 0:
                scored_rows.append((hits, r))
        if scored_rows:
            scored_rows.sort(key=lambda item: (-item[0], item[1].id))
            rows = [item[1] for item in scored_rows]

    # Filter by student year eligibility when student is querying
    if ctx.user.role == "student":
        student = ctx.db.get(Student, ctx.user.id)
        if student is not None and student.year is not None:
            rows.sort(key=lambda r: (0 if (r.min_year is None or student.year >= r.min_year) else 1, r.id))

    return [
        {
            "internship_id": r.id,
            "title": r.title,
            "company": r.company_name,
            "location": r.location,
            "stipend": r.stipend,
            "duration_weeks": r.duration_weeks,
            "openings": r.openings,
            "min_year": r.min_year,
            "required_skills": list(r.required_skills or []),
            "preferred_majors": list(r.preferred_majors or []),
            "description": sanitize_context_snippet(r.description or ""),
        }
        for r in rows[:max(1, min(limit, 20))]
    ]


def run_matching_engine_payload(
    ctx: AgentContext,
    internship_id: int | None = None,
    internship_title: str = "",
    limit: int = 5,
) -> dict[str, Any]:
    """Tool 3 core logic: invoke matching.py to score and rank internships."""
    student = _get_authorized_student(ctx)
    if student is None:
        return {"error": "Matching engine requires a student account or target student_id."}

    student_profile = _to_student_profile(student)
    internships = _load_internships(ctx.db)
    target_id = internship_id or ctx.selected_internship_id

    chosen: Internship | None = None
    if target_id is not None:
        chosen = next((item for item in internships if item.id == target_id), None)
    elif internship_title.strip():
        needle = internship_title.strip().lower()
        chosen = next((item for item in internships if needle in item.title.lower()), None)

    if chosen is not None:
        ip = _to_internship_profile(chosen)
        sim = semantic_scores(student_document(student_profile), [internship_document(ip)])[0]
        match = score_pair(student_profile, ip, sim)
        match_dict = match.to_dict()
        ctx.recommendations = [match_dict]
        return {
            "mode": "single_internship_evaluation",
            "formula": "0.60 * skill_score + 0.25 * semantic_score + 0.15 * academic_score",
            "match": match_dict,
        }

    profiles = [_to_internship_profile(item) for item in internships]
    matches = recommend(student_profile, profiles, limit=max(1, min(limit, 10)))
    match_dicts = [m.to_dict() for m in matches]
    ctx.recommendations = match_dicts
    return {
        "mode": "top_recommendations",
        "formula": "0.60 * skill_score + 0.25 * semantic_score + 0.15 * academic_score",
        "recommendations": match_dicts,
    }


def analyze_skill_gap_payload(
    ctx: AgentContext,
    internship_id: int | None = None,
    target_role: str = "",
    limit: int = 5,
) -> dict[str, Any]:
    """Tool 4 core logic: compare current student skills vs internship/role requirements."""
    student = _get_authorized_student(ctx)
    if student is None:
        return {"error": "Skill gap analysis requires a student profile."}

    student_profile = _to_student_profile(student)
    current = collected_skills(student_profile)
    current_set = {s.lower() for s in current}

    internships = _load_internships(ctx.db)
    target_id = internship_id or ctx.selected_internship_id
    selected_role_gaps: dict[str, Any] | None = None

    relevant_internships = internships
    if target_id is not None:
        specific = next((i for i in internships if i.id == target_id), None)
        if specific is not None:
            req = list(specific.required_skills or [])
            matched = [s for s in req if s.lower() in current_set]
            missing = [s for s in req if s.lower() not in current_set]
            selected_role_gaps = {
                "internship_id": specific.id,
                "title": specific.title,
                "company": specific.company_name,
                "required_skills": req,
                "matched_skills": matched,
                "missing_skills": missing,
            }
            relevant_internships = [specific]
    elif target_role.strip():
        terms = [t for t in target_role.strip().lower().split() if len(t) > 1]
        filtered = [
            i for i in internships
            if any(term in (i.title + " " + (i.description or "") + " " + " ".join(i.required_skills or [])).lower() for term in terms)
        ]
        if filtered:
            relevant_internships = filtered

    gap_summary = compute_student_skill_gap(
        student_profile,
        [_to_internship_profile(item) for item in relevant_internships],
        limit=max(1, min(limit, 10)),
    )
    if selected_role_gaps is not None:
        gap_summary["selected_internship"] = selected_role_gaps
    if target_role.strip():
        gap_summary["target_role"] = target_role.strip()

    ctx.skill_gap = gap_summary
    return gap_summary


def retrieve_rag_payload(
    ctx: AgentContext,
    query: str,
    top_k: int = 5,
    doc_types: list[str] | None = None,
) -> dict[str, Any]:
    """Tool 5 core logic: query ChromaDB with RBAC isolation and return grounded context."""
    chunks = ctx.retriever.retrieve(
        query=query,
        user=ctx.user,
        top_k=max(1, min(top_k, 8)),
        doc_types=doc_types,
    )
    context_block, sources = format_retrieved_context(chunks)
    existing_ids = {s["doc_id"] for s in ctx.sources}
    for src in sources:
        d = src.to_dict()
        if d["doc_id"] not in existing_ids:
            ctx.sources.append(d)
            existing_ids.add(d["doc_id"])
    return {
        "result_count": len(sources),
        "sources": [s.to_dict() for s in sources],
        "context": context_block,
    }


def get_applications_payload(ctx: AgentContext) -> dict[str, Any]:
    """Tool 6 core logic: read real application statuses without modifying data."""
    query = (
        ctx.db.query(Application)
        .options(
            joinedload(Application.internship).joinedload(Internship.company),
            joinedload(Application.student),
        )
    )
    if ctx.user.role == "student":
        query = query.filter(Application.student_id == ctx.user.id)
    elif ctx.user.role == "company":
        query = query.join(Internship).filter(Internship.company_id == ctx.user.id)

    rows = query.order_by(Application.id).all()
    items = [
        {
            "application_id": row.id,
            "internship_id": row.internship_id,
            "internship_title": row.internship.title if row.internship else "",
            "company_name": row.internship.company_name if row.internship else "",
            "student_id": row.student_id,
            "student_name": row.student.name if row.student else "",
            "status": row.status,
            "note": sanitize_context_snippet(row.note or ""),
        }
        for row in rows
    ]
    ctx.applications = items
    return {"total_applications": len(items), "applications": items}


def build_career_guidance_payload(
    ctx: AgentContext,
    goal: str,
    internship_id: int | None = None,
) -> dict[str, Any]:
    """Tool 7 core logic: combine profile, skill gap, and RAG guidance for roadmaps & prep."""
    profile = get_student_profile_payload(ctx)
    gap = analyze_skill_gap_payload(ctx, internship_id=internship_id, target_role=goal, limit=5)
    rag = retrieve_rag_payload(
        ctx,
        query=f"{goal} skills roadmap projects interview preparation resume improvements",
        top_k=4,
        doc_types=["career_guidance", "internship"],
    )
    return {
        "goal": goal,
        "student_profile": profile,
        "skill_gap": gap,
        "guidance_sources": rag["sources"],
        "guidance_context": rag["context"],
    }


def build_portal_tools(ctx: AgentContext) -> list[BaseTool]:
    """Build the 7 LangChain/LangGraph tools bound to the authenticated request context."""

    @tool
    def student_profile_tool(student_id: int | None = None) -> str:
        """Retrieve the authenticated student's profile, skills, coursework, education, and resume."""
        result = get_student_profile_payload(ctx, student_id=student_id)
        ctx.record_tool("student_profile_tool", f"Loaded profile for student_id={result.get('student_id', 'n/a')}")
        return json.dumps(result, ensure_ascii=False)

    @tool
    def internship_search_tool(
        query: str = "",
        skills: list[str] | None = None,
        location: str = "",
        internship_id: int | None = None,
        limit: int = 8,
    ) -> str:
        """Search active internships by keywords, required skills, location, or internship_id."""
        results = search_internships_payload(
            ctx,
            query=query,
            skills=skills,
            location=location,
            internship_id=internship_id,
            limit=limit,
        )
        ctx.record_tool("internship_search_tool", f"Found {len(results)} internship(s)")
        return json.dumps({"count": len(results), "internships": results}, ensure_ascii=False)

    @tool
    def matching_engine_tool(
        internship_id: int | None = None,
        internship_title: str = "",
        limit: int = 5,
    ) -> str:
        """Call Portal's weighted matching engine (60% skill, 25% semantic, 15% academic) for top recommendations or single-role suitability."""
        result = run_matching_engine_payload(
            ctx,
            internship_id=internship_id,
            internship_title=internship_title,
            limit=limit,
        )
        ctx.record_tool("matching_engine_tool", f"Executed matching ({result.get('mode', 'error')})")
        return json.dumps(result, ensure_ascii=False)

    @tool
    def skill_gap_analysis_tool(
        internship_id: int | None = None,
        target_role: str = "",
        limit: int = 5,
    ) -> str:
        """Identify student's current skills, required skills, missing skills, and potential score boost."""
        result = analyze_skill_gap_payload(
            ctx,
            internship_id=internship_id,
            target_role=target_role,
            limit=limit,
        )
        ctx.record_tool("skill_gap_analysis_tool", f"Analyzed skill gaps (recommended={len(result.get('recommended_skills', []))})")
        return json.dumps(result, ensure_ascii=False)

    @tool
    def rag_retrieval_tool(
        query: str,
        top_k: int = 5,
        doc_types: list[str] | None = None,
    ) -> str:
        """Retrieve authorized knowledge from ChromaDB across internships, companies, resumes, and career guidance docs."""
        result = retrieve_rag_payload(ctx, query=query, top_k=top_k, doc_types=doc_types)
        ctx.record_tool("rag_retrieval_tool", f"Retrieved {result['result_count']} chunk(s)")
        return json.dumps(result, ensure_ascii=False)

    @tool
    def application_tracking_tool() -> str:
        """Retrieve the authenticated user's real internship application statuses and recruiter notes (read-only)."""
        result = get_applications_payload(ctx)
        ctx.record_tool("application_tracking_tool", f"Fetched {result['total_applications']} application(s)")
        return json.dumps(result, ensure_ascii=False)

    @tool
    def career_guidance_tool(
        goal: str,
        internship_id: int | None = None,
    ) -> str:
        """Gather personalized career roadmap data, missing skills, project ideas, resume tips, and interview prep context."""
        result = build_career_guidance_payload(ctx, goal=goal, internship_id=internship_id)
        ctx.record_tool("career_guidance_tool", f"Prepared career guidance for '{goal}'")
        return json.dumps(result, ensure_ascii=False)

    return [
        student_profile_tool,
        internship_search_tool,
        matching_engine_tool,
        skill_gap_analysis_tool,
        rag_retrieval_tool,
        application_tracking_tool,
        career_guidance_tool,
    ]
