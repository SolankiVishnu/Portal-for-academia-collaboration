"""HTTP routes for profiles, recommendations, conversation, and placement."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, joinedload

from app.auth import (
    AuthUser,
    create_access_token,
    get_optional_user,
    hash_password,
    require_user,
    verify_password,
)
from app.conversation import converse, extract_apply_target, titles_match
from app.matching import (
    CandidateMatch,
    InternshipProfile,
    StudentProfile,
    compute_skill_analytics,
    compute_student_skill_gap,
    recommend,
    recommend_candidates,
    score_pair,
    semantic_scores,
    student_document,
    internship_document,
)
from app.models import Application, Company, Internship, Student
from app.rag.document_loader import extract_text_from_upload
from app.schemas import (
    AiChatRequest,
    AiChatResponse,
    AiRecommendationRequest,
    AiSkillGapRequest,
    ApplicationCreate,
    ApplicationOut,
    ApplicationUpdate,
    AuthResponse,
    CandidateMatchOut,
    ChatRequest,
    ChatResponse,
    CompanyCreate,
    CompanyOut,
    CompanyRegisterRequest,
    CompanyUpdate,
    InternshipCreate,
    InternshipOut,
    InternshipUpdate,
    LoginRequest,
    RagQueryRequest,
    RagQueryResponse,
    RagReindexResponse,
    RecommendationOut,
    RecruiterShortlistRequest,
    ResumeAnalyzeRequest,
    ResumeUploadRequest,
    SkillAnalyticsOut,
    SkillExtractionRequest,
    SkillExtractionResponse,
    StudentCreate,
    StudentOut,
    StudentRegisterRequest,
    StudentSkillGapOut,
    StudentUpdate,
)
from app.security import log_ai_event, rate_limited_user
from app.taxonomy import (
    canonicalize_major,
    extract_degree,
    extract_major,
    extract_skills,
    extract_year,
    normalize_skills,
)

router = APIRouter()
PLACEMENT_STATUSES = ("applied", "shortlisted", "offered", "placed", "rejected", "withdrawn")


def _ensure_student_access(user: AuthUser | None, student_id: int) -> None:
    if user is None:
        return
    if user.role == "student" and user.id != student_id:
        raise HTTPException(status_code=403, detail="Students can only access their own profile")


def _ensure_student_owner(user: AuthUser | None, student_id: int) -> None:
    if user is None:
        return
    if user.role != "student" or user.id != student_id:
        raise HTTPException(status_code=403, detail="Only the owning student can modify this profile")


def _ensure_company_owner(user: AuthUser | None, company_id: int) -> None:
    if user is None:
        return
    if user.role != "company" or user.id != company_id:
        raise HTTPException(status_code=403, detail="Only the owning company can perform this action")


def get_db(request: Request):
    db = request.app.state.session_factory()
    try:
        yield db
    finally:
        db.close()


def _rag_retriever(request: Request):
    return getattr(request.app.state, "rag_retriever", None)


def _ensure_rag_indexed(request: Request, db: Session) -> None:
    retriever = _rag_retriever(request)
    if retriever is not None and retriever.vector_store.count() == 0:
        retriever.sync_all(db)


def _sync_rag_if_active(request: Request, action) -> None:
    retriever = _rag_retriever(request)
    if retriever is None:
        return
    try:
        if retriever.vector_store.count() > 0:
            action(retriever)
    except Exception:
        # Keep primary relational CRUD resilient if offline embedding model is not loaded yet.
        pass


def _delete_rag_record(request: Request, doc_id: str) -> None:
    retriever = _rag_retriever(request)
    if retriever is None:
        return
    try:
        retriever.delete_record(doc_id)
    except Exception:
        pass


def _student_or_404(db: Session, student_id: int) -> Student:
    student = db.get(Student, student_id)
    if student is None:
        raise HTTPException(status_code=404, detail="Student not found")
    return student


def _internship_or_404(db: Session, internship_id: int) -> Internship:
    internship = db.scalar(
        select(Internship)
        .options(joinedload(Internship.company))
        .where(Internship.id == internship_id)
    )
    if internship is None:
        raise HTTPException(status_code=404, detail="Internship not found")
    return internship


def _load_internships(db: Session) -> list[Internship]:
    return list(
        db.scalars(select(Internship).options(joinedload(Internship.company)).order_by(Internship.id)).unique()
    )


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


def _application_out(application: Application, include_student_details: bool = True) -> ApplicationOut:
    internship = application.internship
    student = application.student if include_student_details else None
    match_score = None
    matched_skills: list[str] = []
    missing_skills: list[str] = []
    if student is not None and internship is not None:
        sp = _to_student_profile(student)
        ip = _to_internship_profile(internship)
        sim = semantic_scores(student_document(sp), [internship_document(ip)])[0]
        m = score_pair(sp, ip, sim)
        match_score = m.score
        matched_skills = m.matched_skills
        missing_skills = m.missing_skills

    return ApplicationOut(
        id=application.id,
        student_id=application.student_id,
        internship_id=application.internship_id,
        internship_title=internship.title if internship is not None else "",
        company_name=internship.company_name if internship is not None else "",
        status=application.status,
        note=application.note or "",
        student_name=student.name if student is not None else "",
        student_email=student.email if student is not None else "",
        student_major=student.major if student is not None else "",
        student_skills=list(student.skills or []) if student is not None else [],
        student_resume_text=student.resume_text if student is not None else "",
        match_score=match_score,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
    )


@router.get("/")
def root(request: Request):
    accept = request.headers.get("accept", "")
    if "text/html" in accept and "application/json" not in accept:
        static_index = Path(__file__).resolve().parent / "static" / "index.html"
        if static_index.exists():
            return FileResponse(static_index)
    return {
        "name": "Portal",
        "full_name": "Portal for Academia - Industry collaboration for Skill Mapping, Internships and Placement",
        "description": (
            "Conversational and semantic recommendation engine mapping student skills, "
            "resumes, and academic backgrounds to industry internship opportunities."
        ),
        "docs": "/docs",
        "ui": "/ui",
    }


@router.get("/ui", response_class=HTMLResponse)
def ui_index():
    static_index = Path(__file__).resolve().parent / "static" / "index.html"
    if static_index.exists():
        return FileResponse(static_index)
    return HTMLResponse("<h1>Portal</h1><p>UI static bundle not found.</p>")


@router.get("/health")
def health():
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Authentication & Role Registration (Student & Company/Recruiter)
# ---------------------------------------------------------------------------


@router.post("/auth/student/register", response_model=AuthResponse, status_code=201)
def register_student(payload: StudentRegisterRequest, request: Request, db: Session = Depends(get_db)):
    student = Student(
        name=payload.name.strip(),
        email=payload.email,
        major=canonicalize_major(payload.major),
        degree=payload.degree.strip(),
        year=payload.year,
        gpa=payload.gpa,
        skills=normalize_skills(payload.skills),
        resume_text=payload.resume_text.strip(),
        coursework=[item.strip() for item in payload.coursework if item.strip()],
        password_hash=hash_password(payload.password),
    )
    db.add(student)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="A student with this email already exists")
    db.refresh(student)
    _sync_rag_if_active(request, lambda r: r.sync_student(student))
    token = create_access_token(student.id, "student", student.email, student.name)
    return AuthResponse(
        access_token=token,
        role="student",
        user_id=student.id,
        name=student.name,
        email=student.email,
        student=StudentOut.model_validate(student),
    )


@router.post("/auth/student/login", response_model=AuthResponse)
def login_student(payload: LoginRequest, db: Session = Depends(get_db)):
    student = db.scalar(select(Student).where(Student.email == payload.email))
    if student is None or not verify_password(payload.password, student.password_hash):
        raise HTTPException(status_code=401, detail="Invalid student email or password")
    token = create_access_token(student.id, "student", student.email, student.name)
    return AuthResponse(
        access_token=token,
        role="student",
        user_id=student.id,
        name=student.name,
        email=student.email,
        student=StudentOut.model_validate(student),
    )


@router.post("/auth/company/register", response_model=AuthResponse, status_code=201)
def register_company(payload: CompanyRegisterRequest, request: Request, db: Session = Depends(get_db)):
    company = Company(
        name=payload.name.strip(),
        email=payload.email,
        industry=payload.industry.strip(),
        website=payload.website.strip(),
        password_hash=hash_password(payload.password),
    )
    db.add(company)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="A company with this name or email already exists")
    db.refresh(company)
    _sync_rag_if_active(request, lambda r: r.sync_company(company))
    token = create_access_token(company.id, "company", company.email, company.name)
    return AuthResponse(
        access_token=token,
        role="company",
        user_id=company.id,
        name=company.name,
        email=company.email,
        company=CompanyOut.model_validate(company),
    )


@router.post("/auth/company/login", response_model=AuthResponse)
def login_company(payload: LoginRequest, db: Session = Depends(get_db)):
    company = db.scalar(select(Company).where(Company.email == payload.email))
    if company is None or not verify_password(payload.password, company.password_hash):
        raise HTTPException(status_code=401, detail="Invalid company email or password")
    token = create_access_token(company.id, "company", company.email, company.name)
    return AuthResponse(
        access_token=token,
        role="company",
        user_id=company.id,
        name=company.name,
        email=company.email,
        company=CompanyOut.model_validate(company),
    )


@router.get("/auth/me", response_model=AuthResponse)
def auth_me(user: AuthUser = Depends(require_user), db: Session = Depends(get_db)):
    if user.role == "student":
        student = _student_or_404(db, user.id)
        return AuthResponse(
            access_token="",
            role="student",
            user_id=student.id,
            name=student.name,
            email=student.email,
            student=StudentOut.model_validate(student),
        )
    company = db.get(Company, user.id)
    if company is None:
        raise HTTPException(status_code=404, detail="Company not found")
    return AuthResponse(
        access_token="",
        role="company",
        user_id=company.id,
        name=company.name,
        email=company.email,
        company=CompanyOut.model_validate(company),
    )


@router.post("/students", response_model=StudentOut, status_code=201)
def create_student(payload: StudentCreate, request: Request, db: Session = Depends(get_db)):
    student = Student(
        name=payload.name.strip(),
        email=payload.email,
        major=canonicalize_major(payload.major),
        degree=payload.degree.strip(),
        year=payload.year,
        gpa=payload.gpa,
        skills=normalize_skills(payload.skills),
        resume_text=payload.resume_text.strip(),
        coursework=[item.strip() for item in payload.coursework if item.strip()],
        password_hash=hash_password(payload.password) if payload.password else "",
    )
    db.add(student)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="A student with this email already exists")
    db.refresh(student)
    _sync_rag_if_active(request, lambda r: r.sync_student(student))
    return student


@router.get("/students", response_model=list[StudentOut])
def list_students(
    q: str | None = None,
    major: str | None = None,
    skill: str | None = None,
    db: Session = Depends(get_db),
    user: AuthUser | None = Depends(get_optional_user),
):
    if user is not None and user.role != "company":
        raise HTTPException(status_code=403, detail="Only company recruiters can view all student profiles")
    query = select(Student)
    if q:
        q_clean = f"%{q.strip().lower()}%"
        query = query.where(Student.name.ilike(q_clean) | Student.email.ilike(q_clean))
    if major:
        canon_major = canonicalize_major(major)
        query = query.where(Student.major.ilike(f"%{canon_major}%"))
    students = list(db.scalars(query.order_by(Student.id)))
    if skill:
        skill_clean = skill.strip().lower()
        students = [s for s in students if skill_clean in [sk.lower() for sk in (s.skills or [])]]
    return students


@router.get("/students/{student_id}", response_model=StudentOut)
def get_student(
    student_id: int,
    db: Session = Depends(get_db),
    user: AuthUser | None = Depends(get_optional_user),
):
    _ensure_student_access(user, student_id)
    return _student_or_404(db, student_id)


@router.delete("/students/{student_id}", status_code=204)
def delete_student(
    student_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: AuthUser | None = Depends(get_optional_user),
):
    _ensure_student_owner(user, student_id)
    student = _student_or_404(db, student_id)
    app_ids = [app.id for app in student.applications]
    db.delete(student)
    db.commit()
    _delete_rag_record(request, f"student:{student_id}")
    for app_id in app_ids:
        _delete_rag_record(request, f"application:{app_id}")
    return Response(status_code=204)


@router.patch("/students/{student_id}", response_model=StudentOut)
def update_student(
    student_id: int,
    payload: StudentUpdate,
    request: Request,
    db: Session = Depends(get_db),
    user: AuthUser | None = Depends(get_optional_user),
):
    _ensure_student_owner(user, student_id)
    student = _student_or_404(db, student_id)
    changes = payload.model_dump(exclude_unset=True)
    if "major" in changes:
        student.major = canonicalize_major(changes["major"])
    if "skills" in changes:
        student.skills = normalize_skills(changes["skills"] or [])
    if "coursework" in changes:
        student.coursework = [item.strip() for item in (changes["coursework"] or []) if item.strip()]
    if "name" in changes and changes["name"] is not None:
        student.name = changes["name"].strip()
    if "degree" in changes and changes["degree"] is not None:
        student.degree = changes["degree"].strip()
    if "resume_text" in changes and changes["resume_text"] is not None:
        student.resume_text = changes["resume_text"].strip()
    if "year" in changes:
        student.year = changes["year"]
    if "gpa" in changes:
        student.gpa = changes["gpa"]
    db.commit()
    db.refresh(student)
    _sync_rag_if_active(request, lambda r: r.sync_student(student))
    return student


@router.get("/students/{student_id}/recommendations", response_model=list[RecommendationOut])
def recommend_for_student(
    student_id: int,
    limit: int = Query(default=5, ge=1, le=20),
    db: Session = Depends(get_db),
    user: AuthUser | None = Depends(get_optional_user),
):
    _ensure_student_access(user, student_id)
    student = _student_or_404(db, student_id)
    internships = [_to_internship_profile(item) for item in _load_internships(db)]
    matches = recommend(_to_student_profile(student), internships, limit=limit)
    return [RecommendationOut(**match.to_dict()) for match in matches]


@router.post("/companies", response_model=CompanyOut, status_code=201)
def create_company(
    payload: CompanyCreate,
    request: Request,
    db: Session = Depends(get_db),
    user: AuthUser | None = Depends(get_optional_user),
):
    if user is not None and user.role != "company":
        raise HTTPException(status_code=403, detail="Students cannot create companies")
    email = payload.email or f"hr@{payload.name.strip().lower().replace(' ', '')}.example"
    company = Company(
        name=payload.name.strip(),
        email=email,
        industry=payload.industry.strip(),
        website=payload.website.strip(),
        password_hash=hash_password(payload.password) if payload.password else "",
    )
    db.add(company)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="A company with this name already exists")
    db.refresh(company)
    _sync_rag_if_active(request, lambda r: r.sync_company(company))
    return company


@router.get("/companies", response_model=list[CompanyOut])
def list_companies(db: Session = Depends(get_db)):
    return list(db.scalars(select(Company).order_by(Company.id)))


@router.get("/companies/{company_id}", response_model=CompanyOut)
def get_company(company_id: int, db: Session = Depends(get_db)):
    company = db.get(Company, company_id)
    if company is None:
        raise HTTPException(status_code=404, detail="Company not found")
    return company


@router.patch("/companies/{company_id}", response_model=CompanyOut)
def update_company(
    company_id: int,
    payload: CompanyUpdate,
    request: Request,
    db: Session = Depends(get_db),
    user: AuthUser | None = Depends(get_optional_user),
):
    _ensure_company_owner(user, company_id)
    company = db.get(Company, company_id)
    if company is None:
        raise HTTPException(status_code=404, detail="Company not found")
    changes = payload.model_dump(exclude_unset=True)
    if "name" in changes and changes["name"] is not None:
        company.name = changes["name"].strip()
    if "industry" in changes and changes["industry"] is not None:
        company.industry = changes["industry"].strip()
    if "website" in changes and changes["website"] is not None:
        company.website = changes["website"].strip()
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="A company with this name already exists")
    db.refresh(company)
    _sync_rag_if_active(request, lambda r: r.sync_company(company))
    return company


@router.delete("/companies/{company_id}", status_code=204)
def delete_company(
    company_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: AuthUser | None = Depends(get_optional_user),
):
    _ensure_company_owner(user, company_id)
    company = db.get(Company, company_id)
    if company is None:
        raise HTTPException(status_code=404, detail="Company not found")
    internship_ids = [i.id for i in company.internships]
    db.delete(company)
    db.commit()
    _delete_rag_record(request, f"company:{company_id}")
    for iid in internship_ids:
        _delete_rag_record(request, f"internship:{iid}")
    return Response(status_code=204)


@router.post("/internships", response_model=InternshipOut, status_code=201)
def create_internship(
    payload: InternshipCreate,
    request: Request,
    db: Session = Depends(get_db),
    user: AuthUser | None = Depends(get_optional_user),
):
    _ensure_company_owner(user, payload.company_id)
    company = db.get(Company, payload.company_id)
    if company is None:
        raise HTTPException(status_code=404, detail="Company not found")
    internship = Internship(
        company_id=company.id,
        title=payload.title.strip(),
        description=payload.description.strip(),
        location=payload.location.strip(),
        required_skills=normalize_skills(payload.required_skills),
        preferred_majors=[canonicalize_major(item) for item in payload.preferred_majors if item.strip()],
        min_year=payload.min_year,
        stipend=payload.stipend.strip(),
        duration_weeks=payload.duration_weeks,
        openings=payload.openings,
    )
    db.add(internship)
    db.commit()
    db.refresh(internship)
    loaded = _internship_or_404(db, internship.id)
    _sync_rag_if_active(request, lambda r: r.sync_internship(loaded))
    return loaded


@router.get("/internships", response_model=list[InternshipOut])
def list_internships(
    q: str | None = None,
    location: str | None = None,
    skill: str | None = None,
    company_id: int | None = None,
    db: Session = Depends(get_db),
):
    query = select(Internship).options(joinedload(Internship.company))
    if company_id is not None:
        query = query.where(Internship.company_id == company_id)
    if location:
        query = query.where(Internship.location.ilike(f"%{location.strip()}%"))
    if q:
        q_clean = f"%{q.strip().lower()}%"
        query = query.where(Internship.title.ilike(q_clean) | Internship.description.ilike(q_clean))
    rows = list(db.scalars(query.order_by(Internship.id)).unique())
    if skill:
        skill_clean = skill.strip().lower()
        rows = [item for item in rows if skill_clean in [s.lower() for s in (item.required_skills or [])]]
    return rows


@router.get("/internships/{internship_id}", response_model=InternshipOut)
def get_internship(internship_id: int, db: Session = Depends(get_db)):
    return _internship_or_404(db, internship_id)


@router.patch("/internships/{internship_id}", response_model=InternshipOut)
def update_internship(
    internship_id: int,
    payload: InternshipUpdate,
    request: Request,
    db: Session = Depends(get_db),
    user: AuthUser | None = Depends(get_optional_user),
):
    internship = _internship_or_404(db, internship_id)
    _ensure_company_owner(user, internship.company_id)
    changes = payload.model_dump(exclude_unset=True)
    if "title" in changes and changes["title"] is not None:
        internship.title = changes["title"].strip()
    if "description" in changes and changes["description"] is not None:
        internship.description = changes["description"].strip()
    if "location" in changes and changes["location"] is not None:
        internship.location = changes["location"].strip()
    if "required_skills" in changes and changes["required_skills"] is not None:
        internship.required_skills = normalize_skills(changes["required_skills"])
    if "preferred_majors" in changes and changes["preferred_majors"] is not None:
        internship.preferred_majors = [
            canonicalize_major(item) for item in changes["preferred_majors"] if item.strip()
        ]
    if "min_year" in changes:
        internship.min_year = changes["min_year"]
    if "stipend" in changes and changes["stipend"] is not None:
        internship.stipend = changes["stipend"].strip()
    if "duration_weeks" in changes and changes["duration_weeks"] is not None:
        internship.duration_weeks = changes["duration_weeks"]
    if "openings" in changes and changes["openings"] is not None:
        internship.openings = changes["openings"]
    db.commit()
    db.refresh(internship)
    loaded = _internship_or_404(db, internship.id)
    _sync_rag_if_active(request, lambda r: r.sync_internship(loaded))
    return loaded


@router.delete("/internships/{internship_id}", status_code=204)
def delete_internship(
    internship_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: AuthUser | None = Depends(get_optional_user),
):
    internship = _internship_or_404(db, internship_id)
    _ensure_company_owner(user, internship.company_id)
    app_ids = [app.id for app in internship.applications]
    db.delete(internship)
    db.commit()
    _delete_rag_record(request, f"internship:{internship_id}")
    for app_id in app_ids:
        _delete_rag_record(request, f"application:{app_id}")
    return Response(status_code=204)


@router.get("/internships/{internship_id}/candidates", response_model=list[CandidateMatchOut])
def get_internship_candidates(
    internship_id: int,
    limit: int = Query(default=10, ge=1, le=50),
    db: Session = Depends(get_db),
    user: AuthUser | None = Depends(get_optional_user),
):
    if user is not None and user.role != "company":
        raise HTTPException(status_code=403, detail="Only company recruiters can view candidate rankings")
    internship = _internship_or_404(db, internship_id)
    students = [_to_student_profile(s) for s in db.scalars(select(Student).order_by(Student.id))]
    internship_profile = _to_internship_profile(internship)
    matches = recommend_candidates(internship_profile, students, limit=limit)
    return [CandidateMatchOut(**m.to_dict()) for m in matches]


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request, db: Session = Depends(get_db)):
    student = None
    if payload.student_id is not None:
        student = _student_or_404(db, payload.student_id)
    rows = _load_internships(db)
    turn = converse(
        message=payload.message,
        internships=[_to_internship_profile(item) for item in rows],
        session_id=payload.session_id,
        student=_to_student_profile(student) if student is not None else None,
        student_id=payload.student_id,
        limit=payload.limit,
    )
    reply = turn.reply
    application_out = None
    target = extract_apply_target(payload.message)
    if target:
        hits = [item for item in rows if titles_match(item.title, target)]
        if len(hits) > 1:
            names = ", ".join(item.title for item in hits)
            reply += f"\n\nMore than one internship matches that name: {names}. Use the full title."
        elif len(hits) == 1 and student is None:
            reply += "\n\nPass a student_id if you want me to record the application."
        elif len(hits) == 1 and student is not None:
            chosen = hits[0]
            existing = db.scalar(
                select(Application)
                .options(joinedload(Application.internship).joinedload(Internship.company))
                .where(
                    Application.student_id == student.id,
                    Application.internship_id == chosen.id,
                )
            )
            if existing is not None:
                reply += (
                    f"\n\nYou already have a {existing.status} application for "
                    f"{chosen.title} at {chosen.company_name}."
                )
                application_out = _application_out(existing)
            else:
                created = Application(
                    student_id=student.id,
                    internship_id=chosen.id,
                    status="applied",
                    note="Recorded from the Portal conversation.",
                )
                db.add(created)
                db.commit()
                db.refresh(created)
                created.internship = chosen
                created.student = student
                _sync_rag_if_active(request, lambda r: r.sync_application(created))
                reply += f"\n\nI recorded your application to {chosen.title} at {chosen.company_name}."
                application_out = _application_out(created)

    return ChatResponse(
        session_id=turn.session_id,
        reply=reply,
        profile=turn.profile,
        recommendations=[RecommendationOut(**match.to_dict()) for match in turn.matches],
        application=application_out,
    )


@router.post("/applications", response_model=ApplicationOut, status_code=201)
def create_application(
    payload: ApplicationCreate,
    request: Request,
    db: Session = Depends(get_db),
    user: AuthUser | None = Depends(get_optional_user),
):
    if user is not None:
        if user.role != "student" or user.id != payload.student_id:
            raise HTTPException(status_code=403, detail="Only the logged-in student can submit an application")
    student = _student_or_404(db, payload.student_id)
    internship = _internship_or_404(db, payload.internship_id)
    application = Application(
        student_id=student.id,
        internship_id=internship.id,
        status="applied",
        note=payload.note.strip(),
    )
    db.add(application)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="This student already applied to that internship")
    db.refresh(application)
    application.internship = internship
    application.student = student
    _sync_rag_if_active(request, lambda r: r.sync_application(application))
    return _application_out(application)


@router.get("/applications", response_model=list[ApplicationOut])
def list_applications(
    student_id: int | None = None,
    internship_id: int | None = None,
    db: Session = Depends(get_db),
    user: AuthUser | None = Depends(get_optional_user),
):
    query = select(Application).options(
        joinedload(Application.internship).joinedload(Internship.company),
        joinedload(Application.student),
    )
    if user is not None:
        if user.role == "student":
            if student_id is not None and student_id != user.id:
                raise HTTPException(status_code=403, detail="Students can only view their own applications")
            query = query.where(Application.student_id == user.id)
        elif user.role == "company":
            query = query.join(Internship).where(Internship.company_id == user.id)
    if student_id is not None:
        query = query.where(Application.student_id == student_id)
    if internship_id is not None:
        query = query.where(Application.internship_id == internship_id)
    rows = db.scalars(query.order_by(Application.id)).unique()
    return [_application_out(item) for item in rows]


@router.patch("/applications/{application_id}", response_model=ApplicationOut)
def update_application(
    application_id: int,
    payload: ApplicationUpdate,
    request: Request,
    db: Session = Depends(get_db),
    user: AuthUser | None = Depends(get_optional_user),
):
    application = db.scalar(
        select(Application)
        .options(
            joinedload(Application.internship).joinedload(Internship.company),
            joinedload(Application.student),
        )
        .where(Application.id == application_id)
    )
    if application is None:
        raise HTTPException(status_code=404, detail="Application not found")
    if user is not None:
        if user.role == "student":
            if application.student_id != user.id:
                raise HTTPException(status_code=403, detail="Not authorized to modify this application")
            if payload.status != "withdrawn":
                raise HTTPException(
                    status_code=403,
                    detail="Only company recruiters can shortlist or update hiring status",
                )
        elif user.role == "company":
            if application.internship is None or application.internship.company_id != user.id:
                raise HTTPException(status_code=403, detail="You can only shortlist applications for your own company")
    application.status = payload.status
    if payload.note is not None:
        application.note = payload.note.strip()
    db.commit()
    db.refresh(application)
    _sync_rag_if_active(request, lambda r: r.sync_application(application))
    return _application_out(application)


@router.post("/recruiter/shortlist", response_model=ApplicationOut)
def recruiter_shortlist_student(
    payload: RecruiterShortlistRequest,
    request: Request,
    db: Session = Depends(get_db),
    user: AuthUser = Depends(require_user),
):
    if user.role != "company":
        raise HTTPException(status_code=403, detail="Only company recruiters can shortlist candidates")
    internship = _internship_or_404(db, payload.internship_id)
    if internship.company_id != user.id:
        raise HTTPException(status_code=403, detail="You can only shortlist candidates for your own company's internships")
    student = _student_or_404(db, payload.student_id)

    existing = db.scalar(
        select(Application)
        .options(
            joinedload(Application.internship).joinedload(Internship.company),
            joinedload(Application.student),
        )
        .where(
            Application.student_id == student.id,
            Application.internship_id == internship.id,
        )
    )
    if existing is not None:
        existing.status = payload.status
        if payload.note.strip():
            existing.note = payload.note.strip()
        db.commit()
        db.refresh(existing)
        _sync_rag_if_active(request, lambda r: r.sync_application(existing))
        return _application_out(existing)

    created = Application(
        student_id=student.id,
        internship_id=internship.id,
        status=payload.status,
        note=payload.note.strip() or f"Shortlisted by {internship.company_name} after resume & skill review.",
    )
    db.add(created)
    db.commit()
    db.refresh(created)
    created.internship = internship
    created.student = student
    _sync_rag_if_active(request, lambda r: r.sync_application(created))
    return _application_out(created)


@router.delete("/applications/{application_id}", status_code=204)
def delete_application(
    application_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: AuthUser | None = Depends(get_optional_user),
):
    application = db.get(Application, application_id)
    if application is None:
        raise HTTPException(status_code=404, detail="Application not found")
    if user is not None:
        if user.role == "student" and application.student_id != user.id:
            raise HTTPException(status_code=403, detail="Not authorized")
        if user.role == "company":
            internship = db.get(Internship, application.internship_id)
            if internship is None or internship.company_id != user.id:
                raise HTTPException(status_code=403, detail="Not authorized")
    db.delete(application)
    db.commit()
    _delete_rag_record(request, f"application:{application_id}")
    return Response(status_code=204)


@router.get("/placement/summary")
def placement_summary(db: Session = Depends(get_db)):
    rows = list(db.scalars(select(Application)))
    counts = {status: 0 for status in PLACEMENT_STATUSES}
    for row in rows:
        counts[row.status] = counts.get(row.status, 0) + 1
    return {"total": len(rows), "by_status": counts}


@router.get("/analytics/skills", response_model=SkillAnalyticsOut)
def get_skill_analytics(db: Session = Depends(get_db)):
    students = [_to_student_profile(s) for s in db.scalars(select(Student).order_by(Student.id))]
    internships = [_to_internship_profile(i) for i in _load_internships(db)]
    return SkillAnalyticsOut(**compute_skill_analytics(students, internships))


@router.get("/students/{student_id}/skill-gap", response_model=StudentSkillGapOut)
def get_student_skill_gap(
    student_id: int,
    limit: int = Query(default=5, ge=1, le=20),
    db: Session = Depends(get_db),
    user: AuthUser | None = Depends(get_optional_user),
):
    _ensure_student_access(user, student_id)
    student = _student_or_404(db, student_id)
    internships = [_to_internship_profile(i) for i in _load_internships(db)]
    gap_data = compute_student_skill_gap(_to_student_profile(student), internships, limit=limit)
    return StudentSkillGapOut(**gap_data)


@router.post("/skills/extract", response_model=SkillExtractionResponse)
def extract_from_text(payload: SkillExtractionRequest):
    text = payload.text
    return SkillExtractionResponse(
        skills=extract_skills(text),
        major=extract_major(text),
        degree=extract_degree(text),
        year=extract_year(text),
    )


@router.post("/students/{student_id}/resume", response_model=StudentOut)
def upload_student_resume(
    student_id: int,
    payload: ResumeUploadRequest,
    request: Request,
    db: Session = Depends(get_db),
    user: AuthUser | None = Depends(get_optional_user),
):
    _ensure_student_owner(user, student_id)
    student = _student_or_404(db, student_id)
    text = payload.resume_text.strip()
    student.resume_text = text
    if payload.auto_update_profile:
        extracted_skills = extract_skills(text)
        current_skills = list(student.skills or [])
        for skill in extracted_skills:
            if skill not in current_skills:
                current_skills.append(skill)
        student.skills = current_skills
        if not student.major:
            major = extract_major(text)
            if major:
                student.major = major
        if not student.degree:
            degree = extract_degree(text)
            if degree:
                student.degree = degree
        if student.year is None:
            year = extract_year(text)
            if year:
                student.year = year
    db.commit()
    db.refresh(student)
    _sync_rag_if_active(request, lambda r: r.sync_student(student))
    return student


# ---------------------------------------------------------------------------
# Authenticated RAG & LangGraph Agentic AI Endpoints
# ---------------------------------------------------------------------------


def _apply_resume_update(student: Student, resume_text: str) -> None:
    cleaned = resume_text.strip()
    student.resume_text = cleaned
    extracted_skills = extract_skills(cleaned)
    current_skills = list(student.skills or [])
    for skill in extracted_skills:
        if skill not in current_skills:
            current_skills.append(skill)
    student.skills = current_skills
    if not student.major:
        major = extract_major(cleaned)
        if major:
            student.major = major
    if not student.degree:
        degree = extract_degree(cleaned)
        if degree:
            student.degree = degree
    if student.year is None:
        year = extract_year(cleaned)
        if year:
            student.year = year


@router.post("/ai/rag/reindex", response_model=RagReindexResponse)
def ai_rag_reindex(
    request: Request,
    db: Session = Depends(get_db),
    user: AuthUser = Depends(rate_limited_user),
):
    retriever = _rag_retriever(request)
    if retriever is None:
        raise HTTPException(status_code=503, detail="RAG retriever is not initialized")
    indexed = retriever.sync_all(db, reset=True)
    log_ai_event("rag_reindex", user, indexed_chunks=indexed)
    return RagReindexResponse(indexed_chunks=indexed, total_chunks=retriever.vector_store.count())


@router.post("/ai/rag/query", response_model=RagQueryResponse)
def ai_rag_query(
    payload: RagQueryRequest,
    request: Request,
    db: Session = Depends(get_db),
    user: AuthUser = Depends(rate_limited_user),
):
    _ensure_rag_indexed(request, db)
    rag_chain = getattr(request.app.state, "rag_chain", None)
    if rag_chain is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is not initialized")
    result = rag_chain.answer(
        query=payload.query,
        user=user,
        top_k=payload.top_k,
        doc_types=payload.doc_types,
    )
    log_ai_event("rag_query", user, top_k=payload.top_k, sources=len(result.sources), configured=result.configured)
    return RagQueryResponse(**result.to_dict())


@router.post("/ai/chat", response_model=AiChatResponse)
def ai_agent_chat(
    payload: AiChatRequest,
    request: Request,
    db: Session = Depends(get_db),
    user: AuthUser = Depends(rate_limited_user),
):
    _ensure_rag_indexed(request, db)
    agent_service = getattr(request.app.state, "agent_service", None)
    if agent_service is None:
        raise HTTPException(status_code=503, detail="Agent service is not initialized")
    result = agent_service.chat(
        db=db,
        user=user,
        message=payload.message,
        session_id=payload.session_id,
        selected_internship_id=payload.internship_id,
    )
    log_ai_event(
        "ai_chat",
        user,
        tools=len(result.tool_trace),
        recs=len(result.recommendations),
        sources=len(result.sources),
        configured=result.configured,
    )
    return AiChatResponse(**result.to_dict())


@router.post("/ai/resume/analyze", response_model=AiChatResponse)
def ai_analyze_resume(
    payload: ResumeAnalyzeRequest,
    request: Request,
    db: Session = Depends(get_db),
    user: AuthUser = Depends(rate_limited_user),
):
    if user.role != "student":
        raise HTTPException(status_code=403, detail="Resume self-analysis endpoint is restricted to authenticated students")
    _ensure_rag_indexed(request, db)
    student = _student_or_404(db, user.id)
    if payload.resume_text and payload.auto_update_profile:
        _apply_resume_update(student, payload.resume_text)
        db.commit()
        db.refresh(student)
        _sync_rag_if_active(request, lambda r: r.sync_student(student))

    agent_service = getattr(request.app.state, "agent_service", None)
    if agent_service is None:
        raise HTTPException(status_code=503, detail="Agent service is not initialized")
    result = agent_service.analyze_resume(
        db=db,
        user=user,
        resume_text=payload.resume_text,
        target_role=payload.target_role,
        internship_id=payload.internship_id,
    )
    log_ai_event("ai_resume_analyze", user, updated=payload.auto_update_profile, configured=result.configured)
    return AiChatResponse(**result.to_dict())


@router.post("/ai/resume/upload-analyze", response_model=AiChatResponse)
async def ai_upload_and_analyze_resume(
    request: Request,
    file: UploadFile = File(...),
    target_role: str = Form(default=""),
    auto_update_profile: bool = Form(default=True),
    db: Session = Depends(get_db),
    user: AuthUser = Depends(rate_limited_user),
):
    if user.role != "student":
        raise HTTPException(status_code=403, detail="Resume upload analysis is restricted to authenticated students")
    settings = getattr(request.app.state, "settings", None)
    max_bytes = settings.max_resume_upload_bytes if settings is not None else 2 * 1024 * 1024
    raw_bytes = await file.read(max_bytes + 1)
    try:
        extracted_text = extract_text_from_upload(file.filename or "", raw_bytes, max_bytes=max_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _ensure_rag_indexed(request, db)
    student = _student_or_404(db, user.id)
    if auto_update_profile:
        _apply_resume_update(student, extracted_text)
        db.commit()
        db.refresh(student)
        _sync_rag_if_active(request, lambda r: r.sync_student(student))

    agent_service = getattr(request.app.state, "agent_service", None)
    if agent_service is None:
        raise HTTPException(status_code=503, detail="Agent service is not initialized")
    result = agent_service.analyze_resume(
        db=db,
        user=user,
        resume_text=extracted_text,
        target_role=target_role,
    )
    log_ai_event("ai_resume_upload_analyze", user, updated=auto_update_profile, configured=result.configured)
    return AiChatResponse(**result.to_dict())


@router.post("/ai/skill-gap", response_model=AiChatResponse)
def ai_skill_gap_roadmap(
    payload: AiSkillGapRequest,
    request: Request,
    db: Session = Depends(get_db),
    user: AuthUser = Depends(rate_limited_user),
):
    if user.role != "student":
        raise HTTPException(status_code=403, detail="Personalized skill-gap roadmap endpoint is restricted to authenticated students")
    _ensure_rag_indexed(request, db)
    agent_service = getattr(request.app.state, "agent_service", None)
    if agent_service is None:
        raise HTTPException(status_code=503, detail="Agent service is not initialized")
    result = agent_service.skill_gap_roadmap(
        db=db,
        user=user,
        target_role=payload.target_role,
        internship_id=payload.internship_id,
    )
    log_ai_event("ai_skill_gap", user, configured=result.configured)
    return AiChatResponse(**result.to_dict())


@router.post("/ai/recommendations", response_model=AiChatResponse)
def ai_recommendations(
    payload: AiRecommendationRequest,
    request: Request,
    db: Session = Depends(get_db),
    user: AuthUser = Depends(rate_limited_user),
):
    if user.role != "student":
        raise HTTPException(status_code=403, detail="AI recommendations endpoint is restricted to authenticated students")
    _ensure_rag_indexed(request, db)
    agent_service = getattr(request.app.state, "agent_service", None)
    if agent_service is None:
        raise HTTPException(status_code=503, detail="Agent service is not initialized")
    result = agent_service.recommendations_with_explanation(
        db=db,
        user=user,
        internship_id=payload.internship_id,
        limit=payload.limit,
    )
    log_ai_event("ai_recommendations", user, recs=len(result.recommendations), configured=result.configured)
    return AiChatResponse(**result.to_dict())
