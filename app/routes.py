"""HTTP routes for profiles, recommendations, conversation, and placement."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, joinedload

from app.conversation import converse, extract_apply_target, titles_match
from app.matching import (
    CandidateMatch,
    InternshipProfile,
    StudentProfile,
    compute_skill_analytics,
    compute_student_skill_gap,
    recommend,
    recommend_candidates,
)
from app.models import Application, Company, Internship, Student
from app.schemas import (
    ApplicationCreate,
    ApplicationOut,
    ApplicationUpdate,
    CandidateMatchOut,
    ChatRequest,
    ChatResponse,
    CompanyCreate,
    CompanyOut,
    CompanyUpdate,
    InternshipCreate,
    InternshipOut,
    InternshipUpdate,
    RecommendationOut,
    ResumeUploadRequest,
    SkillAnalyticsOut,
    SkillExtractionRequest,
    SkillExtractionResponse,
    StudentCreate,
    StudentOut,
    StudentSkillGapOut,
    StudentUpdate,
)
from app.taxonomy import (
    canonicalize_major,
    extract_degree,
    extract_major,
    extract_skills,
    extract_year,
    normalize_skills,
)

router = APIRouter()
PLACEMENT_STATUSES = ("applied", "shortlisted", "offered", "placed", "withdrawn")


def get_db(request: Request):
    db = request.app.state.session_factory()
    try:
        yield db
    finally:
        db.close()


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


def _application_out(application: Application) -> ApplicationOut:
    internship = application.internship
    return ApplicationOut(
        id=application.id,
        student_id=application.student_id,
        internship_id=application.internship_id,
        internship_title=internship.title if internship is not None else "",
        company_name=internship.company_name if internship is not None else "",
        status=application.status,
        note=application.note or "",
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


@router.post("/students", response_model=StudentOut, status_code=201)
def create_student(payload: StudentCreate, db: Session = Depends(get_db)):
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
    )
    db.add(student)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="A student with this email already exists")
    db.refresh(student)
    return student


@router.get("/students", response_model=list[StudentOut])
def list_students(
    q: str | None = None,
    major: str | None = None,
    skill: str | None = None,
    db: Session = Depends(get_db),
):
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
def get_student(student_id: int, db: Session = Depends(get_db)):
    return _student_or_404(db, student_id)


@router.delete("/students/{student_id}", status_code=204)
def delete_student(student_id: int, db: Session = Depends(get_db)):
    student = _student_or_404(db, student_id)
    db.delete(student)
    db.commit()
    return Response(status_code=204)


@router.patch("/students/{student_id}", response_model=StudentOut)
def update_student(student_id: int, payload: StudentUpdate, db: Session = Depends(get_db)):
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
    return student


@router.get("/students/{student_id}/recommendations", response_model=list[RecommendationOut])
def recommend_for_student(
    student_id: int,
    limit: int = Query(default=5, ge=1, le=20),
    db: Session = Depends(get_db),
):
    student = _student_or_404(db, student_id)
    internships = [_to_internship_profile(item) for item in _load_internships(db)]
    matches = recommend(_to_student_profile(student), internships, limit=limit)
    return [RecommendationOut(**match.to_dict()) for match in matches]


@router.post("/companies", response_model=CompanyOut, status_code=201)
def create_company(payload: CompanyCreate, db: Session = Depends(get_db)):
    company = Company(name=payload.name.strip(), industry=payload.industry.strip(), website=payload.website.strip())
    db.add(company)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="A company with this name already exists")
    db.refresh(company)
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
def update_company(company_id: int, payload: CompanyUpdate, db: Session = Depends(get_db)):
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
    return company


@router.delete("/companies/{company_id}", status_code=204)
def delete_company(company_id: int, db: Session = Depends(get_db)):
    company = db.get(Company, company_id)
    if company is None:
        raise HTTPException(status_code=404, detail="Company not found")
    db.delete(company)
    db.commit()
    return Response(status_code=204)


@router.post("/internships", response_model=InternshipOut, status_code=201)
def create_internship(payload: InternshipCreate, db: Session = Depends(get_db)):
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
    return _internship_or_404(db, internship.id)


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
def update_internship(internship_id: int, payload: InternshipUpdate, db: Session = Depends(get_db)):
    internship = _internship_or_404(db, internship_id)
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
    return _internship_or_404(db, internship.id)


@router.delete("/internships/{internship_id}", status_code=204)
def delete_internship(internship_id: int, db: Session = Depends(get_db)):
    internship = _internship_or_404(db, internship_id)
    db.delete(internship)
    db.commit()
    return Response(status_code=204)


@router.get("/internships/{internship_id}/candidates", response_model=list[CandidateMatchOut])
def get_internship_candidates(
    internship_id: int,
    limit: int = Query(default=10, ge=1, le=50),
    db: Session = Depends(get_db),
):
    internship = _internship_or_404(db, internship_id)
    students = [_to_student_profile(s) for s in db.scalars(select(Student).order_by(Student.id))]
    internship_profile = _to_internship_profile(internship)
    matches = recommend_candidates(internship_profile, students, limit=limit)
    return [CandidateMatchOut(**m.to_dict()) for m in matches]


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, db: Session = Depends(get_db)):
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
def create_application(payload: ApplicationCreate, db: Session = Depends(get_db)):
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
    return _application_out(application)


@router.get("/applications", response_model=list[ApplicationOut])
def list_applications(
    student_id: int | None = None,
    internship_id: int | None = None,
    db: Session = Depends(get_db),
):
    query = select(Application).options(joinedload(Application.internship).joinedload(Internship.company))
    if student_id is not None:
        query = query.where(Application.student_id == student_id)
    if internship_id is not None:
        query = query.where(Application.internship_id == internship_id)
    rows = db.scalars(query.order_by(Application.id)).unique()
    return [_application_out(item) for item in rows]


@router.patch("/applications/{application_id}", response_model=ApplicationOut)
def update_application(application_id: int, payload: ApplicationUpdate, db: Session = Depends(get_db)):
    application = db.scalar(
        select(Application)
        .options(joinedload(Application.internship).joinedload(Internship.company))
        .where(Application.id == application_id)
    )
    if application is None:
        raise HTTPException(status_code=404, detail="Application not found")
    application.status = payload.status
    if payload.note is not None:
        application.note = payload.note.strip()
    db.commit()
    db.refresh(application)
    return _application_out(application)


@router.delete("/applications/{application_id}", status_code=204)
def delete_application(application_id: int, db: Session = Depends(get_db)):
    application = db.get(Application, application_id)
    if application is None:
        raise HTTPException(status_code=404, detail="Application not found")
    db.delete(application)
    db.commit()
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
):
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
    db: Session = Depends(get_db),
):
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
    return student
