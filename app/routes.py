"""HTTP routes for profiles, recommendations, conversation, and placement."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, joinedload

from app.conversation import converse, extract_apply_target, titles_match
from app.matching import InternshipProfile, StudentProfile, recommend
from app.models import Application, Company, Internship, Student
from app.schemas import (
    ApplicationCreate,
    ApplicationOut,
    ApplicationUpdate,
    ChatRequest,
    ChatResponse,
    CompanyCreate,
    CompanyOut,
    InternshipCreate,
    InternshipOut,
    RecommendationOut,
    StudentCreate,
    StudentOut,
    StudentUpdate,
)
from app.taxonomy import canonicalize_major, normalize_skills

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
        name=student.name,
        major=student.major or None,
        degree=student.degree or None,
        year=student.year,
        skills=list(student.skills or []),
        resume_text=student.resume_text or "",
        coursework=list(student.coursework or []),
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
def root():
    return {
        "name": "Portal",
        "full_name": "Portal for Academia - Industry collaboration for Skill Mapping, Internships and Placement",
        "description": (
            "Conversational and semantic recommendation engine mapping student skills, "
            "resumes, and academic backgrounds to industry internship opportunities."
        ),
        "docs": "/docs",
    }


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
def list_students(db: Session = Depends(get_db)):
    return list(db.scalars(select(Student).order_by(Student.id)))


@router.get("/students/{student_id}", response_model=StudentOut)
def get_student(student_id: int, db: Session = Depends(get_db)):
    return _student_or_404(db, student_id)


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
def list_internships(db: Session = Depends(get_db)):
    return _load_internships(db)


@router.get("/internships/{internship_id}", response_model=InternshipOut)
def get_internship(internship_id: int, db: Session = Depends(get_db)):
    return _internship_or_404(db, internship_id)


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


@router.get("/placement/summary")
def placement_summary(db: Session = Depends(get_db)):
    rows = list(db.scalars(select(Application)))
    counts = {status: 0 for status in PLACEMENT_STATUSES}
    for row in rows:
        counts[row.status] = counts.get(row.status, 0) + 1
    return {"total": len(rows), "by_status": counts}
