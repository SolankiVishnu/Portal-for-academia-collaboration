"""Request and response shapes for the Portal API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _clean_email(value: str) -> str:
    email = value.strip().lower()
    if "@" not in email or email.startswith("@") or email.endswith("@") or " " in email:
        raise ValueError("Enter a valid email address")
    return email


class StudentCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    email: str
    major: str = ""
    degree: str = ""
    year: int | None = Field(default=None, ge=1, le=8)
    gpa: float | None = Field(default=None, ge=0, le=10)
    skills: list[str] = Field(default_factory=list)
    resume_text: str = ""
    coursework: list[str] = Field(default_factory=list)

    @field_validator("email")
    @classmethod
    def email_must_look_valid(cls, value: str) -> str:
        return _clean_email(value)


class StudentUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    major: str | None = None
    degree: str | None = None
    year: int | None = Field(default=None, ge=1, le=8)
    gpa: float | None = Field(default=None, ge=0, le=10)
    skills: list[str] | None = None
    resume_text: str | None = None
    coursework: list[str] | None = None


class StudentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    email: str
    major: str
    degree: str
    year: int | None
    gpa: float | None
    skills: list[str]
    resume_text: str
    coursework: list[str]


class CompanyCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    industry: str = ""
    website: str = ""


class CompanyOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    industry: str
    website: str


class InternshipCreate(BaseModel):
    company_id: int
    title: str = Field(min_length=1, max_length=200)
    description: str = ""
    location: str = ""
    required_skills: list[str] = Field(default_factory=list)
    preferred_majors: list[str] = Field(default_factory=list)
    min_year: int | None = Field(default=None, ge=1, le=8)
    stipend: str = ""
    duration_weeks: int = Field(default=8, ge=1, le=52)
    openings: int = Field(default=1, ge=1)


class InternshipOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    company_id: int
    company_name: str
    title: str
    description: str
    location: str
    required_skills: list[str]
    preferred_majors: list[str]
    min_year: int | None
    stipend: str
    duration_weeks: int
    openings: int


class RecommendationOut(BaseModel):
    internship_id: int
    title: str
    company: str
    location: str
    stipend: str
    score: float
    skill_score: float
    semantic_score: float
    academic_score: float
    matched_skills: list[str]
    missing_skills: list[str]
    reasons: list[str]


class ApplicationCreate(BaseModel):
    student_id: int
    internship_id: int
    note: str = ""


class ApplicationUpdate(BaseModel):
    status: str
    note: str | None = None

    @field_validator("status")
    @classmethod
    def known_status(cls, value: str) -> str:
        allowed = {"applied", "shortlisted", "offered", "placed", "withdrawn"}
        cleaned = value.strip().lower()
        if cleaned not in allowed:
            raise ValueError(f"Status must be one of: {', '.join(sorted(allowed))}")
        return cleaned


class ApplicationOut(BaseModel):
    id: int
    student_id: int
    internship_id: int
    internship_title: str
    company_name: str
    status: str
    note: str


class ProfileOut(BaseModel):
    name: str | None = None
    major: str | None = None
    degree: str | None = None
    year: int | None = None
    skills: list[str] = Field(default_factory=list)
    student_id: int | None = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str | None = None
    student_id: int | None = None
    limit: int = Field(default=3, ge=1, le=10)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "message": "I am a third year CSE student. I know Python, SQL, and machine learning.",
            }
        }
    )


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    profile: ProfileOut
    recommendations: list[RecommendationOut]
    application: ApplicationOut | None = None
