"""Persistence for students, companies, internships, and placement applications."""

from __future__ import annotations

from sqlalchemy import ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import JSON

from app.database import Base


class Student(Base):
    __tablename__ = "students"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    major: Mapped[str] = mapped_column(String(200), default="")
    degree: Mapped[str] = mapped_column(String(80), default="")
    year: Mapped[int | None] = mapped_column(nullable=True)
    gpa: Mapped[float | None] = mapped_column(nullable=True)
    skills: Mapped[list] = mapped_column(JSON, default=list)
    resume_text: Mapped[str] = mapped_column(Text, default="")
    coursework: Mapped[list] = mapped_column(JSON, default=list)
    password_hash: Mapped[str] = mapped_column(String(255), default="")

    applications: Mapped[list[Application]] = relationship(back_populates="student", cascade="all, delete-orphan")


class Company(Base):
    __tablename__ = "companies"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, default="")
    industry: Mapped[str] = mapped_column(String(120), default="")
    website: Mapped[str] = mapped_column(String(300), default="")
    password_hash: Mapped[str] = mapped_column(String(255), default="")

    internships: Mapped[list[Internship]] = relationship(back_populates="company", cascade="all, delete-orphan")


class Internship(Base):
    __tablename__ = "internships"

    id: Mapped[int] = mapped_column(primary_key=True)
    company_id: Mapped[int] = mapped_column(ForeignKey("companies.id"))
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text, default="")
    location: Mapped[str] = mapped_column(String(120), default="")
    required_skills: Mapped[list] = mapped_column(JSON, default=list)
    preferred_majors: Mapped[list] = mapped_column(JSON, default=list)
    min_year: Mapped[int | None] = mapped_column(nullable=True)
    stipend: Mapped[str] = mapped_column(String(80), default="")
    duration_weeks: Mapped[int] = mapped_column(default=8)
    openings: Mapped[int] = mapped_column(default=1)

    company: Mapped[Company] = relationship(back_populates="internships")
    applications: Mapped[list[Application]] = relationship(back_populates="internship", cascade="all, delete-orphan")

    @property
    def company_name(self) -> str:
        return self.company.name if self.company is not None else ""


class Application(Base):
    __tablename__ = "applications"
    __table_args__ = (UniqueConstraint("student_id", "internship_id", name="uq_application"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("students.id"))
    internship_id: Mapped[int] = mapped_column(ForeignKey("internships.id"))
    status: Mapped[str] = mapped_column(String(32), default="applied")
    note: Mapped[str] = mapped_column(Text, default="")

    student: Mapped[Student] = relationship(back_populates="applications")
    internship: Mapped[Internship] = relationship(back_populates="applications")
