"""Score how well a student profile fits each internship."""

from __future__ import annotations

from dataclasses import dataclass, field

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.taxonomy import RELATED_MAJORS, extract_skills

SKILL_WEIGHT = 0.60
SEMANTIC_WEIGHT = 0.25
ACADEMIC_WEIGHT = 0.15


@dataclass
class StudentProfile:
    major: str | None = None
    degree: str | None = None
    year: int | None = None
    skills: list[str] = field(default_factory=list)
    resume_text: str = ""
    coursework: list[str] = field(default_factory=list)
    interests: str = ""
    name: str = ""


@dataclass
class InternshipProfile:
    id: int
    title: str
    company: str
    description: str
    location: str = ""
    required_skills: list[str] = field(default_factory=list)
    preferred_majors: list[str] = field(default_factory=list)
    min_year: int | None = None
    stipend: str = ""


@dataclass
class Match:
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

    def to_dict(self) -> dict:
        return {
            "internship_id": self.internship_id,
            "title": self.title,
            "company": self.company,
            "location": self.location,
            "stipend": self.stipend,
            "score": self.score,
            "skill_score": self.skill_score,
            "semantic_score": self.semantic_score,
            "academic_score": self.academic_score,
            "matched_skills": self.matched_skills,
            "missing_skills": self.missing_skills,
            "reasons": self.reasons,
        }


def collected_skills(student: StudentProfile) -> list[str]:
    """Listed skills plus skills mentioned in the resume and coursework."""
    combined: list[str] = []
    source = " ".join(
        [
            " ".join(student.skills),
            student.resume_text,
            " ".join(student.coursework),
            student.interests,
        ]
    )
    for skill in list(student.skills) + extract_skills(source):
        if skill not in combined:
            combined.append(skill)
    return combined


def student_document(student: StudentProfile) -> str:
    parts = [
        student.major or "",
        student.degree or "",
        " ".join(collected_skills(student)),
        " ".join(student.coursework),
        student.resume_text,
        student.interests,
    ]
    return " ".join(part.strip() for part in parts if part and part.strip())


def internship_document(internship: InternshipProfile) -> str:
    parts = [
        internship.title,
        internship.description,
        " ".join(internship.required_skills),
        " ".join(internship.preferred_majors),
        internship.location,
    ]
    return " ".join(part.strip() for part in parts if part and part.strip())


def semantic_scores(query: str, documents: list[str]) -> list[float]:
    if not documents:
        return []
    if not query.strip():
        return [0.0] * len(documents)
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        matrix = vectorizer.fit_transform([query, *documents])
    except ValueError:
        return [0.0] * len(documents)
    similarities = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    return [float(max(0.0, min(1.0, value))) for value in similarities]


def academic_fit(
    major: str | None,
    year: int | None,
    preferred_majors: list[str],
    min_year: int | None,
) -> tuple[float, list[str]]:
    reasons: list[str] = []
    preferred = [item for item in preferred_majors if item]
    if not preferred:
        major_score = 0.7
    elif not major:
        major_score = 0.45
    elif major in preferred:
        major_score = 1.0
        reasons.append(f"{major} is a preferred major for this internship.")
    elif RELATED_MAJORS.get(major, set()) & set(preferred):
        major_score = 0.7
        reasons.append(f"{major} is related to the majors this internship prefers.")
    else:
        major_score = 0.2
        reasons.append(f"This role prefers {', '.join(preferred)}.")

    if min_year is None or year is None:
        year_score = 0.7
    elif year >= min_year:
        year_score = 1.0
        reasons.append(f"Year {year} meets the minimum year ({min_year}).")
    else:
        year_score = 0.3
        reasons.append(f"This internship prefers year {min_year} or later; profile is year {year}.")

    return (0.75 * major_score) + (0.25 * year_score), reasons


def score_pair(
    student: StudentProfile,
    internship: InternshipProfile,
    semantic_score: float,
) -> Match:
    skills = collected_skills(student)
    required = [skill for skill in internship.required_skills if skill]
    matched = [skill for skill in required if skill in skills]
    missing = [skill for skill in required if skill not in skills]
    skill_score = (len(matched) / len(required)) if required else 0.5

    academic_score, academic_reasons = academic_fit(
        student.major,
        student.year,
        internship.preferred_majors,
        internship.min_year,
    )
    score = (
        SKILL_WEIGHT * skill_score
        + SEMANTIC_WEIGHT * semantic_score
        + ACADEMIC_WEIGHT * academic_score
    )

    reasons: list[str] = []
    if required:
        if matched:
            reasons.append(
                f"Covers {len(matched)} of {len(required)} required skills: {', '.join(matched)}."
            )
        else:
            reasons.append("None of the required skills are on this profile yet.")
        if missing:
            reasons.append(f"Still missing: {', '.join(missing)}.")
    if semantic_score >= 0.15:
        reasons.append("Resume and academic wording overlaps this internship description.")
    reasons.extend(academic_reasons)

    return Match(
        internship_id=internship.id,
        title=internship.title,
        company=internship.company,
        location=internship.location,
        stipend=internship.stipend,
        score=round(float(score), 4),
        skill_score=round(float(skill_score), 4),
        semantic_score=round(float(semantic_score), 4),
        academic_score=round(float(academic_score), 4),
        matched_skills=matched,
        missing_skills=missing,
        reasons=reasons[:4],
    )


def recommend(
    student: StudentProfile,
    internships: list[InternshipProfile],
    limit: int = 5,
) -> list[Match]:
    if not internships or limit < 1:
        return []
    similarities = semantic_scores(
        student_document(student),
        [internship_document(item) for item in internships],
    )
    ranked = [
        score_pair(student, internship, similarity)
        for internship, similarity in zip(internships, similarities)
    ]
    ranked.sort(key=lambda match: (-match.score, match.title))
    return ranked[:limit]
