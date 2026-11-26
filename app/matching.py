"""Score how well a student profile fits each internship."""

from __future__ import annotations

from collections import Counter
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
    id: int | None = None
    email: str = ""
    gpa: float | None = None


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


@dataclass
class CandidateMatch:
    student_id: int
    name: str
    email: str
    major: str
    degree: str
    year: int | None
    gpa: float | None
    score: float
    skill_score: float
    semantic_score: float
    academic_score: float
    matched_skills: list[str]
    missing_skills: list[str]
    reasons: list[str]
    skills: list[str] = field(default_factory=list)
    resume_text: str = ""

    def to_dict(self) -> dict:
        return {
            "student_id": self.student_id,
            "name": self.name,
            "email": self.email,
            "major": self.major,
            "degree": self.degree,
            "year": self.year,
            "gpa": self.gpa,
            "score": self.score,
            "skill_score": self.skill_score,
            "semantic_score": self.semantic_score,
            "academic_score": self.academic_score,
            "matched_skills": self.matched_skills,
            "missing_skills": self.missing_skills,
            "reasons": self.reasons,
            "skills": self.skills,
            "resume_text": self.resume_text,
        }


def recommend_candidates(
    internship: InternshipProfile,
    students: list[StudentProfile],
    limit: int = 10,
) -> list[CandidateMatch]:
    """Score all students against a specific internship to find top talent."""
    if not students or limit < 1:
        return []
    similarities = semantic_scores(
        internship_document(internship),
        [student_document(item) for item in students],
    )
    ranked: list[CandidateMatch] = []
    for student, similarity in zip(students, similarities):
        match = score_pair(student, internship, similarity)
        ranked.append(
            CandidateMatch(
                student_id=student.id or 0,
                name=student.name or "Anonymous",
                email=student.email,
                major=student.major or "",
                degree=student.degree or "",
                year=student.year,
                gpa=student.gpa,
                score=match.score,
                skill_score=match.skill_score,
                semantic_score=match.semantic_score,
                academic_score=match.academic_score,
                matched_skills=match.matched_skills,
                missing_skills=match.missing_skills,
                reasons=match.reasons,
                skills=list(student.skills),
                resume_text=student.resume_text or "",
            )
        )
    ranked.sort(key=lambda item: (-item.score, item.name))
    return ranked[:limit]


def compute_skill_analytics(
    students: list[StudentProfile],
    internships: list[InternshipProfile],
) -> dict:
    """Analyze macro skill supply vs demand across academia and industry."""
    demand_counts: Counter[str] = Counter()
    major_demand: Counter[str] = Counter()
    for item in internships:
        for skill in item.required_skills:
            if skill:
                demand_counts[skill] += 1
        for major in item.preferred_majors:
            if major:
                major_demand[major] += 1

    supply_counts: Counter[str] = Counter()
    student_majors: Counter[str] = Counter()
    for item in students:
        for skill in collected_skills(item):
            if skill:
                supply_counts[skill] += 1
        if item.major:
            student_majors[item.major] += 1

    total_internships = len(internships)
    total_students = len(students)

    demand_list = [
        {
            "skill": skill,
            "count": count,
            "percentage": round(count / total_internships * 100, 1) if total_internships else 0.0,
        }
        for skill, count in demand_counts.most_common()
    ]

    supply_list = [
        {
            "skill": skill,
            "count": count,
            "percentage": round(count / total_students * 100, 1) if total_students else 0.0,
        }
        for skill, count in supply_counts.most_common()
    ]

    # Gaps: High demand but low supply
    all_demand_skills = set(demand_counts.keys())
    gaps = []
    for skill in all_demand_skills:
        d = demand_counts[skill]
        s = supply_counts[skill]
        gaps.append({
            "skill": skill,
            "demand": d,
            "supply": s,
            "gap": d - s,
        })
    gaps.sort(key=lambda x: (-x["gap"], -x["demand"], x["skill"]))

    return {
        "total_internships": total_internships,
        "total_students": total_students,
        "demand": demand_list,
        "supply": supply_list,
        "skill_gaps": gaps,
        "top_majors_demanded": [
            {"major": major, "count": count} for major, count in major_demand.most_common()
        ],
        "top_student_majors": [
            {"major": major, "count": count} for major, count in student_majors.most_common()
        ],
    }


def compute_student_skill_gap(
    student: StudentProfile,
    internships: list[InternshipProfile],
    limit: int = 5,
) -> dict:
    """Identify which skills a specific student should learn next to maximize internship eligibility."""
    cur_skills = set(collected_skills(student))
    missing_skill_stats: dict[str, dict] = {}

    for internship in internships:
        required = [s for s in internship.required_skills if s]
        for skill in required:
            if skill not in cur_skills:
                if skill not in missing_skill_stats:
                    missing_skill_stats[skill] = {
                        "skill": skill,
                        "demand_count": 0,
                        "internships": [],
                        "potential_boost": 0.0,
                    }
                missing_skill_stats[skill]["demand_count"] += 1
                missing_skill_stats[skill]["internships"].append(internship.title)
                # Skill weight contribution
                boost = SKILL_WEIGHT * (1.0 / len(required))
                missing_skill_stats[skill]["potential_boost"] += boost

    recommendations = list(missing_skill_stats.values())
    for item in recommendations:
        item["potential_boost"] = round(item["potential_boost"] / max(1, len(internships)), 4)
    recommendations.sort(key=lambda x: (-x["demand_count"], -x["potential_boost"], x["skill"]))

    return {
        "student_id": student.id,
        "current_skills": sorted(list(cur_skills)),
        "recommended_skills": recommendations[:limit],
    }
