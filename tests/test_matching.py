"""Unit tests for skill extraction and internship scoring."""

from app.matching import (
    ACADEMIC_WEIGHT,
    SEMANTIC_WEIGHT,
    SKILL_WEIGHT,
    InternshipProfile,
    StudentProfile,
    recommend,
    score_pair,
)
from app.taxonomy import extract_degree, extract_major, extract_skills, extract_year


def test_weights_cover_the_whole_score():
    assert round(SKILL_WEIGHT + SEMANTIC_WEIGHT + ACADEMIC_WEIGHT, 2) == 1


def test_extracts_academic_background_and_skills():
    message = "I am a third year B.Tech CSE student. I know Python, SQL, and machine learning."
    assert extract_year(message) == 3
    assert extract_major(message) == "Computer Science and Engineering"
    assert extract_degree(message) == "B.Tech"
    assert extract_skills(message) == ["machine learning", "python", "sql"]


def test_skill_coverage_and_academic_fit():
    student = StudentProfile(
        major="Computer Science and Engineering",
        year=3,
        skills=["python", "sql", "machine learning"],
    )
    internship = InternshipProfile(
        id=1,
        title="Data Science Intern",
        company="Northline Labs",
        description="Python and SQL analytics",
        required_skills=["python", "sql", "machine learning", "pandas"],
        preferred_majors=["Computer Science and Engineering"],
        min_year=2,
    )
    match = score_pair(student, internship, semantic_score=0.0)
    assert match.skill_score == 0.75
    assert match.matched_skills == ["python", "sql", "machine learning"]
    assert match.missing_skills == ["pandas"]
    assert match.academic_score == 1
    assert match.score == round(0.60 * 0.75 + 0.15 * 1, 4)


def test_full_profile_prefers_the_skill_aligned_internship():
    student = StudentProfile(
        major="Electronics and Communication Engineering",
        year=4,
        skills=["c", "embedded systems", "microcontrollers"],
        resume_text="Programmed microcontrollers in C and tested embedded systems firmware.",
    )
    internships = [
        InternshipProfile(
            id=1,
            title="Data Science Intern",
            company="Northline Labs",
            description="Analyze tables with Python, pandas, SQL, and machine learning.",
            required_skills=["python", "sql", "machine learning", "pandas"],
            preferred_majors=["Computer Science and Engineering"],
        ),
        InternshipProfile(
            id=2,
            title="Embedded Systems Intern",
            company="Voltgrid",
            description="Write C firmware for microcontrollers and test embedded systems.",
            required_skills=["c", "embedded systems", "microcontrollers"],
            preferred_majors=["Electronics and Communication Engineering"],
            min_year=3,
        ),
    ]
    matches = recommend(student, internships, limit=2)
    assert matches[0].title == "Embedded Systems Intern"
    assert matches[0].skill_score == 1
