"""Conversation tests that do not need the database."""

from app.conversation import SESSIONS, converse, extract_apply_target
from app.matching import InternshipProfile


def _internships():
    return [
        InternshipProfile(
            id=1,
            title="Data Science Intern",
            company="Northline Labs",
            location="Bengaluru",
            description=(
                "Analyze operational data with Python, pandas, and SQL, and evaluate "
                "machine learning features."
            ),
            required_skills=["python", "sql", "machine learning", "pandas"],
            preferred_majors=["Computer Science and Engineering", "Data Science"],
            min_year=2,
        ),
        InternshipProfile(
            id=2,
            title="Mechanical Design Intern",
            company="Forge & Co",
            location="Pune",
            description="Prepare CAD models in SolidWorks for manufacturing changes.",
            required_skills=["cad", "solidworks"],
            preferred_majors=["Mechanical Engineering"],
        ),
    ]


def test_greeting_asks_for_background():
    turn = converse("hello", internships=_internships(), session_id="greet-1")
    assert turn.matches == []
    assert "major" in turn.reply.lower()


def test_one_message_builds_a_profile_and_ranks_data_work():
    SESSIONS.pop("cse-1", None)
    turn = converse(
        "I am a third year CSE student. I know Python, SQL, pandas, and machine learning.",
        internships=_internships(),
        session_id="cse-1",
    )
    assert turn.profile["major"] == "Computer Science and Engineering"
    assert turn.profile["year"] == 3
    assert "pandas" in turn.profile["skills"]
    assert turn.matches[0].title == "Data Science Intern"


def test_follow_up_keeps_earlier_skills():
    SESSIONS.pop("cse-2", None)
    converse(
        "Third year CSE. I know Python and SQL.",
        internships=_internships(),
        session_id="cse-2",
    )
    turn = converse(
        "I also know pandas and machine learning.",
        internships=_internships(),
        session_id="cse-2",
    )
    assert "python" in turn.profile["skills"]
    assert "machine learning" in turn.profile["skills"]
    assert turn.matches[0].title == "Data Science Intern"


def test_reset_clears_the_session():
    SESSIONS.pop("reset-1", None)
    converse("I know Python and SQL.", internships=_internships(), session_id="reset-1")
    turn = converse("reset", internships=_internships(), session_id="reset-1")
    assert turn.profile["skills"] == []
    assert turn.matches == []


def test_apply_phrase_extracts_a_title():
    assert extract_apply_target("Please apply to the Data Science Intern") == "Data Science Intern"
    assert extract_apply_target("How do I get better at Python?") is None
