"""Turn a short conversation into a student profile and internship matches."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field

from app.matching import (
    InternshipProfile,
    Match,
    StudentProfile,
    compute_student_skill_gap,
    recommend,
)
from app.taxonomy import extract_degree, extract_major, extract_skills, extract_year

GREETING = re.compile(r"^(hi|hello|hey|good morning|good evening)\b[.! ]*$", re.IGNORECASE)
APPLY_TARGET = re.compile(r"\bapply\s+(?:to|for)\s+(.+)$", re.IGNORECASE)
LIST_INTENTS = re.compile(r"\b(list|show|what|browse|all)\s+(are\s+)?(the\s+)?(internships|openings|roles|jobs)\b", re.IGNORECASE)
SKILL_GAP_INTENTS = re.compile(r"\b(what\s+skills?\s+(should\s+i\s+learn|do\s+i\s+need|to\s+learn)|skill\s+gaps?|how\s+to\s+improve|skills\s+to\s+learn)\b", re.IGNORECASE)
RESET_WORDS = {"reset", "start over", "start again"}


@dataclass
class Session:
    id: str
    major: str | None = None
    degree: str | None = None
    year: int | None = None
    skills: list[str] = field(default_factory=list)
    resume_text: str = ""
    name: str = ""
    student_id: int | None = None


@dataclass
class ChatTurn:
    session_id: str
    reply: str
    profile: dict
    matches: list[Match]


SESSIONS: dict[str, Session] = {}


def extract_apply_target(message: str) -> str | None:
    match = APPLY_TARGET.search(message.strip())
    if not match:
        return None
    target = match.group(1).strip(" .!?")
    target = re.sub(r"^(the|a|an)\s+", "", target, flags=re.IGNORECASE)
    if target.lower() in {"internship", "internships", "a role", "this", "that"}:
        return None
    return target or None


def normalize_title(value: str) -> str:
    cleaned = value.lower()
    cleaned = re.sub(r"\bintern(ship)?\b", " ", cleaned)
    cleaned = re.sub(r"[^a-z0-9+.#\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def titles_match(title: str, target: str) -> bool:
    normal_title = normalize_title(title)
    normal_target = normalize_title(target)
    if len(normal_target) < 4 or len(normal_title) < 4:
        return False
    return normal_title in normal_target or normal_target in normal_title


def _absorb(session: Session, message: str) -> None:
    if session.year is None:
        session.year = extract_year(message)
    if session.major is None:
        session.major = extract_major(message)
    if session.degree is None:
        session.degree = extract_degree(message)
    for skill in extract_skills(message):
        if skill not in session.skills:
            session.skills.append(skill)
    should_keep = bool(extract_skills(message) or extract_major(message) or len(message) > 80)
    if should_keep:
        session.resume_text = (session.resume_text + "\n" + message.strip()).strip()


def _effective_profile(session: Session, student: StudentProfile | None) -> StudentProfile:
    major = session.major
    degree = session.degree
    year = session.year
    skills = list(session.skills)
    resume = session.resume_text
    coursework: list[str] = []
    name = session.name
    if student is not None:
        major = major or student.major
        degree = degree or student.degree
        year = year if year is not None else student.year
        name = name or student.name
        coursework = list(student.coursework)
        for skill in student.skills:
            if skill not in skills:
                skills.append(skill)
        if student.resume_text and student.resume_text not in resume:
            resume = (student.resume_text + "\n" + resume).strip()
    return StudentProfile(
        major=major,
        degree=degree,
        year=year,
        skills=skills,
        resume_text=resume,
        coursework=coursework,
        name=name,
    )


def _profile_dict(profile: StudentProfile, student_id: int | None) -> dict:
    return {
        "name": profile.name or None,
        "major": profile.major,
        "degree": profile.degree,
        "year": profile.year,
        "skills": profile.skills,
        "student_id": student_id,
    }


def _has_signal(profile: StudentProfile) -> bool:
    return bool(profile.skills) or len(profile.resume_text) > 40


def _format_matches(matches: list[Match]) -> str:
    if not matches:
        return (
            "I could not find a strong internship match yet. "
            "Add a few skills or a short project description and ask again."
        )
    lines = ["Here are internships that fit your profile:"]
    for index, match in enumerate(matches, start=1):
        reason = match.reasons[0] if match.reasons else "This role lines up with your profile."
        place = f", {match.location}" if match.location else ""
        lines.append(
            f"{index}. {match.title} at {match.company}{place} — {match.score:.0%} match. {reason}"
        )
    lines.append("Tell me more about your projects if you want a sharper match.")
    return "\n".join(lines)


def converse(
    message: str,
    internships: list[InternshipProfile],
    session_id: str | None = None,
    student: StudentProfile | None = None,
    student_id: int | None = None,
    limit: int = 3,
) -> ChatTurn:
    text = message.strip()
    if session_id and session_id in SESSIONS:
        session = SESSIONS[session_id]
    else:
        session = Session(id=session_id or uuid.uuid4().hex[:12])
        SESSIONS[session.id] = session

    if student_id is not None:
        session.student_id = student_id

    if text.lower() in RESET_WORDS:
        cleared = Session(id=session.id)
        SESSIONS[session.id] = cleared
        empty = StudentProfile()
        return ChatTurn(
            session_id=cleared.id,
            reply="Profile cleared. Tell me your major, year, and skills when you are ready.",
            profile=_profile_dict(empty, None),
            matches=[],
        )

    _absorb(session, text)
    profile = _effective_profile(session, student)
    profile_payload = _profile_dict(profile, session.student_id)

    if GREETING.match(text) and not _has_signal(profile):
        return ChatTurn(
            session_id=session.id,
            reply=(
                "Hello. I am Portal, the academia–industry assistant for skill mapping, "
                "internships, and placement. Tell me your major, year, and skills, or paste "
                "a short resume, and I will match you to internships."
            ),
            profile=profile_payload,
            matches=[],
        )

    if LIST_INTENTS.search(text):
        lines = [f"Here are {len(internships)} active internship openings in Portal:"]
        for idx, item in enumerate(internships, start=1):
            skills_str = ", ".join(item.required_skills) if item.required_skills else "General"
            lines.append(f"{idx}. {item.title} at {item.company} ({item.location or 'Remote'}) — Skills: {skills_str}")
        lines.append("\nTell me your background or skills (e.g., '3rd year CSE skilled in Python and SQL') to get personalized recommendations, or say 'apply to <title>'.")
        matches = recommend(profile, internships, limit=limit) if _has_signal(profile) else []
        return ChatTurn(
            session_id=session.id,
            reply="\n".join(lines),
            profile=profile_payload,
            matches=matches,
        )

    if SKILL_GAP_INTENTS.search(text):
        gap_info = compute_student_skill_gap(profile, internships, limit=5)
        rec_skills = gap_info.get("recommended_skills", [])
        if not rec_skills:
            reply = "You already cover most key skills required across available internships! Add more project details or consider applying directly."
        else:
            lines = ["Here are the highest-impact skills you can learn to unlock more opportunities:"]
            for idx, item in enumerate(rec_skills, start=1):
                roles = ", ".join(item["internships"][:2])
                lines.append(f"{idx}. {item['skill'].title()} — Required in {item['demand_count']} role(s) including {roles}.")
            lines.append("\nPick any skill above to start preparing, or say 'apply to <title>' to submit an application.")
            reply = "\n".join(lines)
        matches = recommend(profile, internships, limit=limit) if _has_signal(profile) else []
        return ChatTurn(
            session_id=session.id,
            reply=reply,
            profile=profile_payload,
            matches=matches,
        )

    if not _has_signal(profile):
        return ChatTurn(
            session_id=session.id,
            reply=(
                "Share your academic background and skills so I can map internships. "
                "For example: third year CSE, comfortable with Python, SQL, and machine learning."
            ),
            profile=profile_payload,
            matches=[],
        )

    matches = recommend(profile, internships, limit=limit)
    reply = _format_matches(matches)
    if not profile.major:
        reply += "\n\nShare your major and year when you can, so academic fit is part of the score."
    return ChatTurn(
        session_id=session.id,
        reply=reply,
        profile=profile_payload,
        matches=matches,
    )
