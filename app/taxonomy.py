"""Canonical skills, majors, and light extractors for conversational input."""

from __future__ import annotations

import re

WORD_YEARS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "final": 4}

# Longer phrases must be listed before shorter ones that they contain.
SKILL_PHRASES: list[tuple[str, str]] = [
    ("natural language processing", "natural language processing"),
    ("machine learning", "machine learning"),
    ("deep learning", "deep learning"),
    ("data analysis", "data analysis"),
    ("data structures", "data structures"),
    ("financial modeling", "financial modeling"),
    ("financial modelling", "financial modeling"),
    ("embedded systems", "embedded systems"),
    ("product management", "product management"),
    ("computer vision", "computer vision"),
    ("artificial intelligence", "artificial intelligence"),
    ("microcontrollers", "microcontrollers"),
    ("solidworks", "solidworks"),
    ("javascript", "javascript"),
    ("typescript", "typescript"),
    ("node.js", "node.js"),
    ("nodejs", "node.js"),
    ("react.js", "react"),
    ("reactjs", "react"),
    ("power bi", "power bi"),
    ("powerbi", "power bi"),
    ("scikit-learn", "machine learning"),
    ("sklearn", "machine learning"),
    ("postgresql", "sql"),
    ("postgres", "sql"),
    ("mysql", "sql"),
    ("ms excel", "excel"),
    ("c plus plus", "c++"),
    ("c++", "c++"),
    ("cpp", "c++"),
    ("python", "python"),
    ("fastapi", "fastapi"),
    ("django", "django"),
    ("flask", "flask"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("react", "react"),
    ("excel", "excel"),
    ("tableau", "tableau"),
    ("figma", "figma"),
    ("matlab", "matlab"),
    ("docker", "docker"),
    ("kubernetes", "kubernetes"),
    ("linux", "linux"),
    ("statistics", "statistics"),
    ("accounting", "accounting"),
    ("communication", "communication"),
    ("html", "html"),
    ("css", "css"),
    ("sql", "sql"),
    ("git", "git"),
    ("java", "java"),
    ("cad", "cad"),
    ("aws", "aws"),
    ("nlp", "natural language processing"),
    ("ml", "machine learning"),
    ("js", "javascript"),
    ("ai", "artificial intelligence"),
    ("c", "c"),
]

MAJOR_PHRASES: list[tuple[str, str]] = [
    ("computer science and engineering", "Computer Science and Engineering"),
    ("electronics and communication engineering", "Electronics and Communication Engineering"),
    ("electrical and electronics engineering", "Electrical and Electronics Engineering"),
    ("information technology", "Information Technology"),
    ("computer applications", "Computer Applications"),
    ("business administration", "Business Administration"),
    ("mechanical engineering", "Mechanical Engineering"),
    ("electronics and communication", "Electronics and Communication Engineering"),
    ("electrical and electronics", "Electrical and Electronics Engineering"),
    ("computer science", "Computer Science and Engineering"),
    ("data science", "Data Science"),
    ("civil engineering", "Civil Engineering"),
    ("mechanical", "Mechanical Engineering"),
    ("economics", "Economics"),
    ("commerce", "Commerce"),
    ("b.com", "Commerce"),
    ("bcom", "Commerce"),
    ("cse", "Computer Science and Engineering"),
    ("ece", "Electronics and Communication Engineering"),
    ("eee", "Electrical and Electronics Engineering"),
    ("mba", "Business Administration"),
]

DEGREE_PHRASES: list[tuple[str, str]] = [
    ("b.tech", "B.Tech"),
    ("btech", "B.Tech"),
    ("m.tech", "M.Tech"),
    ("mtech", "M.Tech"),
    ("b.e.", "B.E."),
    ("b.sc", "B.Sc"),
    ("bsc", "B.Sc"),
    ("m.sc", "M.Sc"),
    ("b.com", "B.Com"),
    ("bcom", "B.Com"),
    ("mba", "MBA"),
    ("bca", "BCA"),
    ("mca", "MCA"),
]

RELATED_MAJORS: dict[str, set[str]] = {
    "Computer Science and Engineering": {
        "Information Technology",
        "Data Science",
        "Computer Applications",
    },
    "Information Technology": {
        "Computer Science and Engineering",
        "Data Science",
        "Computer Applications",
    },
    "Data Science": {
        "Computer Science and Engineering",
        "Information Technology",
    },
    "Computer Applications": {
        "Computer Science and Engineering",
        "Information Technology",
    },
    "Electronics and Communication Engineering": {
        "Electrical and Electronics Engineering",
    },
    "Electrical and Electronics Engineering": {
        "Electronics and Communication Engineering",
    },
    "Commerce": {"Economics", "Business Administration"},
    "Economics": {"Commerce", "Business Administration"},
    "Business Administration": {"Commerce", "Economics"},
}


def _phrase_pattern(phrase: str) -> str:
    return r"(?<!\w)" + re.escape(phrase.lower()) + r"(?!\w)"


def _extract_phrases(text: str, phrases: list[tuple[str, str]]) -> list[str]:
    remaining = text.lower()
    found: list[str] = []
    ordered = sorted(phrases, key=lambda item: len(item[0]), reverse=True)
    for phrase, canonical in ordered:
        pattern = _phrase_pattern(phrase)
        if re.search(pattern, remaining) and canonical not in found:
            found.append(canonical)
            remaining = re.sub(pattern, " ", remaining)
    return found


def extract_skills(text: str) -> list[str]:
    return _extract_phrases(text, SKILL_PHRASES)


def extract_major(text: str) -> str | None:
    found = _extract_phrases(text, MAJOR_PHRASES)
    return found[0] if found else None


def extract_degree(text: str) -> str | None:
    found = _extract_phrases(text, DEGREE_PHRASES)
    return found[0] if found else None


def extract_year(text: str) -> int | None:
    lowered = text.lower()
    word_match = re.search(r"\b(first|second|third|fourth|final)\s+year\b", lowered)
    if word_match:
        return WORD_YEARS[word_match.group(1)]
    digit_match = re.search(
        r"\b(?:year\s+([1-5])|([1-5])(?:st|nd|rd|th)?\s+year)\b",
        lowered,
    )
    if digit_match:
        return int(digit_match.group(1) or digit_match.group(2))
    return None


def canonicalize_major(value: str | None) -> str:
    if not value or not value.strip():
        return ""
    return extract_major(value) or value.strip()


def normalize_skills(skills: list[str]) -> list[str]:
    """Map known skills to canonical names and keep unfamiliar ones."""
    normalized: list[str] = []
    for skill in skills:
        extracted = extract_skills(skill)
        if extracted:
            for item in extracted:
                if item not in normalized:
                    normalized.append(item)
            continue
        cleaned = re.sub(r"\s+", " ", skill.strip().lower())
        if cleaned and cleaned not in normalized:
            normalized.append(cleaned)
    return normalized
