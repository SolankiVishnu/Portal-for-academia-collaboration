"""Example academia and industry records so the API is usable on first launch."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.auth import hash_password
from app.models import Company, Internship, Student

COMPANIES = [
    {"name": "Northline Labs", "email": "hr@northline.example", "industry": "Software", "website": "https://northline.example"},
    {"name": "Lexora", "email": "hr@lexora.example", "industry": "Artificial intelligence", "website": "https://lexora.example"},
    {"name": "Helios Capital", "email": "hr@helios.example", "industry": "Financial services", "website": "https://helios.example"},
    {"name": "Voltgrid", "email": "hr@voltgrid.example", "industry": "Electronics", "website": "https://voltgrid.example"},
    {"name": "Forge & Co", "email": "hr@forge.example", "industry": "Manufacturing", "website": "https://forge.example"},
]

INTERNSHIPS = [
    {
        "company": "Northline Labs",
        "title": "Data Science Intern",
        "location": "Bengaluru",
        "stipend": "₹30,000 / month",
        "duration_weeks": 12,
        "openings": 3,
        "min_year": 2,
        "required_skills": ["python", "sql", "machine learning", "pandas"],
        "preferred_majors": [
            "Computer Science and Engineering",
            "Information Technology",
            "Data Science",
        ],
        "description": (
            "Analyze operational data with Python, pandas, and SQL, and help evaluate "
            "machine learning features for demand forecasts. You will work with the "
            "analytics team on a student-facing placement dataset."
        ),
    },
    {
        "company": "Northline Labs",
        "title": "Backend Engineering Intern",
        "location": "Bengaluru",
        "stipend": "₹28,000 / month",
        "duration_weeks": 12,
        "openings": 2,
        "min_year": 2,
        "required_skills": ["python", "fastapi", "sql", "git"],
        "preferred_majors": [
            "Computer Science and Engineering",
            "Information Technology",
            "Computer Applications",
        ],
        "description": (
            "Build internal APIs with Python and FastAPI, write SQL queries, and use Git "
            "in code review. The team ships services used by campus hiring partners."
        ),
    },
    {
        "company": "Northline Labs",
        "title": "Frontend Engineering Intern",
        "location": "Remote",
        "stipend": "₹25,000 / month",
        "duration_weeks": 8,
        "openings": 2,
        "min_year": 2,
        "required_skills": ["javascript", "react", "html", "css"],
        "preferred_majors": [
            "Computer Science and Engineering",
            "Information Technology",
            "Computer Applications",
        ],
        "description": (
            "Implement accessible React screens in JavaScript, HTML, and CSS for the "
            "campus hiring portal."
        ),
    },
    {
        "company": "Lexora",
        "title": "NLP Research Intern",
        "location": "Bengaluru",
        "stipend": "₹35,000 / month",
        "duration_weeks": 12,
        "openings": 1,
        "min_year": 3,
        "required_skills": ["python", "natural language processing", "machine learning"],
        "preferred_majors": [
            "Computer Science and Engineering",
            "Data Science",
            "Information Technology",
        ],
        "description": (
            "Prototype retrieval and classification features with Python, machine learning, "
            "and natural language processing over internship descriptions."
        ),
    },
    {
        "company": "Helios Capital",
        "title": "Finance Analyst Intern",
        "location": "Mumbai",
        "stipend": "₹22,000 / month",
        "duration_weeks": 8,
        "openings": 2,
        "min_year": 2,
        "required_skills": ["excel", "financial modeling", "accounting"],
        "preferred_majors": ["Commerce", "Economics", "Business Administration"],
        "description": (
            "Support the research desk with Excel models, financial modeling, and basic "
            "accounting checks on portfolio companies."
        ),
    },
    {
        "company": "Voltgrid",
        "title": "Embedded Systems Intern",
        "location": "Hyderabad",
        "stipend": "₹24,000 / month",
        "duration_weeks": 12,
        "openings": 2,
        "min_year": 3,
        "required_skills": ["c", "embedded systems", "microcontrollers"],
        "preferred_majors": [
            "Electronics and Communication Engineering",
            "Electrical and Electronics Engineering",
        ],
        "description": (
            "Write C firmware for microcontrollers and help test embedded systems in the lab."
        ),
    },
    {
        "company": "Forge & Co",
        "title": "Mechanical Design Intern",
        "location": "Pune",
        "stipend": "₹18,000 / month",
        "duration_weeks": 8,
        "openings": 2,
        "min_year": 2,
        "required_skills": ["cad", "solidworks"],
        "preferred_majors": ["Mechanical Engineering"],
        "description": (
            "Prepare CAD models in SolidWorks for shop-floor manufacturing changes."
        ),
    },
]

STUDENTS = [
    {
        "name": "Ananya Rao",
        "email": "ananya.rao@example.edu",
        "major": "Computer Science and Engineering",
        "degree": "B.Tech",
        "year": 3,
        "gpa": 8.6,
        "skills": ["python", "sql", "machine learning", "pandas"],
        "coursework": ["Database Systems", "Machine Learning"],
        "resume_text": (
            "Built a student performance dashboard in Python and pandas. Cleaned placement "
            "survey data with SQL and trained a machine learning model to estimate internship fit."
        ),
    },
    {
        "name": "Rohan Iyer",
        "email": "rohan.iyer@example.edu",
        "major": "Electronics and Communication Engineering",
        "degree": "B.Tech",
        "year": 4,
        "gpa": 8.1,
        "skills": ["c", "embedded systems", "microcontrollers"],
        "coursework": ["Embedded Systems", "Digital Electronics"],
        "resume_text": (
            "Programmed microcontrollers in C for a sensor node and tested embedded systems "
            "firmware with the robotics club."
        ),
    },
    {
        "name": "Meera Shah",
        "email": "meera.shah@example.edu",
        "major": "Commerce",
        "degree": "B.Com",
        "year": 2,
        "gpa": 8.4,
        "skills": ["excel", "financial modeling", "accounting"],
        "coursework": ["Cost Accounting", "Financial Management"],
        "resume_text": (
            "Prepared financial models in Excel for a college investment club and supported "
            "monthly accounting closes."
        ),
    },
]


def seed_if_empty(db: Session) -> None:
    count = db.scalar(select(func.count()).select_from(Student))
    if count:
        return

    default_company_pw = hash_password("company123")
    default_student_pw = hash_password("student123")

    companies = {
        item["name"]: Company(
            name=item["name"],
            email=item["email"],
            industry=item["industry"],
            website=item["website"],
            password_hash=default_company_pw,
        )
        for item in COMPANIES
    }
    db.add_all(companies.values())
    db.flush()

    for item in INTERNSHIPS:
        payload = dict(item)
        company_name = payload.pop("company")
        db.add(Internship(company_id=companies[company_name].id, **payload))

    for item in STUDENTS:
        db.add(Student(password_hash=default_student_pw, **item))

    db.commit()
