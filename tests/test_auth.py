"""Tests for student/company authentication and strict role separation."""

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture()
def client():
    app = create_app("sqlite://")
    with TestClient(app) as test_client:
        yield test_client


def _auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_seeded_student_and_company_login(client):
    s_login = client.post(
        "/auth/student/login",
        json={"email": "ananya.rao@example.edu", "password": "student123"},
    )
    assert s_login.status_code == 200
    s_body = s_login.json()
    assert s_body["role"] == "student"
    assert s_body["student"]["name"] == "Ananya Rao"

    c_login = client.post(
        "/auth/company/login",
        json={"email": "hr@northline.example", "password": "company123"},
    )
    assert c_login.status_code == 200
    c_body = c_login.json()
    assert c_body["role"] == "company"
    assert c_body["company"]["name"] == "Northline Labs"

    me = client.get("/auth/me", headers=_auth_headers(c_body["access_token"]))
    assert me.status_code == 200
    assert me.json()["name"] == "Northline Labs"


def test_student_portal_isolation_and_no_shortlisting(client):
    ananya = client.post(
        "/auth/student/login",
        json={"email": "ananya.rao@example.edu", "password": "student123"},
    ).json()
    rohan = client.post(
        "/auth/student/login",
        json={"email": "rohan.iyer@example.edu", "password": "student123"},
    ).json()

    a_headers = _auth_headers(ananya["access_token"])

    # Student cannot browse all students or view another student's profile
    assert client.get("/students", headers=a_headers).status_code == 403
    assert client.get(f"/students/{rohan['user_id']}", headers=a_headers).status_code == 403
    assert client.patch(
        f"/students/{rohan['user_id']}",
        json={"major": "Hacked"},
        headers=a_headers,
    ).status_code == 403

    # Student CAN access their own profile
    own = client.get(f"/students/{ananya['user_id']}", headers=a_headers)
    assert own.status_code == 200
    assert own.json()["email"] == "ananya.rao@example.edu"

    # Student cannot post internships or view candidate rankings
    internships = client.get("/internships").json()
    ds = next(i for i in internships if i["title"] == "Data Science Intern")
    assert client.get(f"/internships/{ds['id']}/candidates", headers=a_headers).status_code == 403
    assert client.post(
        "/internships",
        json={"company_id": 1, "title": "Fake Role"},
        headers=a_headers,
    ).status_code == 403

    # Student applies to Data Science Intern
    app_res = client.post(
        "/applications",
        json={"student_id": ananya["user_id"], "internship_id": ds["id"]},
        headers=a_headers,
    )
    assert app_res.status_code == 201
    app_id = app_res.json()["id"]

    # Student CANNOT shortlist themselves or call /recruiter/shortlist
    shortlist_attempt = client.patch(
        f"/applications/{app_id}",
        json={"status": "shortlisted"},
        headers=a_headers,
    )
    assert shortlist_attempt.status_code == 403
    assert client.post(
        "/recruiter/shortlist",
        json={"student_id": ananya["user_id"], "internship_id": ds["id"], "status": "shortlisted"},
        headers=a_headers,
    ).status_code == 403

    # Student CAN withdraw their own application
    withdraw = client.patch(
        f"/applications/{app_id}",
        json={"status": "withdrawn"},
        headers=a_headers,
    )
    assert withdraw.status_code == 200
    assert withdraw.json()["status"] == "withdrawn"


def test_company_sees_all_students_reviews_resume_and_shortlists(client):
    # Register a brand-new company
    comp_reg = client.post(
        "/auth/company/register",
        json={
            "name": "Skyline AI",
            "email": "talent@skyline.example",
            "password": "securepass",
            "industry": "AI",
        },
    )
    assert comp_reg.status_code == 201
    comp = comp_reg.json()
    c_headers = _auth_headers(comp["access_token"])

    # Any company can see ALL students' data (including resume_text and skills)
    all_students = client.get("/students", headers=c_headers)
    assert all_students.status_code == 200
    students = all_students.json()
    assert len(students) >= 3
    ananya = next(s for s in students if s["email"] == "ananya.rao@example.edu")
    assert "python" in ananya["skills"]
    assert len(ananya["resume_text"]) > 10

    # Company posts its own internship
    created_int = client.post(
        "/internships",
        json={
            "company_id": comp["user_id"],
            "title": "ML Platform Intern",
            "required_skills": ["python", "machine learning", "sql"],
            "preferred_majors": ["Computer Science and Engineering"],
        },
        headers=c_headers,
    )
    assert created_int.status_code == 201
    iid = created_int.json()["id"]

    # Company checks skill-matched candidates with resume details
    cands = client.get(f"/internships/{iid}/candidates", headers=c_headers)
    assert cands.status_code == 200
    top = cands.json()[0]
    assert top["name"] == "Ananya Rao"
    assert "python" in top["matched_skills"]
    assert len(top["resume_text"]) > 10

    # Company shortlists Ananya after reviewing her resume & matching skills
    shortlisted = client.post(
        "/recruiter/shortlist",
        json={
            "student_id": ananya["id"],
            "internship_id": iid,
            "status": "shortlisted",
            "note": "Matched Python, ML, and SQL skills",
        },
        headers=c_headers,
    )
    assert shortlisted.status_code == 200
    assert shortlisted.json()["status"] == "shortlisted"
    assert shortlisted.json()["student_name"] == "Ananya Rao"

    # Another company (Northline Labs) CANNOT shortlist for Skyline AI's internship
    northline = client.post(
        "/auth/company/login",
        json={"email": "hr@northline.example", "password": "company123"},
    ).json()
    other_headers = _auth_headers(northline["access_token"])
    forbidden = client.post(
        "/recruiter/shortlist",
        json={"student_id": ananya["id"], "internship_id": iid, "status": "shortlisted"},
        headers=other_headers,
    )
    assert forbidden.status_code == 403


def test_ui_serves_separated_portals_and_login(client):
    res = client.get("/ui")
    assert res.status_code == 200
    assert "Sign in to Portal" in res.text
    assert "Student Portal" in res.text
    assert "Company Portal" in res.text
