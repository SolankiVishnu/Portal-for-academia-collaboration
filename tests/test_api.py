"""API tests for recommendations, chat, and placement."""

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture()
def client():
    app = create_app("sqlite://")
    with TestClient(app) as test_client:
        yield test_client


def _student(client, email):
    students = client.get("/students").json()
    return next(item for item in students if item["email"] == email)


def test_root_describes_the_portal(client):
    body = client.get("/").json()
    assert body["name"] == "Portal"
    assert "Skill Mapping" in body["full_name"]
    assert "semantic recommendation" in body["description"]


def test_seeded_students_rank_their_own_fields(client):
    expectations = {
        "ananya.rao@example.edu": "Data Science Intern",
        "rohan.iyer@example.edu": "Embedded Systems Intern",
        "meera.shah@example.edu": "Finance Analyst Intern",
    }
    for email, title in expectations.items():
        student = _student(client, email)
        recommendations = client.get(f"/students/{student['id']}/recommendations").json()
        assert recommendations[0]["title"] == title
        assert recommendations[0]["score"] > recommendations[-1]["score"]


def test_chat_maps_a_new_student_message(client):
    response = client.post(
        "/chat",
        json={
            "message": "I am a third year CSE student. I know Python, SQL, pandas, and machine learning.",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["profile"]["major"] == "Computer Science and Engineering"
    assert body["recommendations"][0]["title"] == "Data Science Intern"
    assert "python" in body["recommendations"][0]["matched_skills"]


def test_chat_can_record_an_application(client):
    student = _student(client, "ananya.rao@example.edu")
    response = client.post(
        "/chat",
        json={
            "message": "Apply to the Data Science Intern",
            "student_id": student["id"],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["application"]["status"] == "applied"
    assert "recorded your application" in body["reply"].lower()

    listed = client.get("/applications", params={"student_id": student["id"]}).json()
    assert listed[0]["internship_title"] == "Data Science Intern"

    updated = client.patch(f"/applications/{listed[0]['id']}", json={"status": "placed"}).json()
    assert updated["status"] == "placed"
    summary = client.get("/placement/summary").json()
    assert summary["by_status"]["placed"] == 1


def test_industry_can_post_an_internship(client):
    company = client.post(
        "/companies",
        json={"name": "Campus Grid", "industry": "Software", "website": "https://campusgrid.example"},
    )
    assert company.status_code == 201
    created = client.post(
        "/internships",
        json={
            "company_id": company.json()["id"],
            "title": "Cloud Intern",
            "description": "Help student teams deploy small services.",
            "location": "Pune",
            "required_skills": ["Python", "Docker"],
            "preferred_majors": ["CSE"],
            "min_year": 2,
            "stipend": "₹20,000 / month",
        },
    )
    assert created.status_code == 201
    body = created.json()
    assert body["required_skills"] == ["python", "docker"]
    assert body["preferred_majors"] == ["Computer Science and Engineering"]
    assert body["company_name"] == "Campus Grid"
