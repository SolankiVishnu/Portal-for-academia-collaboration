"""Tests for enhanced portal features: reverse matching, skill gap analytics,
resume parsing, extended CRUD, and conversational intents.
"""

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


def test_reverse_matching_candidates(client):
    internships = client.get("/internships").json()
    ds_internship = next(item for item in internships if "Data Science" in item["title"])

    response = client.get(f"/internships/{ds_internship['id']}/candidates")
    assert response.status_code == 200
    candidates = response.json()
    assert len(candidates) >= 1
    # Ananya Rao (CSE, skills: python, sql, machine learning, pandas) should rank #1
    assert candidates[0]["name"] == "Ananya Rao"
    assert candidates[0]["score"] > 0.8
    assert "python" in candidates[0]["matched_skills"]


def test_skill_analytics_endpoint(client):
    response = client.get("/analytics/skills")
    assert response.status_code == 200
    data = response.json()
    assert data["total_internships"] >= 7
    assert data["total_students"] >= 3
    assert len(data["demand"]) > 0
    assert len(data["supply"]) > 0
    assert len(data["skill_gaps"]) > 0
    # Python should be among the top demanded skills
    demanded_skills = [d["skill"] for d in data["demand"]]
    assert "python" in demanded_skills


def test_student_skill_gap_advisor(client):
    student = _student(client, "meera.shah@example.edu")
    response = client.get(f"/students/{student['id']}/skill-gap")
    assert response.status_code == 200
    data = response.json()
    assert data["student_id"] == student["id"]
    assert "excel" in data["current_skills"]
    assert len(data["recommended_skills"]) > 0


def test_resume_extraction_and_auto_update(client):
    # Test extract from raw text
    sample_text = (
        "I am in final year B.Tech in Information Technology. "
        "Experienced in React, TypeScript, Node.js, and Docker."
    )
    res = client.post("/skills/extract", json={"text": sample_text})
    assert res.status_code == 200
    extracted = res.json()
    assert "react" in extracted["skills"]
    assert "docker" in extracted["skills"]
    assert extracted["degree"] == "B.Tech"
    assert extracted["year"] == 4

    # Test auto updating student profile from resume
    student = _student(client, "ananya.rao@example.edu")
    update_res = client.post(
        f"/students/{student['id']}/resume",
        json={
            "resume_text": "Completed advanced projects using Docker and FastAPI for microservices deployment.",
            "auto_update_profile": True,
        },
    )
    assert update_res.status_code == 200
    updated_student = update_res.json()
    assert "docker" in updated_student["skills"]
    assert "fastapi" in updated_student["skills"]


def test_extended_crud_operations(client):
    # Company CRUD
    company = client.post(
        "/companies",
        json={"name": "Quantum AI", "industry": "Research", "website": "https://quantum.example"},
    ).json()
    c_id = company["id"]

    get_c = client.get(f"/companies/{c_id}")
    assert get_c.status_code == 200
    assert get_c.json()["name"] == "Quantum AI"

    patch_c = client.patch(f"/companies/{c_id}", json={"industry": "Quantum Computing"})
    assert patch_c.status_code == 200
    assert patch_c.json()["industry"] == "Quantum Computing"

    # Internship CRUD
    internship = client.post(
        "/internships",
        json={
            "company_id": c_id,
            "title": "Quantum Research Intern",
            "description": "Simulate quantum circuits in Python.",
            "location": "Bengaluru",
            "required_skills": ["python", "numpy"],
            "preferred_majors": ["Computer Science and Engineering"],
            "min_year": 3,
            "stipend": "₹40,000 / month",
        },
    ).json()
    i_id = internship["id"]

    patch_i = client.patch(f"/internships/{i_id}", json={"stipend": "₹45,000 / month", "openings": 3})
    assert patch_i.status_code == 200
    assert patch_i.json()["stipend"] == "₹45,000 / month"
    assert patch_i.json()["openings"] == 3

    # Filter internships
    filtered = client.get("/internships", params={"skill": "numpy"}).json()
    assert any(item["id"] == i_id for item in filtered)

    # Delete internship
    del_i = client.delete(f"/internships/{i_id}")
    assert del_i.status_code == 204

    # Delete company
    del_c = client.delete(f"/companies/{c_id}")
    assert del_c.status_code == 204

    # Student deletion
    new_student = client.post(
        "/students",
        json={"name": "Temporary Student", "email": "temp@example.edu", "skills": ["python"]},
    ).json()
    del_s = client.delete(f"/students/{new_student['id']}")
    assert del_s.status_code == 204


def test_conversation_list_internships_intent(client):
    response = client.post(
        "/chat",
        json={"message": "What internships are available?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert "Data Science Intern" in body["reply"]
    assert "Northline Labs" in body["reply"]


def test_conversation_skill_gap_intent(client):
    response = client.post(
        "/chat",
        json={
            "message": "What skills should I learn to improve?",
            "student_id": 1,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert "highest-impact skills" in body["reply"].lower() or "skills you can learn" in body["reply"].lower()


def test_ui_routes(client):
    # /ui returns html
    ui_resp = client.get("/ui")
    assert ui_resp.status_code == 200
    assert "Portal" in ui_resp.text
    assert "<!DOCTYPE html>" in ui_resp.text

    # / with Accept: text/html returns ui html
    root_html = client.get("/", headers={"accept": "text/html"})
    assert root_html.status_code == 200
    assert "<!DOCTYPE html>" in root_html.text

    # / without text/html returns descriptor JSON
    root_json = client.get("/").json()
    assert root_json["name"] == "Portal"
    assert root_json["ui"] == "/ui"
