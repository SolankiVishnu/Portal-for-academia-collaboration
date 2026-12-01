"""Tests for LangGraph Agentic AI workflows, 7 backend tools, RBAC, and /ai/* API endpoints."""

from __future__ import annotations

import json
import chromadb
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage

from app.config import Settings
from app.main import create_app
from app.rag.chunking import TextChunker
from app.rag.embeddings import DeterministicHashEmbeddingProvider
from app.rag.vector_store import ChromaVectorStore
from app.security import ai_rate_limiter


class _ScenarioToolCallingLLM:
    """Deterministic test LLM implementing LangChain's bind_tools + invoke contract.

    Drives real LangGraph tool calls across all 6 required scenarios without external API calls.
    """

    def __init__(self) -> None:
        self._tools_by_name = {}

    def bind_tools(self, tools):
        self._tools_by_name = {t.name: t for t in tools}
        return self

    def invoke(self, messages):
        last = messages[-1]
        # After tool results come back, synthesize a response quoting real tool outputs
        if isinstance(last, ToolMessage):
            tool_outputs = [m.content for m in messages if isinstance(m, ToolMessage)]
            combined = " | ".join(tool_outputs)
            if "matching_engine_tool" in [getattr(m, "name", "") for m in messages if isinstance(m, ToolMessage)]:
                return AIMessage(
                    content=(
                        "Here are your real internship match results from the weighted matching engine "
                        "(0.60 skill + 0.25 semantic + 0.15 academic). Review the matched and missing skills below."
                    )
                )
            if "application_tracking_tool" in [getattr(m, "name", "") for m in messages if isinstance(m, ToolMessage)]:
                parsed = json.loads(tool_outputs[-1])
                apps = parsed.get("applications", [])
                summary = ", ".join(f"{a['internship_title']} ({a['status']})" for a in apps) or "no applications"
                return AIMessage(content=f"Your real application statuses: {summary}.")
            return AIMessage(
                content=f"Completed tool-grounded analysis using backend data ({len(tool_outputs)} tool output(s)): {combined[:240]}"
            )

        # First turn: pick actual tools based on user intent
        text = str(getattr(last, "content", "")).lower()
        if "analyze my resume" in text or "analyze" in text and "resume" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "student_profile_tool", "args": {}, "id": "call_prof_1"},
                    {"name": "skill_gap_analysis_tool", "args": {"limit": 5}, "id": "call_gap_1"},
                    {"name": "rag_retrieval_tool", "args": {"query": "resume improvements ATS", "top_k": 3}, "id": "call_rag_1"},
                ],
            )
        if "status of my applications" in text or "application" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "application_tracking_tool", "args": {}, "id": "call_app_1"},
                ],
            )
        if "suitable" in text or "why am i" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "student_profile_tool", "args": {}, "id": "call_prof_2"},
                    {"name": "matching_engine_tool", "args": {"internship_id": 1}, "id": "call_match_2"},
                ],
            )
        if "machine learning" in text or ("what skills" in text and "learn" in text):
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "student_profile_tool", "args": {}, "id": "call_prof_3"},
                    {"name": "internship_search_tool", "args": {"query": "machine learning"}, "id": "call_search_3"},
                    {"name": "skill_gap_analysis_tool", "args": {"target_role": "machine learning"}, "id": "call_gap_3"},
                    {"name": "rag_retrieval_tool", "args": {"query": "machine learning internship roadmap", "top_k": 3}, "id": "call_rag_3"},
                ],
            )
        if "data scientist" in text or "career" in text or "what should i learn" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "career_guidance_tool", "args": {"goal": "data scientist"}, "id": "call_guide_4"},
                ],
            )
        # Default Scenario 1: Find best internships
        return AIMessage(
            content="",
            tool_calls=[
                {"name": "student_profile_tool", "args": {}, "id": "call_prof_5"},
                {"name": "matching_engine_tool", "args": {"limit": 5}, "id": "call_match_5"},
            ],
        )


@pytest.fixture()
def ai_client():
    ai_rate_limiter.reset()
    embedder = DeterministicHashEmbeddingProvider(dimension=128)
    store = ChromaVectorStore(
        embedding_provider=embedder,
        client=chromadb.EphemeralClient(),
        collection_name="test_agent_suite",
    )
    app = create_app(
        "sqlite://",
        embedding_provider=embedder,
        vector_store=store,
        ai_llm=_ScenarioToolCallingLLM(),
    )
    with TestClient(app) as client:
        yield client


def _login_student(client, email="ananya.rao@example.edu"):
    res = client.post("/auth/student/login", json={"email": email, "password": "student123"})
    assert res.status_code == 200
    return res.json()


def _login_company(client, email="hr@northline.example"):
    res = client.post("/auth/company/login", json={"email": email, "password": "company123"})
    assert res.status_code == 200
    return res.json()


def test_ai_endpoints_require_authentication_and_enforce_isolation(ai_client):
    assert ai_client.post("/ai/chat", json={"message": "Find internships"}).status_code == 401
    assert ai_client.post("/ai/rag/query", json={"query": "Python"}).status_code == 401
    assert ai_client.post("/ai/resume/analyze", json={}).status_code == 401
    assert ai_client.post("/ai/skill-gap", json={}).status_code == 401
    assert ai_client.post("/ai/recommendations", json={}).status_code == 401

    comp = _login_company(ai_client)
    c_headers = {"Authorization": f"Bearer {comp['access_token']}"}
    assert ai_client.post("/ai/resume/analyze", json={}, headers=c_headers).status_code == 403
    assert ai_client.post("/ai/skill-gap", json={}, headers=c_headers).status_code == 403


def test_scenario_1_best_internships_recommendation(ai_client):
    student = _login_student(ai_client)
    headers = {"Authorization": f"Bearer {student['access_token']}"}

    res = ai_client.post("/ai/chat", json={"message": "Find the best internships for me."}, headers=headers)
    assert res.status_code == 200
    body = res.json()
    tools = [t["tool"] for t in body["tool_trace"]]
    assert "student_profile_tool" in tools
    assert "matching_engine_tool" in tools
    assert len(body["recommendations"]) == 5
    assert body["recommendations"][0]["title"] == "Data Science Intern"
    assert body["recommendations"][0]["score"] > 0.7


def test_scenario_2_ml_skill_gap_and_rag(ai_client):
    student = _login_student(ai_client, "meera.shah@example.edu")
    headers = {"Authorization": f"Bearer {student['access_token']}"}

    res = ai_client.post(
        "/ai/chat",
        json={"message": "What skills should I learn to become eligible for a machine learning internship?"},
        headers=headers,
    )
    assert res.status_code == 200
    body = res.json()
    tools = [t["tool"] for t in body["tool_trace"]]
    assert "student_profile_tool" in tools
    assert "internship_search_tool" in tools
    assert "skill_gap_analysis_tool" in tools
    assert "rag_retrieval_tool" in tools
    assert body["skill_gap"] is not None
    missing = [s["skill"] for s in body["skill_gap"]["recommended_skills"]]
    assert "python" in missing or "machine learning" in missing
    assert len(body["sources"]) >= 1


def test_scenario_3_resume_analysis_and_file_upload(ai_client):
    student = _login_student(ai_client)
    headers = {"Authorization": f"Bearer {student['access_token']}"}

    # Conversational resume analysis
    chat_res = ai_client.post(
        "/ai/chat",
        json={"message": "Analyze my resume and suggest improvements."},
        headers=headers,
    )
    assert chat_res.status_code == 200
    tools = [t["tool"] for t in chat_res.json()["tool_trace"]]
    assert "student_profile_tool" in tools
    assert "skill_gap_analysis_tool" in tools

    # Dedicated upload-analyze endpoint
    upload_res = ai_client.post(
        "/ai/resume/upload-analyze",
        headers=headers,
        files={"file": ("my_resume.txt", b"Built FastAPI and Docker microservices in Python and SQL.", "text/plain")},
        data={"target_role": "backend", "auto_update_profile": "true"},
    )
    assert upload_res.status_code == 200
    u_body = upload_res.json()
    assert len(u_body["recommendations"]) >= 1

    # Verify profile was updated with Docker & FastAPI
    prof = ai_client.get(f"/students/{student['user_id']}", headers=headers).json()
    assert "docker" in prof["skills"]
    assert "fastapi" in prof["skills"]


def test_scenario_4_internship_suitability_explanation(ai_client):
    student = _login_student(ai_client)
    headers = {"Authorization": f"Bearer {student['access_token']}"}

    res = ai_client.post(
        "/ai/chat",
        json={"message": "Why am I suitable for this internship?", "internship_id": 1},
        headers=headers,
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body["recommendations"]) == 1
    match = body["recommendations"][0]
    assert match["internship_id"] == 1
    assert "python" in match["matched_skills"]


def test_scenario_5_application_status_read_only(ai_client):
    student = _login_student(ai_client)
    headers = {"Authorization": f"Bearer {student['access_token']}"}

    # Submit a real application first
    app_res = ai_client.post(
        "/applications",
        json={"student_id": student["user_id"], "internship_id": 1},
        headers=headers,
    )
    assert app_res.status_code == 201

    res = ai_client.post(
        "/ai/chat",
        json={"message": "What is the status of my applications?"},
        headers=headers,
    )
    assert res.status_code == 200
    body = res.json()
    assert "application_tracking_tool" in [t["tool"] for t in body["tool_trace"]]
    assert "Data Science Intern (applied)" in body["reply"]
    assert len(body["applications"]) == 1
    assert body["applications"][0]["status"] == "applied"


def test_scenario_6_career_guidance_and_rag_endpoints(ai_client):
    student = _login_student(ai_client)
    headers = {"Authorization": f"Bearer {student['access_token']}"}

    res = ai_client.post(
        "/ai/chat",
        json={"message": "I want to become a data scientist. What should I learn?"},
        headers=headers,
    )
    assert res.status_code == 200
    body = res.json()
    assert "career_guidance_tool" in [t["tool"] for t in body["tool_trace"]]
    assert len(body["sources"]) >= 1

    # Direct RAG query & reindex & skill-gap & recommendations endpoints
    rag_res = ai_client.post("/ai/rag/query", json={"query": "Data Science roadmap and SQL"}, headers=headers)
    assert rag_res.status_code == 200
    assert len(rag_res.json()["sources"]) >= 1

    reindex_res = ai_client.post("/ai/rag/reindex", headers=headers)
    assert reindex_res.status_code == 200
    assert reindex_res.json()["total_chunks"] > 0

    gap_res = ai_client.post("/ai/skill-gap", json={"target_role": "Backend Engineering"}, headers=headers)
    assert gap_res.status_code == 200
    assert gap_res.json()["skill_gap"] is not None

    rec_res = ai_client.post("/ai/recommendations", json={"limit": 3}, headers=headers)
    assert rec_res.status_code == 200
    assert len(rec_res.json()["recommendations"]) == 3


def test_rag_sync_on_crud_and_rate_limiting(ai_client):
    student = _login_student(ai_client)
    s_headers = {"Authorization": f"Bearer {student['access_token']}"}

    # Trigger initial RAG indexing
    assert ai_client.post("/ai/rag/reindex", headers=s_headers).status_code == 200

    # Update student resume via PATCH -> RAG vector store syncs automatically
    patch_res = ai_client.patch(
        f"/students/{student['user_id']}",
        json={"resume_text": "Built TensorFlow GraphRAG pipelines with Python."},
        headers=s_headers,
    )
    assert patch_res.status_code == 200
    rag_res = ai_client.post(
        "/ai/rag/query",
        json={"query": "GraphRAG TensorFlow", "doc_types": ["student_profile"]},
        headers=s_headers,
    )
    assert rag_res.status_code == 200
    assert any("GraphRAG" in s["excerpt"] for s in rag_res.json()["sources"])

    # Verify rate limiter enforces 429 when limit exceeded
    original_max = ai_rate_limiter.max_requests
    ai_rate_limiter.reset()
    ai_rate_limiter.max_requests = 2
    try:
        assert ai_client.post("/ai/recommendations", json={"limit": 2}, headers=s_headers).status_code == 200
        assert ai_client.post("/ai/recommendations", json={"limit": 2}, headers=s_headers).status_code == 200
        blocked = ai_client.post("/ai/recommendations", json={"limit": 2}, headers=s_headers)
        assert blocked.status_code == 429
    finally:
        ai_rate_limiter.max_requests = original_max
        ai_rate_limiter.reset()

