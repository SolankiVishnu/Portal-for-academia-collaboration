# Portal

**Portal for Academia - Industry Collaboration for Skill Mapping, Internships and Placement.**

Portal is an AI-powered conversational, RAG-grounded, and Agentic AI collaboration platform bridging academic institutions and industry. It combines a deterministic weighted matching engine (`0.60 × Skill + 0.25 × Semantic + 0.15 × Academic`) with Retrieval-Augmented Generation (Sentence Transformers `all-MiniLM-L6-v2` + ChromaDB) and a LangGraph multi-tool agent powered by Groq.

---

## Key Features

1. **Separated Student & Company Portals (`/ui`)**
   - **Student Portal**: Role-authenticated workspace with an **AI Career Assistant**, **Internships Explorer** (live skill coverage + "Why I Fit" suitability explanations), **Personal Skill Gap Advisor**, and **Profile / Resume Upload & Application Tracker**.
   - **Company / Recruiter Portal**: Authenticated recruiter workspace to browse all registered students, review resumes, run **Reverse Candidate Matching**, shortlist/offer candidates, post internships, and view macro skill gap analytics.

2. **Weighted Matching Engine (`app/matching.py`)**
   Each student–internship pair is scored from `0.0` to `1.0`:
   - **Skill Coverage (60%)**: Share of required skills present in the student's profile, resume, and coursework.
   - **Semantic Similarity (25%)**: TF-IDF (`ngram_range=(1, 2)`) cosine similarity between student profile text and internship descriptions.
   - **Academic Fit (15%)**: Degree/major compatibility (`0.75`) and minimum study year fit (`0.25`).

3. **Modular RAG Pipeline (`app/rag/`)**
   - Indexes live SQLAlchemy records (students, companies, internships, applications) plus curated domain career guidance (`app/rag/knowledge/`).
   - Splits documents into overlapping metadata-preserving chunks (`chunking.py`).
   - Generates dense embeddings with `all-MiniLM-L6-v2` (`SentenceTransformerEmbeddingProvider`) behind a swappable `EmbeddingProvider` interface.
   - Stores vectors in **ChromaDB** (`ChromaVectorStore`) with automatic incremental upsert/deletion on CRUD changes.
   - **Strict RBAC Isolation**: Students can only retrieve public internships/guidance and their own private profile/applications; companies can retrieve student profiles/resumes, public docs, and only their own company's applications.
   - **Prompt Injection Defense**: Retrieved text is sanitized and wrapped in `<retrieved_context data_only="true">` boundaries treated strictly as untrusted data.

4. **LangGraph Agentic AI (`app/agents/`)**
   Orchestrates multi-step reasoning (`agent_node` ↔ `ToolNode`) across 7 backend tools:
   1. `student_profile_tool` — Authenticated student's skills, education, coursework, and resume.
   2. `internship_search_tool` — Search internships by skills, location, keywords, and eligibility.
   3. `matching_engine_tool` — Calls `app/matching.py` for ranked matches or single-role suitability explanations.
   4. `skill_gap_analysis_tool` — Identifies matched/missing skills and score-boost impact.
   5. `rag_retrieval_tool` — RBAC-filtered ChromaDB retrieval with `[Source N]` citations.
   6. `application_tracking_tool` — Read-only status lookup of the student's real applications.
   7. `career_guidance_tool` — Synthesizes learning roadmaps, project ideas, resume critiques, and interview prep.

---

## Architecture

```
User Query
    │
    ▼
FastAPI Authenticated Endpoint (/ai/chat, /ai/rag/query, /ai/resume/analyze, ...)
    │  [Bearer Auth + Sliding-Window Rate Limiter]
    ▼
LangGraph StateGraph (app/agents/workflow.py)
    ├──► Intent & Tool Planning (Groq via ChatGroq)
    ├──► 7 Backend Tools (app/agents/tools.py)
    │       ├── app/matching.py (0.60/0.25/0.15 scoring & skill gaps)
    │       ├── SQLAlchemy DB (Students, Internships, Applications)
    │       └── PortalRetriever (ChromaDB + all-MiniLM-L6-v2, RBAC filters)
    └──► Grounded Personalized Response + Match Cards + Sources
```

---

## Setup & Installation

### 1. Create Virtual Environment & Install Dependencies

```powershell
cd C:\Users\dell\portal_work
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and add your credentials (never commit `.env`):

```ini
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHROMA_PERSIST_DIR=./chroma_db
PORTAL_AUTH_SECRET=change-this-to-a-long-random-secret
AI_RATE_LIMIT_PER_MIN=30
```

> If `GROQ_API_KEY` is not set, deterministic matching, skill-gap analysis, and RAG retrieval still operate, while LLM-synthesized `/ai/*` endpoints explicitly report that `GROQ_API_KEY` needs to be configured.

### 3. Run the Application

```powershell
uvicorn app.main:app --reload
```

- **Web Application**: [http://127.0.0.1:8000/ui](http://127.0.0.1:8000/ui) (or [http://127.0.0.1:8000/](http://127.0.0.1:8000/))
- **Swagger API Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

Seeded demo accounts created automatically on first launch:
- **Students** (password `student123`): `ananya.rao@example.edu`, `rohan.iyer@example.edu`, `meera.shah@example.edu`
- **Companies** (password `company123`): `hr@northline.example`, `hr@lexora.example`, `hr@helios.example`, `hr@voltgrid.example`, `hr@forge.example`

---

## API Reference

### Authentication & Core Portal Endpoints
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` , `/ui`, `/health` | Overview JSON, SPA UI, health check |
| `POST` | `/auth/student/register`, `/auth/student/login` | Student registration & Bearer token login |
| `POST` | `/auth/company/register`, `/auth/company/login` | Company registration & Bearer token login |
| `GET` | `/auth/me` | Current authenticated account |
| `GET/POST/PATCH/DELETE` | `/students`, `/students/{id}` | Student CRUD (RBAC-isolated) |
| `GET` | `/students/{id}/recommendations`, `/students/{id}/skill-gap` | Weighted matching & skill-gap advice |
| `POST` | `/students/{id}/resume`, `/skills/extract` | Resume text parsing & taxonomy extraction |
| `GET/POST/PATCH/DELETE` | `/companies`, `/internships` | Company & internship management |
| `GET` | `/internships/{id}/candidates` | Reverse candidate ranking (company-only when authenticated) |
| `GET/POST/PATCH/DELETE` | `/applications`, `/recruiter/shortlist` | Application lifecycle & company shortlisting |
| `GET` | `/placement/summary`, `/analytics/skills` | Placement funnel & campus skill gap analytics |
| `POST` | `/chat` | Rule-based conversational matcher |

### New Authenticated RAG & Agentic AI Endpoints (`Bearer` token required)
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/ai/chat` | Multi-turn LangGraph Agentic AI assistant returning reply, `tool_trace`, `recommendations`, `skill_gap`, `sources`, and `applications` |
| `POST` | `/ai/rag/query` | RBAC-filtered ChromaDB retrieval + Groq grounded Q&A with `[Source N]` citations |
| `POST` | `/ai/rag/reindex` | Re-index all DB records & career guidance docs into ChromaDB |
| `POST` | `/ai/resume/analyze` | Analyze student resume against active internships & career guidance |
| `POST` | `/ai/resume/upload-analyze` | Safely parse `.txt`, `.md`, or `.pdf` resume upload (max 2 MB) and run AI analysis |
| `POST` | `/ai/skill-gap` | Personalized missing-skills & learning roadmap |
| `POST` | `/ai/recommendations` | Weighted recommendations with AI suitability explanations |

---

## Testing

Run the full automated test suite (original 26 tests + new RAG & Agentic AI tests using mocked LLMs so no external API key is needed):

```powershell
.\.venv\Scripts\pytest -v
```

---

## Codebase Layout

```
portal/
├── app/
│   ├── agents/           # LangGraph workflow, state, prompts, 7 backend tools, agent service
│   ├── rag/
│   │   ├── knowledge/    # Domain career guidance & interview prep markdown guides
│   │   ├── chunking.py   # Overlapping metadata-preserving text chunker
│   │   ├── document_loader.py # ORM + upload (.txt/.md/.pdf) -> RagDocument loaders
│   │   ├── embeddings.py # Swappable EmbeddingProvider (all-MiniLM-L6-v2)
│   │   ├── vector_store.py # Swappable VectorStoreProvider (ChromaDB)
│   │   ├── retriever.py  # RBAC-filtered retrieval & CRUD sync hooks
│   │   └── rag_chain.py  # Prompt-injection-hardened Groq RAG chain
│   ├── auth.py           # PBKDF2 passwords & HMAC-SHA256 Bearer tokens
│   ├── config.py         # Env settings loader
│   ├── conversation.py   # Rule-based conversational matcher
│   ├── database.py       # SQLAlchemy engine & session factory
│   ├── main.py           # FastAPI app, RAG/Agent wiring & static UI mount
│   ├── matching.py       # Weighted TF-IDF + Skill + Academic matching engine
│   ├── models.py         # SQLAlchemy ORM models
│   ├── routes.py         # Core REST + authenticated /ai/* endpoints
│   ├── schemas.py        # Pydantic v2 schemas
│   ├── security.py       # Per-user rate limiter & sanitized AI logging
│   ├── seed.py           # Demo seed data
│   ├── taxonomy.py       # Canonical skill/major extractors
│   └── static/index.html # Separated Student & Company SPA UI
├── docs/index.html       # GitHub Pages mirror
├── index.html            # Root GitHub Pages entrypoint
├── tests/                # Core, auth, RAG, and LangGraph agent test suites
├── .env.example          # Environment variable template
├── requirements.txt      # Python dependencies
└── pytest.ini            # Pytest configuration
```
