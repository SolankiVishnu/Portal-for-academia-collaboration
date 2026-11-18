# Portal

**Portal for Academia - Industry Collaboration for Skill Mapping, Internships and Placement.**

Portal is an AI-powered conversational and semantic recommendation engine designed to bridge the gap between academic institutions and industry. It intelligently maps student competencies, resumes, and academic backgrounds to verified internship opportunities, facilitates recruiter candidate discovery, identifies macro skill gaps, and tracks student placement journeys from application to offer.

---

## Key Features

1. **Interactive Web Application (`/ui`)**
   - **Conversational Recommender**: Chat with the Portal AI assistant to discover fitting internships, explore required competencies, and apply directly via natural dialogue.
   - **Internship Explorer**: Search, filter, and inspect internship postings with live skill-match indicators (matched vs. missing skills).
   - **Skill Gap & Placement Analytics**: Real-time visualization of the placement funnel, academia vs. industry skill supply-demand gap matrix, and individualized skill recommendations.
   - **Industry & Recruiter ATS**: Post internship openings, review candidate pipelines by status, and run **Reverse Candidate Search** to find the highest-ranking talent across the university database.
   - **Student Profile & Tracker**: Edit coursework, skills, and academic metrics, extract details automatically from raw resume text, and monitor application milestones.

2. **Multi-Faceted Matching Engine**
   Each student-internship pair is evaluated using a composite fit score from 0.0 to 1.0:
   - **Skill Coverage (60%)**: Share of required skills found in the student's profile, resume, and coursework.
   - **Semantic Similarity (25%)**: TF-IDF cosine similarity between student text (skills, coursework, bio, resume) and internship descriptions. Operates entirely locally without external API dependencies.
   - **Academic Fit (15%)**: Alignment between the student's degree, major, year of study, and the internship's prerequisites.

3. **Reverse Talent Matching for Industry**
   - Recruiters can evaluate all registered students against an internship listing (`GET /internships/{id}/candidates`) to rank top applicants with transparent score breakdowns.

4. **Skill Mapping & Gap Analytics**
   - Macro analytics (`GET /analytics/skills`) highlighting high-demand industry skills vs. campus skill supply.
   - Personalized student skill gap advice (`GET /students/{id}/skill-gap`) recommending specific high-impact skills to unlock more opportunities.

5. **Automated Resume & Bio Parsing**
   - Built-in taxonomy extraction (`POST /skills/extract` and `POST /students/{id}/resume`) that parses technical skills, degrees, majors, and study years from unformatted text.

---

## Quick Start

### 1. Setup & Installation

```powershell
# Clone or navigate to the repository
cd c:\Users\dell\portal

# Create virtual environment (if not already created)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Server

```powershell
uvicorn app.main:app --reload
```

- **Web Dashboard**: Open [http://127.0.0.1:8000/ui](http://127.0.0.1:8000/ui) or [http://127.0.0.1:8000/](http://127.0.0.1:8000/) in your browser.
- **Interactive Swagger API**: Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

> On initial startup, Portal automatically seeds `portal.db` with 5 companies, 7 internships, and 3 student profiles.

---

## Example Usage

### 1. Conversational Recommendation & Application

```powershell
# Chat with Portal
Invoke-RestMethod http://127.0.0.1:8000/chat -Method Post -ContentType "application/json" `
  -Body '{"message":"I am a third year CSE student. I know Python, SQL, pandas, and machine learning."}'

# Apply to an internship via natural conversation
Invoke-RestMethod http://127.0.0.1:8000/chat -Method Post -ContentType "application/json" `
  -Body '{"message":"Apply to the Data Science Intern","student_id":1}'
```

### 2. Candidate Discovery for Recruiters

```powershell
# Get top student candidates for an internship
Invoke-RestMethod http://127.0.0.1:8000/internships/1/candidates
```

### 3. Skill Gap Analysis

```powershell
# Get campus-wide skill gap analytics
Invoke-RestMethod http://127.0.0.1:8000/analytics/skills

# Get personalized skill recommendations for student 1
Invoke-RestMethod http://127.0.0.1:8000/students/1/skill-gap
```

### 4. Updating Application Status (Placement Tracking)

```powershell
# Advance candidate status: applied -> shortlisted -> offered -> placed
Invoke-RestMethod http://127.0.0.1:8000/applications/1 -Method Patch -ContentType "application/json" `
  -Body '{"status":"shortlisted","note":"Passed technical screening"}'
```

---

## REST API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Portal overview and web app entry |
| `GET` | `/ui` | Interactive single-page web application |
| `GET` | `/health` | Health check endpoint |
| **Students** | | |
| `POST` | `/students` | Register a new student profile |
| `GET` | `/students` | List all students (supports `q`, `major`, `skill` query filters) |
| `GET` | `/students/{id}` | Get student details |
| `PATCH` | `/students/{id}` | Update student profile |
| `DELETE` | `/students/{id}` | Delete a student profile |
| `GET` | `/students/{id}/recommendations` | Get ranked internship recommendations for a student |
| `GET` | `/students/{id}/skill-gap` | Analyze missing skills and score boost potential |
| `POST` | `/students/{id}/resume` | Upload resume text and auto-update student profile |
| **Companies & Internships** | | |
| `POST` | `/companies` | Add an industry partner |
| `GET` | `/companies` | List all companies |
| `GET` | `/companies/{id}` | Get company details |
| `PATCH` | `/companies/{id}` | Update company details |
| `DELETE` | `/companies/{id}` | Delete company |
| `POST` | `/internships` | Post a new internship |
| `GET` | `/internships` | List internships (supports `q`, `location`, `skill`, `company_id`) |
| `GET` | `/internships/{id}` | Get internship details |
| `PATCH` | `/internships/{id}` | Update internship details |
| `DELETE` | `/internships/{id}` | Delete an internship |
| `GET` | `/internships/{id}/candidates` | **Reverse Matching**: Rank all students for this internship |
| **Chat & Application Lifecycle** | | |
| `POST` | `/chat` | Conversational matching and natural-language applications |
| `POST` | `/skills/extract` | Extract skills, degree, major, and year from raw text |
| `POST` | `/applications` | Submit student application |
| `GET` | `/applications` | List applications (filterable by `student_id`, `internship_id`) |
| `PATCH` | `/applications/{id}` | Transition application status (`applied`, `shortlisted`, `offered`, `placed`, `withdrawn`) |
| `DELETE` | `/applications/{id}` | Remove an application record |
| `GET` | `/placement/summary` | Placement funnel metrics & counts by status |
| `GET` | `/analytics/skills` | Macro industry demand vs student supply gap matrix |

---

## Testing

Run the automated test suite with `pytest`:

```powershell
.\.venv\Scripts\Activate.ps1
pytest -v
```

All 22 unit and integration tests validate matching algorithms, conversational turns, ATS candidate scoring, skill gap engines, resume parsers, and API endpoints.

---

## Architecture & Codebase Layout

```
portal/
├── app/
│   ├── conversation.py   # Multi-turn profile building, conversational matching & intents
│   ├── database.py       # SQLAlchemy engine & session factory
│   ├── main.py           # FastAPI app instance, CORS, lifespan & static mounting
│   ├── matching.py       # TF-IDF cosine similarity, skill weighting, candidate ranking & gap analysis
│   ├── models.py         # SQLAlchemy ORM models (Student, Company, Internship, Application)
│   ├── routes.py         # REST API endpoints & route handlers
│   ├── schemas.py        # Pydantic v2 schemas for requests & responses
│   ├── seed.py           # Initial data seed for companies, internships, and students
│   ├── taxonomy.py       # Canonical taxonomy mappings & regex entity extractors
│   └── static/
│       └── index.html    # Full-featured responsive Single Page Application UI
├── tests/
│   ├── test_api.py          # API route & status lifecycle tests
│   ├── test_conversation.py # Conversational session & turn tests
│   ├── test_matching.py     # Skill scoring & TF-IDF similarity tests
│   └── test_enhanced.py     # Tests for reverse matching, analytics, resume extraction & CRUD
├── requirements.txt      # Python dependencies
├── pytest.ini            # Pytest configuration
└── README.md             # Project documentation
```
