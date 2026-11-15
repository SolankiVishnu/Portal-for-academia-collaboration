# Portal

Portal for Academia - Industry collaboration for Skill Mapping, Internships and Placement.

Conversational and semantic recommendation engine mapping student skills, resumes, and academic backgrounds to industry internship opportunities.

Students describe their skills and academics in a short conversation, or save a profile with a resume. Industry partners post internships. Portal ranks the internships and can record an application as it moves from applied to placed.

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API.

The first launch creates `portal.db` and seeds three students and seven internships.

## Try it

Rank a seeded student:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/students
Invoke-RestMethod http://127.0.0.1:8000/students/1/recommendations
```

Ask in conversation:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/chat -Method Post -ContentType "application/json" -Body '{"message":"I am a third year CSE student. I know Python, SQL, pandas, and machine learning."}'
```

Record a placement step:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/chat -Method Post -ContentType "application/json" -Body '{"message":"Apply to the Data Science Intern","student_id":1}'
Invoke-RestMethod http://127.0.0.1:8000/applications/1 -Method Patch -ContentType "application/json" -Body '{"status":"shortlisted"}'
```

## How matching works

Each internship gets one score from 0 to 1:

- **Skill coverage (60%)** — share of the internship's required skills found on the student, including skills written in the resume.
- **Semantic similarity (25%)** — TF-IDF cosine similarity between the student text (skills, resume, coursework, major) and the internship text. This runs locally. No external model key is required.
- **Academic fit (15%)** — major alignment, related majors, and year of study.

The chat reply explains the top matches. The JSON response includes matched skills, missing skills, and the three component scores.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/students` | Save a student profile |
| `GET` | `/students/{id}/recommendations` | Rank internships for a saved student |
| `POST` | `/companies` | Add an industry partner |
| `POST` | `/internships` | Post an internship |
| `POST` | `/chat` | Talk to the recommender; `apply to <title>` records an application when `student_id` is set |
| `POST` | `/applications` | Apply a student to an internship |
| `PATCH` | `/applications/{id}` | Move status: `applied`, `shortlisted`, `offered`, `placed`, `withdrawn` |
| `GET` | `/placement/summary` | Count applications by status |

## Tests

```powershell
.\.venv\Scripts\Activate.ps1
pytest
```

## Layout

- `app/taxonomy.py` — skill, major, and year extraction
- `app/matching.py` — semantic and academic scoring
- `app/conversation.py` — multi-turn profile building
- `app/routes.py` — HTTP API
- `app/seed.py` — sample students and internships
