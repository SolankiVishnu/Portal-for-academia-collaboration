"""Portal API entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import inspect, text

from app.database import make_engine, make_session_factory
from app.models import Base
from app.routes import router
from app.seed import seed_if_empty

DESCRIPTION = (
    "Portal for Academia - Industry collaboration for Skill Mapping, Internships and Placement. "
    "Conversational and semantic recommendation engine mapping student skills, resumes, "
    "and academic backgrounds to industry internship opportunities."
)


def _ensure_auth_columns(engine) -> None:
    insp = inspect(engine)
    with engine.begin() as conn:
        if "students" in insp.get_table_names():
            cols = {c["name"] for c in insp.get_columns("students")}
            if "password_hash" not in cols:
                conn.execute(text("ALTER TABLE students ADD COLUMN password_hash VARCHAR(255) DEFAULT ''"))
        if "companies" in insp.get_table_names():
            cols = {c["name"] for c in insp.get_columns("companies")}
            if "email" not in cols:
                conn.execute(text("ALTER TABLE companies ADD COLUMN email VARCHAR(255) DEFAULT ''"))
            if "password_hash" not in cols:
                conn.execute(text("ALTER TABLE companies ADD COLUMN password_hash VARCHAR(255) DEFAULT ''"))


def create_app(database_url: str = "sqlite:///./portal.db") -> FastAPI:
    engine = make_engine(database_url)
    session_factory = make_session_factory(engine)
    Base.metadata.create_all(engine)
    _ensure_auth_columns(engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = session_factory()
        try:
            seed_if_empty(db)
        finally:
            db.close()
        yield

    app = FastAPI(title="Portal", description=DESCRIPTION, version="0.1.0", lifespan=lifespan)
    app.state.session_factory = session_factory
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    return app


app = create_app()
