"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional fallback before dotenv is installed
    def load_dotenv(*args, **kwargs):
        return False


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    groq_model: str
    embedding_model: str
    chroma_persist_dir: str
    ai_rate_limit_per_min: int
    max_resume_upload_bytes: int

    @property
    def groq_configured(self) -> bool:
        return bool(self.groq_api_key)


def get_settings() -> Settings:
    return Settings(
        groq_api_key=os.environ.get("GROQ_API_KEY", "").strip(),
        groq_model=os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile").strip() or "llama-3.3-70b-versatile",
        embedding_model=os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip() or "all-MiniLM-L6-v2",
        chroma_persist_dir=os.environ.get(
            "CHROMA_PERSIST_DIR",
            str(PROJECT_ROOT / "chroma_db"),
        ).strip(),
        ai_rate_limit_per_min=max(1, int(os.environ.get("AI_RATE_LIMIT_PER_MIN", "30"))),
        max_resume_upload_bytes=max(1024, int(os.environ.get("MAX_RESUME_UPLOAD_BYTES", str(2 * 1024 * 1024)))),
    )
