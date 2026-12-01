"""Security helpers: rate limiting and sanitized logging without PII/token exposure."""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque

from fastapi import Depends, HTTPException

from app.auth import AuthUser, require_user
from app.config import get_settings

logger = logging.getLogger("portal.ai")


class SlidingWindowRateLimiter:
    """In-memory per-user sliding window rate limiter for AI endpoints."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded ({self.max_requests} AI requests per minute). Please wait briefly.",
                )
            bucket.append(now)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


ai_rate_limiter = SlidingWindowRateLimiter(max_requests=get_settings().ai_rate_limit_per_min)


def rate_limited_user(user: AuthUser = Depends(require_user)) -> AuthUser:
    """Authenticate user and enforce per-user AI rate limiting."""
    ai_rate_limiter.check(f"{user.role}:{user.id}")
    return user


def log_ai_event(event: str, user: AuthUser, **details: object) -> None:
    """Log AI operations without passwords, bearer tokens, emails, or raw resumes."""
    safe_details = {
        k: v for k, v in details.items()
        if k not in {"password", "token", "access_token", "email", "resume_text", "api_key"}
    }
    logger.info("event=%s role=%s user_id=%s details=%s", event, user.role, user.id, safe_details)
