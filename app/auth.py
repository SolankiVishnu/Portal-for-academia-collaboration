"""Lightweight authentication helpers (PBKDF2 password hashing & HMAC-SHA256 tokens)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass

from fastapi import Header, HTTPException

TOKEN_SECRET = os.environ.get("PORTAL_AUTH_SECRET", "portal-dev-secret-change-in-prod").encode("utf-8")
TOKEN_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 days


@dataclass(frozen=True)
class AuthUser:
    id: int
    role: str  # "student" or "company"
    email: str
    name: str


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return f"pbkdf2_sha256${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    if not stored_hash or "$" not in stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 3 or parts[0] != "pbkdf2_sha256":
        return False
    _, salt, hex_digest = parts
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return hmac.compare_digest(dk.hex(), hex_digest)


def create_access_token(user_id: int, role: str, email: str, name: str) -> str:
    payload = {
        "sub": user_id,
        "role": role,
        "email": email,
        "name": name,
        "exp": int(time.time()) + TOKEN_TTL_SECONDS,
    }
    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64_payload = base64.urlsafe_b64encode(payload_bytes).decode("ascii").rstrip("=")
    sig = hmac.new(TOKEN_SECRET, b64_payload.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64_payload}.{sig}"


def decode_access_token(token: str) -> AuthUser:
    try:
        b64_payload, sig = token.split(".", 1)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail="Invalid authentication token") from exc

    expected_sig = hmac.new(TOKEN_SECRET, b64_payload.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        raise HTTPException(status_code=401, detail="Invalid authentication signature")

    padding = "=" * (-len(b64_payload) % 4)
    try:
        data = json.loads(base64.urlsafe_b64decode(b64_payload + padding).decode("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Malformed authentication token") from exc

    if int(data.get("exp", 0)) < int(time.time()):
        raise HTTPException(status_code=401, detail="Authentication token expired")

    role = data.get("role")
    if role not in ("student", "company"):
        raise HTTPException(status_code=401, detail="Invalid token role")

    return AuthUser(
        id=int(data["sub"]),
        role=role,
        email=str(data.get("email", "")),
        name=str(data.get("name", "")),
    )


def get_optional_user(authorization: str | None = Header(default=None)) -> AuthUser | None:
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(status_code=401, detail="Authorization header must use Bearer token")
    return decode_access_token(token.strip())


def require_user(authorization: str | None = Header(default=None)) -> AuthUser:
    user = get_optional_user(authorization)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    return user
