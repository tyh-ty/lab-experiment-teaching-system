"""HMAC-signed internal identity headers shared between the Next.js proxy and Flask backend."""

from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path
import secrets
import time
from typing import Mapping

MAX_SIGNATURE_AGE_SECONDS = 300
_LOCAL_SECRET_FILE = Path(__file__).resolve().parent / "output" / ".internal-auth-secret"


def _is_production(env_map: Mapping[str, str]) -> bool:
    for key in ("LAB_ENV", "FLASK_ENV", "NODE_ENV"):
        if (env_map.get(key) or "").strip().lower() == "production":
            return True
    return False


def resolve_auth_secret(env: Mapping[str, str] | None = None) -> str:
    """Resolve HMAC secret from env; fail closed in production, auto-generate local secret in dev."""
    env_map = os.environ if env is None else env
    raw = (env_map.get("LAB_INTERNAL_AUTH_SECRET") or "").strip()
    if raw:
        return raw
    if _is_production(env_map):
        raise RuntimeError("LAB_INTERNAL_AUTH_SECRET must be set in production")
    _LOCAL_SECRET_FILE.parent.mkdir(parents=True, exist_ok=True)
    if _LOCAL_SECRET_FILE.is_file():
        existing = _LOCAL_SECRET_FILE.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    generated = secrets.token_hex(32)
    _LOCAL_SECRET_FILE.write_text(generated + "\n", encoding="utf-8")
    return generated


def _compute_signature(user_id: str, timestamp: str, secret: str) -> str:
    payload = f"{user_id}:{timestamp}".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def sign_user_headers(
    user_id: str,
    *,
    secret: str | None = None,
    now: float | None = None,
) -> dict[str, str]:
    clean_uid = user_id.strip()[:64]
    if not clean_uid:
        raise ValueError("user_id must not be empty")
    ts = str(int(time.time() if now is None else now))
    key = resolve_auth_secret() if secret is None else secret
    return {
        "X-Lab-User-Id": clean_uid,
        "X-Lab-Auth-Ts": ts,
        "X-Lab-Auth-Sig": _compute_signature(clean_uid, ts, key),
    }


def verify_user_headers(
    headers: Mapping[str, str],
    *,
    secret: str | None = None,
    now: float | None = None,
    max_age_seconds: int = MAX_SIGNATURE_AGE_SECONDS,
) -> str | None:
    """Verify signed proxy headers and return authenticated user_id, or None if invalid."""
    user_id = (headers.get("X-Lab-User-Id") or "").strip()[:64]
    ts_raw = (headers.get("X-Lab-Auth-Ts") or "").strip()
    sig = (headers.get("X-Lab-Auth-Sig") or "").strip()
    if not user_id or not ts_raw or not sig:
        return None
    try:
        ts_val = int(ts_raw)
    except ValueError:
        return None
    current = time.time() if now is None else now
    if abs(current - ts_val) > max_age_seconds:
        return None
    key = resolve_auth_secret() if secret is None else secret
    expected = _compute_signature(user_id, ts_raw, key)
    if not hmac.compare_digest(sig, expected):
        return None
    return user_id
