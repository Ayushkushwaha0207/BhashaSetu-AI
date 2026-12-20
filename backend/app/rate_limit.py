"""Zero-PII slowapi rate limiter using blake2b-hashed client identifiers."""

from __future__ import annotations

import hashlib

from fastapi import Request
from slowapi import Limiter

from app.config import get_settings


def get_anonymous_client_key(request: Request) -> str:
    """Derive a non-reversible anonymized rate-limit key without storing raw IPs."""
    forwarded_for = request.headers.get("x-forwarded-for", "")
    first_forwarded = forwarded_for.split(",")[0].strip() if forwarded_for else ""
    if first_forwarded:
        raw_identifier = first_forwarded
    elif request.client and request.client.host:
        raw_identifier = request.client.host
    else:
        raw_identifier = "unknown"

    digest = hashlib.blake2b(
        raw_identifier.encode("utf-8"), digest_size=12
    ).hexdigest()
    return f"anon:{digest}"


limiter = Limiter(
    key_func=get_anonymous_client_key,
    enabled=get_settings().RATE_LIMIT_ENABLED,
)


def reset_rate_limiter() -> None:
    """Clear in-memory rate-limit counters for isolated unit test runs."""
    storage = getattr(limiter, "_storage", None)
    if storage is not None and hasattr(storage, "reset"):
        storage.reset()
