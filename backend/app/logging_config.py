"""Zero-PII structured JSON logging configuration for BhashaSetu AI."""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime, timezone
from typing import Any

FORBIDDEN_PII_KEYS: frozenset[str] = frozenset(
    {
        "ip",
        "client_ip",
        "email",
        "name",
        "phone",
        "message",
        "transcript",
        "audio",
        "authorization",
        "api_key",
    }
)

# Built-in LogRecord attributes required by Python's logging machinery (notably `name`,
# which holds the logger name such as "bhashasetu" rather than a user's name).
STANDARD_LOG_RECORD_ATTRS: frozenset[str] = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "taskName",
    }
)

OPTIONAL_TELEMETRY_KEYS: tuple[str, ...] = (
    "request_id",
    "method",
    "path",
    "status_code",
    "latency_ms",
    "error_code",
)

EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
BEARER_PATTERN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*")
KV_SECRET_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|api[_-]?subscription[_-]?key|sarvam[_-]?api[_-]?key|authorization|token|secret)\s*([:=])\s*(['\"]?)[A-Za-z0-9\-._~+/=]{8,}\3"
)
KEY_PREFIX_PATTERN = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|sk_live_[A-Za-z0-9]{12,}|AIza[0-9A-Za-z\-_]{20,})\b"
)


def _redact_text(text: str) -> str:
    """Redact accidental email addresses and API key patterns from text."""
    redacted = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
    redacted = BEARER_PATTERN.sub("Bearer [REDACTED_KEY]", redacted)
    redacted = KV_SECRET_PATTERN.sub(r"\1\2[REDACTED_KEY]", redacted)
    redacted = KEY_PREFIX_PATTERN.sub("[REDACTED_KEY]", redacted)
    return redacted


def _sanitize_value(value: Any) -> Any:
    """Recursively redact sensitive strings inside log formatting arguments."""
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, dict):
        return {k: _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_sanitize_value(item) for item in value)
    if isinstance(value, list):
        return [_sanitize_value(item) for item in value]
    return value


class ZeroPIIFilter(logging.Filter):
    """Strip forbidden PII attributes and redact sensitive patterns from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        for key in list(record.__dict__.keys()):
            if key in STANDARD_LOG_RECORD_ATTRS:
                continue
            if key.lower() in FORBIDDEN_PII_KEYS:
                delattr(record, key)
                continue
            value = record.__dict__.get(key)
            if isinstance(value, str):
                setattr(record, key, _redact_text(value))
            elif isinstance(value, dict):
                setattr(
                    record,
                    key,
                    {
                        k: _sanitize_value(v)
                        for k, v in value.items()
                        if str(k).lower() not in FORBIDDEN_PII_KEYS
                    },
                )

        if isinstance(record.msg, str):
            record.msg = _redact_text(record.msg)

        if record.args is not None:
            record.args = _sanitize_value(record.args)

        return True


class ZeroPIIJsonFormatter(logging.Formatter):
    """Format log records as compact single-line JSON with strictly allowed fields."""

    def format(self, record: logging.LogRecord) -> str:
        raw_event = getattr(record, "event", None)
        event_text = str(raw_event) if raw_event is not None else record.getMessage()

        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": getattr(record, "name", "bhashasetu"),
            "event": _redact_text(event_text),
        }

        for field in OPTIONAL_TELEMETRY_KEYS:
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = _redact_text(value) if isinstance(value, str) else value

        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure and return the Zero-PII ``bhashasetu`` telemetry logger."""
    logger = logging.getLogger("bhashasetu")
    resolved_level = getattr(logging, level.upper(), logging.INFO)
    if not isinstance(resolved_level, int):
        resolved_level = logging.INFO

    logger.setLevel(resolved_level)
    logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(resolved_level)
    handler.addFilter(ZeroPIIFilter())
    handler.setFormatter(ZeroPIIJsonFormatter())

    logger.addHandler(handler)
    logger.propagate = False
    return logger
