"""Phase 1 unit tests: Frozen API contract, middleware guards, and Zero-PII enforcement."""

from __future__ import annotations

import json
import logging

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import get_settings
from app.logging_config import ZeroPIIFilter, ZeroPIIJsonFormatter
from app.main import app
from app.schemas import (
    ChapterBundle,
    ErrorResponse,
    ExamCoachFeedback,
    GlossaryItem,
    HealthResponse,
    QuizQuestion,
)

client = TestClient(app)


def _sample_chapter_bundle_dict() -> dict:
    return {
        "chapterId": "cs-recursion-01",
        "title": "Recursion and Call Stack",
        "subject": "CS",
        "readingLevel": "intermediate",
        "lockedGlossary": [
            {
                "term": "Base Case",
                "hindiCue": "वह शर्त जहाँ recursion रुकता है",
                "page": 2,
            }
        ],
        "summaryBlocks": [
            {
                "heading": "What is Recursion?",
                "codeMixedBody": "जब एक function खुद को call करता है, उसे recursion कहते हैं।",
                "sourceCitation": {"section": "1.1 Introduction", "page": 1},
                "lowConfidence": False,
            }
        ],
        "workedExamples": [
            {
                "problem": "Compute factorial(3)",
                "steps": [
                    "factorial(3) = $3 \\times \\text{factorial}(2)$",
                    "Base case: factorial(0) = 1",
                ],
                "finalAnswer": "6",
                "sourceCitation": {"section": "1.2 Factorial", "page": 3},
            }
        ],
        "quiz": [
            {
                "question": "Which condition stops infinite recursion?",
                "bloomLevel": "Remember",
                "options": ["Base Case", "Loop Counter", "Heap Pointer"],
                "correctIndex": 0,
                "explanationHindi": "Base Case के बिना function बार-बार call होता रहेगा।",
            }
        ],
        "literalComparison": {
            "englishOriginal": "Stack overflow occurs without a base case.",
            "literalHindiBad": "आधार मामले के बिना ढेर अतिप्रवाह होता है।",
            "bhashaSetuCodeMixed": "बिना Base Case के Stack Overflow हो जाता है।",
        },
        "audioMeta": {
            "codec": "opus",
            "sampleRate": 16000,
            "durationSec": 45,
            "audioUrl": "/api/chapters/cs-recursion-01/audio.opus",
            "sizeBytes": 180000,
        },
        "totalBundleBytes": 215000,
    }


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert "X-Request-Id" in response.headers
    assert len(response.headers["X-Request-Id"]) > 0

    parsed = HealthResponse.model_validate(response.json())
    assert parsed.status == "ok"
    assert parsed.service == "bhashasetu-ai-backend"
    assert parsed.version == "0.1.0"


def test_openapi_contract_complete() -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    spec = response.json()

    expected_paths = {
        "/health",
        "/api/chapters/presets",
        "/api/chapters/ingest",
        "/api/chapters/{chapter_id}/audio.opus",
        "/api/speech/transcribe",
        "/api/tutor/chat",
    }
    assert expected_paths.issubset(set(spec["paths"].keys()))

    expected_schemas = {
        "ChapterBundle",
        "GlossaryItem",
        "SummaryBlock",
        "WorkedExample",
        "QuizQuestion",
        "LiteralComparison",
        "AudioMeta",
        "TranscribeResponse",
        "TutorChatRequest",
        "TutorChatResponse",
        "ExamCoachFeedback",
        "ErrorResponse",
        "HealthResponse",
    }
    actual_schemas = set(spec["components"]["schemas"].keys())
    assert expected_schemas.issubset(actual_schemas)


def test_ingest_payload_too_large() -> None:
    settings = get_settings()
    oversized = settings.max_pdf_bytes + 1
    response = client.post(
        "/api/chapters/ingest",
        headers={"Content-Length": str(oversized)},
    )
    assert response.status_code == 413
    err = ErrorResponse.model_validate(response.json())
    assert err.errorCode == "PAYLOAD_TOO_LARGE"
    assert err.requestId is not None and len(err.requestId) > 0


def test_transcribe_payload_too_large() -> None:
    settings = get_settings()
    oversized = settings.max_audio_bytes + 1
    response = client.post(
        "/api/speech/transcribe",
        headers={"Content-Length": str(oversized)},
    )
    assert response.status_code == 413
    err = ErrorResponse.model_validate(response.json())
    assert err.errorCode == "PAYLOAD_TOO_LARGE"
    assert err.requestId is not None and len(err.requestId) > 0


def test_presets_endpoint_returns_list() -> None:
    presets_resp = client.get("/api/chapters/presets")
    assert presets_resp.status_code == 200
    assert isinstance(presets_resp.json(), list)


def test_validation_error_returns_clean_422() -> None:
    leaked_email_value = "private.student.123@example.edu"
    response = client.post(
        "/api/tutor/chat",
        json={
            "chapterId": "cs-recursion-01",
            "mode": "socratic",
            "message": "Explain recursion",
            "studentEmail": leaked_email_value,
        },
    )
    assert response.status_code == 422
    err = ErrorResponse.model_validate(response.json())
    assert err.errorCode == "VALIDATION_ERROR"
    assert err.requestId is not None
    assert leaked_email_value not in response.text


def test_schema_validators() -> None:
    raw_bundle = _sample_chapter_bundle_dict()
    bundle = ChapterBundle.model_validate(raw_bundle)
    dumped = bundle.model_dump()
    assert dumped == raw_bundle
    assert ChapterBundle.model_validate(dumped) == bundle

    with pytest.raises(ValidationError):
        QuizQuestion(
            question="What is O(1)?",
            bloomLevel="Remember",
            options=["Constant", "Linear"],
            correctIndex=2,
            explanationHindi="O(1) constant time है।",
        )

    with pytest.raises(ValidationError):
        GlossaryItem(
            term="X" * 65,
            hindiCue="अमान्य लंबाई",
            page=1,
        )

    with pytest.raises(ValidationError):
        ExamCoachFeedback(
            scoreOutOf5=6,
            usedTerms=["Base Case"],
            missingTerms=[],
            hindiFeedback="अच्छा प्रयास है।",
            improvedEnglishAnswer="A base case stops recursion.",
        )


def test_zero_pii_log_filter() -> None:
    record = logging.LogRecord(
        name="bhashasetu",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Failed login for student.user@college.ac.in",
        args=(),
        exc_info=None,
    )
    record.email = "student.user@college.ac.in"
    record.client_ip = "203.0.113.42"
    record.message = "Raw student chat message"
    record.request_id = "req123456"

    log_filter = ZeroPIIFilter()
    assert log_filter.filter(record) is True

    assert not hasattr(record, "email")
    assert not hasattr(record, "client_ip")
    assert not hasattr(record, "message")
    assert hasattr(record, "request_id")

    rendered_msg = record.getMessage()
    assert "student.user@college.ac.in" not in rendered_msg
    assert "[REDACTED_EMAIL]" in rendered_msg

    formatted = ZeroPIIJsonFormatter().format(record)
    parsed = json.loads(formatted)
    assert set(parsed.keys()).issubset(
        {
            "timestamp",
            "level",
            "logger",
            "event",
            "request_id",
            "method",
            "path",
            "status_code",
            "latency_ms",
            "error_code",
        }
    )
    assert "student.user@college.ac.in" not in formatted
    assert "203.0.113.42" not in formatted
    assert "Raw student chat message" not in formatted
