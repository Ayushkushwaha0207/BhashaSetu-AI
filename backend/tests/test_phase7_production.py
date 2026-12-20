"""Phase 7 deterministic offline production hardening, cold-restart & parity tests."""

from __future__ import annotations

import anyio
import base64
import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pymupdf as fitz
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from starlette.requests import Request

import app.main as main_module
import app.schemas as schemas_module
from app.config import get_settings
from app.main import app
from app.rate_limit import get_anonymous_client_key, reset_rate_limiter
from app.schemas import ErrorResponse, TutorChatResponse
from app.services.bundle_store import ChapterBundleStore, reset_bundle_store
from app.services.preset_compiler import compile_single_preset
from app.services.rag import ChapterRAGStore, reset_rag_store

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = REPO_ROOT / "backend"


def _load_smoke_module():
    import importlib.util

    smoke_path = BACKEND_DIR / "scripts" / "smoke_test_deployed.py"
    spec = importlib.util.spec_from_file_location("smoke_test_deployed", smoke_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_pdf_bytes() -> bytes:
    with fitz.open() as doc:
        p1 = doc.new_page()
        p1.insert_text((72, 72), "1.1 Recursion Basics", fontsize=14, fontname="hebo")
        p1.insert_text(
            (72, 108),
            "Recursion means a function calls itself until reaching a base case.",
            fontsize=11,
            fontname="helv",
        )
        p2 = doc.new_page()
        p2.insert_text((72, 72), "1.2 Call Stack", fontsize=14, fontname="hebo")
        p2.insert_text(
            (72, 108),
            "Each recursive invocation pushes an activation frame onto the call stack.",
            fontsize=11,
            fontname="helv",
        )
        return doc.tobytes()


def _mock_compile_clients():
    pass1 = json.dumps(
        {
            "glossary": [
                {"term": "recursion", "hindiCue": "आत्म-कॉल", "page": 1},
                {"term": "base case", "hindiCue": "रोकने की शर्त", "page": 1},
                {"term": "call stack", "hindiCue": "कॉल स्टैक", "page": 2},
            ]
        },
        ensure_ascii=False,
    )
    pass2 = json.dumps(
        {
            "summaryBlocks": [
                {
                    "heading": "Recursion क्या है?",
                    "codeMixedBody": "जब function खुद को call करता है तो recursion होता है और base case इसे रोकता है।",
                    "sourceCitation": {"section": "1.1 Recursion Basics", "page": 1},
                    "lowConfidence": False,
                },
                {
                    "heading": "Call Stack",
                    "codeMixedBody": "हर invocation call stack में store होता है।",
                    "sourceCitation": {"section": "1.2 Call Stack", "page": 2},
                    "lowConfidence": False,
                },
            ],
            "workedExamples": [
                {
                    "problem": "factorial(3)",
                    "steps": ["3 * factorial(2)", "Base case factorial(1) = 1"],
                    "finalAnswer": "6",
                    "sourceCitation": {"section": "1.2 Call Stack", "page": 2},
                }
            ],
            "quiz": [
                {
                    "question": "What stops recursion?",
                    "bloomLevel": "Remember",
                    "options": ["Base case", "Loop"],
                    "correctIndex": 0,
                    "explanationHindi": "Base case recursion को रोकता है।",
                }
            ],
            "literalComparison": {
                "englishOriginal": "Recursion uses a base case.",
                "literalHindiBad": "पुनरावृत्ति आधार मामला उपयोग करती है।",
                "bhashaSetuCodeMixed": "Recursion में base case उपयोग होता है।",
            },
            "audioScript": "नमस्ते students! आज हम recursion, base case और call stack समझेंगे।",
        },
        ensure_ascii=False,
    )
    llm_client = MagicMock()
    llm_client.chat.completions.side_effect = [
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=pass1))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=pass2))]),
    ]
    speech_client = MagicMock()
    speech_client.text_to_speech.convert.return_value = SimpleNamespace(
        audios=[base64.b64encode(b"OggS\x00\x02phase7-opus-payload").decode("ascii")]
    )
    return llm_client, speech_client


def test_rate_limiter_enforces_429_with_error_response_and_zero_pii_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/tutor/chat",
        "headers": [(b"x-forwarded-for", b"203.0.113.42, 10.0.0.1")],
        "client": ("203.0.113.42", 12345),
    }
    anon_key = get_anonymous_client_key(Request(fake_scope))
    assert re.fullmatch(r"anon:[0-9a-f]{24}", anon_key)
    assert "203.0.113.42" not in anon_key

    settings = get_settings()
    orig_tutor_limit = settings.RATE_LIMIT_TUTOR
    monkeypatch.setattr(settings, "RATE_LIMIT_TUTOR", "2/minute")
    monkeypatch.setattr(
        main_module,
        "get_bundle_store",
        lambda: SimpleNamespace(get_locked_terms=lambda cid: ["recursion"]),
    )
    monkeypatch.setattr(
        main_module,
        "run_tutor_turn",
        lambda **kwargs: TutorChatResponse(
            reply="Recursion में base case ज़रूरी है।",
            citations=[],
            lowConfidence=False,
        ),
    )

    reset_rate_limiter()
    try:
        test_client = TestClient(app)
        payload = {
            "chapterId": "cs-demo",
            "mode": "socratic",
            "message": "What is recursion?",
        }
        headers = {"X-Forwarded-For": "203.0.113.42"}
        r1 = test_client.post("/api/tutor/chat", json=payload, headers=headers)
        r2 = test_client.post("/api/tutor/chat", json=payload, headers=headers)
        r3 = test_client.post("/api/tutor/chat", json=payload, headers=headers)

        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r3.status_code == 429
        assert r3.headers.get("retry-after") == "60"
        err = ErrorResponse.model_validate(r3.json())
        assert err.errorCode == "RATE_LIMIT_EXCEEDED"
        assert err.requestId is not None and len(err.requestId) > 0
    finally:
        settings.RATE_LIMIT_TUTOR = orig_tutor_limit
        reset_rate_limiter()


def test_security_headers_and_cors_preflight() -> None:
    test_client = TestClient(app)

    health_resp = test_client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.headers.get("x-content-type-options") == "nosniff"
    assert health_resp.headers.get("referrer-policy") == "no-referrer"
    assert health_resp.headers.get("x-frame-options") == "DENY"

    cors_resp = test_client.options(
        "/api/chapters/presets",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert cors_resp.status_code == 200
    assert cors_resp.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_cold_restart_hydrates_presets_audio_and_rag_automatically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chroma_dir = tmp_path / "chroma"
    chunk_dir = tmp_path / "chunks"
    bundle_dir = tmp_path / "bundles"
    audio_dir = tmp_path / "audio"

    rag1 = ChapterRAGStore(
        persist_dir=chroma_dir,
        chunk_store_dir=chunk_dir,
        prefer_sarvam_embeddings=False,
    )
    bundles1 = ChapterBundleStore(bundle_dir=bundle_dir, audio_dir=audio_dir)
    llm_client, speech_client = _mock_compile_clients()

    compile_single_preset(
        pdf_bytes=_build_pdf_bytes(),
        filename="recursion.pdf",
        preset_id="cold-restart-preset",
        title="Cold Restart Recursion",
        subject="CS",
        reading_level="beginner",
        rag_store=rag1,
        bundle_store=bundles1,
        prefer_doc_ai=False,
        llm_client=llm_client,
        speech_client=speech_client,
    )

    settings = get_settings()
    monkeypatch.setattr(settings, "CHROMA_PERSIST_DIR", str(chroma_dir))
    monkeypatch.setattr(settings, "CHUNK_STORE_DIR", str(chunk_dir))
    monkeypatch.setattr(settings, "BUNDLE_STORE_DIR", str(bundle_dir))
    monkeypatch.setattr(settings, "AUDIO_STORE_DIR", str(audio_dir))
    monkeypatch.setattr(settings, "SARVAM_API_KEY", "")

    mock_tutor_llm = MagicMock()
    mock_tutor_llm.chat.completions.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="Recursion में base case रोकता है। अगला step क्या होगा?"
                )
            )
        ]
    )
    monkeypatch.setattr("app.services.tutor.get_sarvam_client", lambda: mock_tutor_llm)

    reset_rag_store()
    reset_bundle_store()
    reset_rate_limiter()
    try:
        with TestClient(app) as client:
            presets_resp = client.get("/api/chapters/presets")
            assert presets_resp.status_code == 200
            items = presets_resp.json()
            assert [i["chapterId"] for i in items] == ["cold-restart-preset"]

            audio_resp = client.get("/api/chapters/cold-restart-preset/audio.opus")
            assert audio_resp.status_code == 200
            assert audio_resp.content.startswith(b"OggS")

            tutor_resp = client.post(
                "/api/tutor/chat",
                json={
                    "chapterId": "cold-restart-preset",
                    "mode": "socratic",
                    "message": "recursion base case",
                    "readingLevel": "beginner",
                },
            )
            assert tutor_resp.status_code == 200
            parsed_tutor = TutorChatResponse.model_validate(tutor_resp.json())
            assert parsed_tutor.lowConfidence is False
            assert len(parsed_tutor.citations) >= 1
    finally:
        reset_rag_store()
        reset_bundle_store()
        reset_rate_limiter()


def test_smoke_test_deployed_suite_passes_against_asgi_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rag = ChapterRAGStore(
        persist_dir=tmp_path / "chroma",
        chunk_store_dir=tmp_path / "chunks",
        prefer_sarvam_embeddings=False,
    )
    bundles = ChapterBundleStore(
        bundle_dir=tmp_path / "bundles",
        audio_dir=tmp_path / "audio",
    )
    llm_client, speech_client = _mock_compile_clients()
    compile_single_preset(
        pdf_bytes=_build_pdf_bytes(),
        filename="recursion.pdf",
        preset_id="smoke-asgi-preset",
        title="Smoke ASGI Preset",
        subject="CS",
        reading_level="beginner",
        rag_store=rag,
        bundle_store=bundles,
        prefer_doc_ai=False,
        llm_client=llm_client,
        speech_client=speech_client,
    )

    monkeypatch.setattr(main_module, "get_rag_store", lambda: rag)
    monkeypatch.setattr(main_module, "get_bundle_store", lambda: bundles)

    smoke_mod = _load_smoke_module()

    class _SyncASGITransport(httpx.BaseTransport):
        def __init__(self, asgi_app) -> None:
            self._async_transport = httpx.ASGITransport(app=asgi_app)

        def handle_request(self, request: httpx.Request) -> httpx.Response:
            async def _dispatch() -> httpx.Response:
                request.stream = httpx.ByteStream(request.read())
                resp = await self._async_transport.handle_async_request(request)
                body = b"".join([chunk async for chunk in resp.stream])
                return httpx.Response(
                    status_code=resp.status_code,
                    headers=resp.headers,
                    stream=httpx.ByteStream(body),
                )

            return anyio.run(_dispatch)

    with httpx.Client(
        transport=_SyncASGITransport(app),
        base_url="http://testserver",
    ) as asgi_client:
        report = smoke_mod.run_smoke_suite(
            client=asgi_client,
            frontend_origin="http://localhost:3000",
            run_live_tutor=False,
        )

    assert report["allPassed"] is True
    for name in (
        "health",
        "cors_preflight",
        "presets_list",
        "audio_stream",
        "error_envelopes",
    ):
        assert report["checks"][name]["passed"] is True
        assert report["checks"][name]["status"] == "PASS"


def test_deployment_and_handoff_artifacts_exist_and_valid() -> None:
    dockerfile = (BACKEND_DIR / "Dockerfile").read_text(encoding="utf-8")
    dockerignore = (BACKEND_DIR / ".dockerignore").read_text(encoding="utf-8")
    render_yaml = (REPO_ROOT / "render.yaml").read_text(encoding="utf-8")
    handoff = (BACKEND_DIR / "API_HANDOFF.md").read_text(encoding="utf-8")

    assert "uvicorn app.main:app" in dockerfile
    assert "USER appuser" in dockerfile
    assert "app/presets" not in dockerignore
    assert "healthCheckPath: /health" in render_yaml

    for route in (
        "/health",
        "/api/chapters/presets",
        "/api/chapters/ingest",
        "/audio.opus",
        "/api/speech/transcribe",
        "/api/tutor/chat",
    ):
        assert route in handoff


def test_permanent_schema_to_typescript_contract_parity() -> None:
    ts_text = (REPO_ROOT / "types" / "contract.ts").read_text(encoding="utf-8")
    interfaces = {
        match.group(1): re.findall(r"^\s+([a-zA-Z0-9_]+)\??:", match.group(2), re.M)
        for match in re.finditer(
            r"export interface (\w+)\s*\{(.*?)\n\}", ts_text, re.S
        )
    }
    models = {
        name: list(cls.model_fields.keys())
        for name, cls in vars(schemas_module).items()
        if isinstance(cls, type)
        and issubclass(cls, BaseModel)
        and cls is not BaseModel
    }

    assert len(models) == 15
    assert set(interfaces.keys()) == set(models.keys())
    for name, fields in models.items():
        assert interfaces[name] == fields


def test_error_envelopes_never_leak_stack_traces_or_pii(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundles = ChapterBundleStore(
        bundle_dir=tmp_path / "bundles",
        audio_dir=tmp_path / "audio",
    )
    monkeypatch.setattr(main_module, "get_bundle_store", lambda: bundles)
    reset_rate_limiter()
    test_client = TestClient(app)

    r_400 = test_client.get("/api/chapters/bad..id/audio.opus")
    assert r_400.status_code == 400

    r_404 = test_client.get("/api/chapters/missing-id/audio.opus")
    assert r_404.status_code == 404

    settings = get_settings()
    r_413 = test_client.post(
        "/api/chapters/ingest",
        headers={"Content-Length": str(settings.max_pdf_bytes + 10)},
    )
    assert r_413.status_code == 413

    r_422 = test_client.post(
        "/api/tutor/chat",
        json={
            "chapterId": "cs-demo",
            "mode": "socratic",
            "message": "hello",
            "secretEmail": "leakcheck@example.com",
        },
    )
    assert r_422.status_code == 422

    for resp in (r_400, r_404, r_413, r_422):
        ErrorResponse.model_validate(resp.json())
        assert "Traceback" not in resp.text
        assert "leakcheck@example.com" not in resp.text


def test_smoke_test_cli_help_exits_zero() -> None:
    smoke_mod = _load_smoke_module()
    with pytest.raises(SystemExit) as exc_info:
        smoke_mod.main(["--help"])
    assert exc_info.value.code == 0
