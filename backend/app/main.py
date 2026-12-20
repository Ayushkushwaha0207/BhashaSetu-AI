"""FastAPI application entrypoint and frozen Phase 1 route contract."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import time
import uuid
from typing import Any

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from slowapi.errors import RateLimitExceeded
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.config import get_settings
from app.logging_config import setup_logging
from app.rate_limit import limiter
from app.schemas import (
    ChapterBundle,
    ErrorResponse,
    HealthResponse,
    ReadingLevel,
    SubjectType,
    TranscribeResponse,
    TutorChatRequest,
    TutorChatResponse,
)
from app.services.bundle_store import (
    BundleStoreError,
    get_bundle_store,
    sanitize_chapter_id,
)
from app.services.generator import GenerationError, generate_calibrated_module
from app.services.ingestion import IngestionError, ingest_pdf
from app.services.preset_compiler import (
    OFFLINE_BUDGET_BYTES,
    PresetError,
    compute_exact_bundle_bytes,
)
from app.services.rag import RAGError, get_rag_store
from app.services.speech import (
    SpeechError,
    synthesize_opus_explainer,
    transcribe_student_doubt,
)
from app.services.tutor import TutorError, run_tutor_turn

settings = get_settings()
logger = setup_logging(settings.LOG_LEVEL)


class RequestTelemetryMiddleware:
    """Attach a short UUID4 ``X-Request-Id`` and emit Zero-PII request telemetry."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        state = scope.setdefault("state", {})
        request_id = uuid.uuid4().hex[:12]
        state["request_id"] = request_id

        method = scope.get("method", "")
        path = scope.get("path", "")
        status_code = 500
        start_time = time.perf_counter()

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                headers = MutableHeaders(scope=message)
                headers["X-Request-Id"] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            extra: dict[str, Any] = {
                "event": "http_request",
                "request_id": request_id,
                "method": method,
                "path": path,
                "status_code": status_code,
                "latency_ms": latency_ms,
            }
            error_code = state.get("error_code")
            if error_code:
                extra["error_code"] = error_code
            logger.info("http_request", extra=extra)


class UploadSizeGuardMiddleware:
    """Reject oversized uploads early by checking the ``Content-Length`` header."""

    def __init__(self, app: ASGIApp, max_pdf_bytes: int, max_audio_bytes: int) -> None:
        self.app = app
        self.limits = {
            "/api/chapters/ingest": max_pdf_bytes,
            "/api/speech/transcribe": max_audio_bytes,
        }

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        limit_bytes = self.limits.get(path)
        if limit_bytes is None:
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        content_length_raw = headers.get("content-length")
        if content_length_raw is None:
            await self.app(scope, receive, send)
            return

        state = scope.setdefault("state", {})
        request_id = state.get("request_id")

        try:
            content_length = int(content_length_raw)
            if content_length < 0:
                raise ValueError("Negative Content-Length")
        except ValueError:
            state["error_code"] = "INVALID_CONTENT_LENGTH"
            response = JSONResponse(
                status_code=400,
                content=ErrorResponse(
                    errorCode="INVALID_CONTENT_LENGTH",
                    message="Invalid Content-Length header.",
                    requestId=request_id,
                ).model_dump(),
            )
            await response(scope, receive, send)
            return

        if content_length > limit_bytes:
            state["error_code"] = "PAYLOAD_TOO_LARGE"
            response = JSONResponse(
                status_code=413,
                content=ErrorResponse(
                    errorCode="PAYLOAD_TOO_LARGE",
                    message=f"Payload exceeds maximum allowed upload size of {limit_bytes} bytes.",
                    requestId=request_id,
                ).model_dump(),
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)


class SecurityHeadersMiddleware:
    """Attach baseline hardening security headers on every HTTP response."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Content-Type-Options"] = "nosniff"
                headers["Referrer-Policy"] = "no-referrer"
                headers["X-Frame-Options"] = "DENY"
            await send(message)

        await self.app(scope, receive, send_wrapper)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Hydrate persisted RAG and ChapterBundle stores on application startup."""
    del app
    hydrated_rag = get_rag_store().hydrate_from_disk()
    hydrated_bundles = get_bundle_store().hydrate_from_disk()
    logger.info(
        "startup_rag_hydrated",
        extra={
            "event": (
                f"startup_hydrated rag_chapters={hydrated_rag} "
                f"bundles={hydrated_bundles}"
            )
        },
    )
    yield


app = FastAPI(
    title="BhashaSetu AI API",
    version="0.1.0",
    description="Offline-first bilingual STEM learning backend (Zero-PII).",
    lifespan=lifespan,
    responses={
        400: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
app.state.limiter = limiter

# Middleware wraps as a stack (last added = outermost):
# CORSMiddleware -> SecurityHeadersMiddleware -> RequestTelemetryMiddleware -> UploadSizeGuardMiddleware -> Router
app.add_middleware(
    UploadSizeGuardMiddleware,
    max_pdf_bytes=settings.max_pdf_bytes,
    max_audio_bytes=settings.max_audio_bytes,
)
app.add_middleware(RequestTelemetryMiddleware)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-Request-Id", "Content-Length"],
)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    """Return uniform Zero-PII ``ErrorResponse`` for HTTP exceptions."""
    request_id = getattr(request.state, "request_id", None)
    error_code = f"HTTP_{exc.status_code}"
    request.state.error_code = error_code
    message = (
        exc.detail
        if isinstance(exc.detail, str) and exc.detail.strip()
        else f"HTTP error {exc.status_code}."
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            errorCode=error_code,
            message=message,
            requestId=request_id,
        ).model_dump(),
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return clean 422 ``ErrorResponse`` without echoing raw user input strings."""
    del exc
    request_id = getattr(request.state, "request_id", None)
    error_code = "VALIDATION_ERROR"
    request.state.error_code = error_code
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(
            errorCode=error_code,
            message="Request validation failed. Check field names, types, and constraints.",
            requestId=request_id,
        ).model_dump(),
    )


@app.exception_handler(RateLimitExceeded)
async def rate_limit_exceeded_handler(
    request: Request, exc: RateLimitExceeded
) -> JSONResponse:
    """Return uniform 429 ``ErrorResponse`` with ``Retry-After`` header."""
    del exc
    request_id = getattr(request.state, "request_id", None)
    request.state.error_code = "RATE_LIMIT_EXCEEDED"
    return JSONResponse(
        status_code=429,
        content=ErrorResponse(
            errorCode="RATE_LIMIT_EXCEEDED",
            message="Rate limit exceeded. Please wait briefly and try again.",
            requestId=request_id,
        ).model_dump(),
        headers={"Retry-After": "60"},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Return generic 500 ``ErrorResponse`` without exposing tracebacks or inputs."""
    del exc
    request_id = getattr(request.state, "request_id", None)
    error_code = "INTERNAL_SERVER_ERROR"
    request.state.error_code = error_code
    headers = {
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
        "X-Frame-Options": "DENY",
    }
    if request_id:
        headers["X-Request-Id"] = request_id
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            errorCode=error_code,
            message="An unexpected server error occurred.",
            requestId=request_id,
        ).model_dump(),
        headers=headers,
    )


_NOT_FOUND_CODES = frozenset({"CHAPTER_NOT_INDEXED", "AUDIO_NOT_FOUND"})
_BAD_REQUEST_CODES = frozenset(
    {
        "EMPTY_PDF",
        "INVALID_PDF_HEADER",
        "ENCRYPTED_PDF",
        "CORRUPTED_PDF",
        "NO_EXTRACTABLE_TEXT",
        "EMPTY_AUDIO",
        "UNSUPPORTED_AUDIO_FORMAT",
        "INVALID_CHAPTER_ID",
        "EMPTY_QUERY",
        "EMPTY_AUDIO_SCRIPT",
        "EMPTY_CHUNKS",
    }
)


def _domain_error_response(
    request: Request, error_code: str, message: str
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)
    if error_code in _NOT_FOUND_CODES:
        status_code = 404
        out_code = error_code
        out_msg = message
    elif error_code in _BAD_REQUEST_CODES:
        status_code = 400
        out_code = error_code
        out_msg = message
    elif error_code == "AUTH_ERROR":
        status_code = 502
        out_code = "UPSTREAM_AUTH_ERROR"
        out_msg = "Upstream AI service authentication failed."
    else:
        status_code = 502
        out_code = "UPSTREAM_AI_ERROR"
        out_msg = "Upstream AI processing failed."

    request.state.error_code = out_code
    return JSONResponse(
        status_code=status_code,
        content=ErrorResponse(
            errorCode=out_code,
            message=out_msg,
            requestId=request_id,
        ).model_dump(),
    )


@app.exception_handler(IngestionError)
async def ingestion_error_handler(
    request: Request, exc: IngestionError
) -> JSONResponse:
    return _domain_error_response(request, exc.error_code, exc.message)


@app.exception_handler(RAGError)
async def rag_error_handler(request: Request, exc: RAGError) -> JSONResponse:
    return _domain_error_response(request, exc.error_code, exc.message)


@app.exception_handler(GenerationError)
async def generation_error_handler(
    request: Request, exc: GenerationError
) -> JSONResponse:
    return _domain_error_response(request, exc.error_code, exc.message)


@app.exception_handler(SpeechError)
async def speech_error_handler(request: Request, exc: SpeechError) -> JSONResponse:
    return _domain_error_response(request, exc.error_code, exc.message)


@app.exception_handler(TutorError)
async def tutor_error_handler(request: Request, exc: TutorError) -> JSONResponse:
    return _domain_error_response(request, exc.error_code, exc.message)


@app.exception_handler(BundleStoreError)
async def bundle_store_error_handler(
    request: Request, exc: BundleStoreError
) -> JSONResponse:
    return _domain_error_response(request, exc.error_code, exc.message)


@app.exception_handler(PresetError)
async def preset_error_handler(request: Request, exc: PresetError) -> JSONResponse:
    return _domain_error_response(request, exc.error_code, exc.message)


def _not_implemented_response(request: Request, message: str) -> JSONResponse:
    """Return a frozen 501 Not Implemented ``ErrorResponse`` envelope."""
    request_id = getattr(request.state, "request_id", None)
    request.state.error_code = "NOT_IMPLEMENTED"
    return JSONResponse(
        status_code=501,
        content=ErrorResponse(
            errorCode="NOT_IMPLEMENTED",
            message=message,
            requestId=request_id,
        ).model_dump(),
    )


def _payload_too_large_response(request: Request, limit_bytes: int) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)
    request.state.error_code = "PAYLOAD_TOO_LARGE"
    return JSONResponse(
        status_code=413,
        content=ErrorResponse(
            errorCode="PAYLOAD_TOO_LARGE",
            message=f"Payload exceeds maximum allowed upload size of {limit_bytes} bytes.",
            requestId=request_id,
        ).model_dump(),
    )


def _run_ingest_pipeline(
    pdf_bytes: bytes,
    filename: str,
    subject: SubjectType,
    reading_level: ReadingLevel,
) -> ChapterBundle:
    ingested = ingest_pdf(pdf_bytes=pdf_bytes, filename=filename)
    get_rag_store().index_chapter(ingested, persist_chunks=True)
    generated = generate_calibrated_module(
        ingested=ingested,
        subject=subject,
        reading_level=reading_level,
    )
    audio_bytes, audio_meta = synthesize_opus_explainer(
        script_text=generated.audioScript,
        chapter_id=ingested.chapterId,
    )
    bundle_store = get_bundle_store()
    bundle_store.save_audio(ingested.chapterId, audio_bytes)

    bundle = ChapterBundle(
        chapterId=ingested.chapterId,
        title=generated.title,
        subject=generated.subject,
        readingLevel=generated.readingLevel,
        lockedGlossary=generated.lockedGlossary,
        summaryBlocks=generated.summaryBlocks,
        workedExamples=generated.workedExamples,
        quiz=generated.quiz,
        literalComparison=generated.literalComparison,
        audioMeta=audio_meta,
        totalBundleBytes=1,
    )
    bundle, _, exact_total = compute_exact_bundle_bytes(bundle, audio_meta.sizeBytes)
    if exact_total >= OFFLINE_BUDGET_BYTES:
        logger.warning(
            "ingest_bundle_over_budget",
            extra={
                "event": f"ingest_bundle_over_budget total_bytes={exact_total}",
                "error_code": "OVER_OFFLINE_BUDGET",
            },
        )

    bundle_store.save_bundle(bundle)
    return bundle


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """Return service health and non-secret Sarvam API configuration status."""
    eff_settings = get_settings()
    return HealthResponse(
        environment=eff_settings.ENVIRONMENT,
        sarvamKeyConfigured=eff_settings.sarvam_key_configured,
    )


@app.get(
    "/api/chapters/presets",
    response_model=list[ChapterBundle],
    responses={422: {"model": ErrorResponse}},
    tags=["Chapters"],
)
async def get_chapter_presets(
    response: Response,
    reading_level: ReadingLevel | None = None,
) -> list[ChapterBundle]:
    """List pre-compiled offline-ready chapter bundles."""
    bundles = get_bundle_store().list_bundles(reading_level=reading_level)
    bundles.sort(
        key=lambda b: (b.subject, b.title.lower(), b.readingLevel, b.chapterId)
    )
    response.headers["Cache-Control"] = "public, max-age=300"
    return bundles


@app.post(
    "/api/chapters/ingest",
    response_model=ChapterBundle,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
    },
    tags=["Chapters"],
)
@limiter.limit(lambda: get_settings().RATE_LIMIT_INGEST)
async def ingest_chapter_pdf(
    request: Request,
    pdf: UploadFile = File(...),
    subject: SubjectType = Form(...),
    reading_level: ReadingLevel = Form("intermediate"),
) -> ChapterBundle | JSONResponse:
    """Ingest a STEM textbook PDF into a bilingual offline-ready ChapterBundle."""
    eff_settings = get_settings()
    pdf_bytes = await pdf.read()
    if len(pdf_bytes) > eff_settings.max_pdf_bytes:
        return _payload_too_large_response(request, eff_settings.max_pdf_bytes)

    return await run_in_threadpool(
        _run_ingest_pipeline,
        pdf_bytes,
        pdf.filename or "chapter.pdf",
        subject,
        reading_level,
    )


@app.get(
    "/api/chapters/{chapter_id}/audio.opus",
    responses={
        200: {"content": {"audio/ogg; codecs=opus": {}}},
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
    },
    tags=["Chapters"],
)
async def get_chapter_audio(chapter_id: str) -> Response:
    """Stream chapter Opus audio narration for IndexedDB offline caching."""
    safe_id = sanitize_chapter_id(chapter_id)
    audio_bytes = get_bundle_store().load_audio(safe_id)
    return Response(
        content=audio_bytes,
        media_type="audio/ogg; codecs=opus",
        headers={
            "Accept-Ranges": "bytes",
            "Cache-Control": "public, max-age=31536000, immutable",
            "Content-Disposition": f'inline; filename="{safe_id}.opus"',
        },
    )


@app.post(
    "/api/speech/transcribe",
    response_model=TranscribeResponse,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
    },
    tags=["Speech"],
)
@limiter.limit(lambda: get_settings().RATE_LIMIT_TRANSCRIBE)
async def transcribe_speech(
    request: Request,
    audio: UploadFile = File(...),
    chapter_id: str = Form(...),
) -> TranscribeResponse | JSONResponse:
    """Transcribe a student voice query in Hindi/English STEM context."""
    eff_settings = get_settings()
    audio_bytes = await audio.read()
    if len(audio_bytes) > eff_settings.max_audio_bytes:
        return _payload_too_large_response(request, eff_settings.max_audio_bytes)

    locked_terms = get_bundle_store().get_locked_terms(chapter_id)
    return await run_in_threadpool(
        transcribe_student_doubt,
        audio_bytes=audio_bytes,
        filename=audio.filename or "doubt.webm",
        content_type=audio.content_type,
        locked_terms=locked_terms,
    )


@app.post(
    "/api/tutor/chat",
    response_model=TutorChatResponse,
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
    },
    tags=["Tutor"],
)
@limiter.limit(lambda: get_settings().RATE_LIMIT_TUTOR)
async def tutor_chat(request: Request, payload: TutorChatRequest) -> TutorChatResponse:
    """Run grounded Socratic or Exam Coach tutoring turn."""
    del request
    safe_id = sanitize_chapter_id(payload.chapterId)
    locked_terms = get_bundle_store().get_locked_terms(safe_id)
    return await run_in_threadpool(
        run_tutor_turn,
        request=payload,
        rag_store=get_rag_store(),
        locked_terms=locked_terms,
    )
