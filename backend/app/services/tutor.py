"""Dual-mode grounded Socratic Tutor & Exam Coach powered by Sarvam 105B Conversations."""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from pydantic import ValidationError

from app.config import get_sarvam_client, get_settings
from app.schemas import (
    ExamCoachFeedback,
    SourceCitation,
    TutorChatRequest,
    TutorChatResponse,
)
from app.services.generator import READING_LEVEL_PROFILES, parse_llm_json
from app.services.rag import (
    TEACHER_NOTICE_BILINGUAL,
    ChapterRAGStore,
    RetrievedChunk,
    get_rag_store,
)

logger = logging.getLogger("bhashasetu")


class TutorError(Exception):
    """Structured exception raised during tutor dialogue or Exam Coach evaluation."""

    def __init__(self, error_code: str, message: str) -> None:
        self.error_code = error_code
        self.message = message
        super().__init__(f"{error_code}: {message}")


def _deduplicate_citations(chunks: list[RetrievedChunk]) -> list[SourceCitation]:
    seen: set[tuple[str, int]] = set()
    citations: list[SourceCitation] = []
    for chunk in chunks:
        key = (chunk.section, chunk.page)
        if key in seen:
            continue
        seen.add(key)
        citations.append(SourceCitation(section=chunk.section, page=chunk.page))
    return citations


def _extract_status_code(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    resp = getattr(exc, "response", None)
    resp_status = getattr(resp, "status_code", None)
    return resp_status if isinstance(resp_status, int) else None


def _is_transient_error(exc: Exception) -> bool:
    status = _extract_status_code(exc)
    if status in (429, 502, 503, 504):
        return True
    name = type(exc).__name__.lower()
    return any(
        token in name
        for token in (
            "timeout",
            "connection",
            "ratelimit",
            "toomanyrequests",
            "serviceunavailable",
            "badgateway",
            "transport",
        )
    )


def _call_tutor_chat(
    client: Any,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    json_mode: bool = False,
) -> str:
    """Call ``sarvam-105b-conversations`` (never passing ``reasoning_effort``)."""
    settings = get_settings()
    base_kwargs: dict[str, Any] = {
        "model": settings.TUTOR_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        base_kwargs["response_format"] = {"type": "json_object"}

    for attempt in range(3):
        kwargs = dict(base_kwargs)
        try:
            while True:
                try:
                    response = client.chat.completions(**kwargs)
                    break
                except TypeError as type_err:
                    msg = str(type_err)
                    if "response_format" in kwargs and "response_format" in msg:
                        del kwargs["response_format"]
                        base_kwargs.pop("response_format", None)
                        continue
                    match = re.search(
                        r"unexpected keyword argument ['\"]([^'\"]+)['\"]", msg
                    )
                    if match and match.group(1) == "response_format" and "response_format" in kwargs:
                        del kwargs["response_format"]
                        base_kwargs.pop("response_format", None)
                        continue
                    raise

            choices = getattr(response, "choices", None) or []
            if not choices:
                raise TutorError(
                    "TUTOR_EMPTY_RESPONSE",
                    "Sarvam Conversations returned zero choices.",
                )
            message = getattr(choices[0], "message", None)
            content = (getattr(message, "content", None) or "").strip()
            if not content:
                raise TutorError(
                    "TUTOR_EMPTY_RESPONSE",
                    "Sarvam Conversations returned empty message content.",
                )
            return content

        except TutorError:
            raise
        except Exception as exc:
            status = _extract_status_code(exc)
            if status in (401, 403) or type(exc).__name__ in (
                "UnauthorizedError",
                "ForbiddenError",
            ):
                raise TutorError(
                    "AUTH_ERROR",
                    f"Sarvam Conversations authentication failed ({status or type(exc).__name__}).",
                ) from exc
            if attempt < 2 and _is_transient_error(exc):
                time.sleep(float(2**attempt))
                continue
            raise TutorError(
                "TUTOR_API_ERROR",
                f"Sarvam Conversations call failed: {type(exc).__name__}",
            ) from exc

    raise TutorError("TUTOR_API_ERROR", "Sarvam Conversations exhausted retries.")


def _parse_exam_coach_payload(raw_text: str) -> tuple[str, ExamCoachFeedback]:
    parsed = parse_llm_json(raw_text)
    if not isinstance(parsed, dict):
        raise TutorError(
            "TUTOR_VALIDATION_FAILED",
            "Exam Coach response JSON must be an object.",
        )

    reply = str(parsed.get("reply") or "").strip()
    if not reply:
        raise TutorError(
            "TUTOR_VALIDATION_FAILED",
            "Exam Coach JSON is missing non-empty 'reply'.",
        )

    raw_score = parsed.get("scoreOutOf5", 0)
    try:
        clamped_score = max(0, min(5, int(raw_score)))
    except (TypeError, ValueError) as exc:
        raise TutorError(
            "TUTOR_VALIDATION_FAILED", "Exam Coach 'scoreOutOf5' must be an integer."
        ) from exc

    feedback = ExamCoachFeedback.model_validate(
        {
            "scoreOutOf5": clamped_score,
            "usedTerms": [str(t) for t in (parsed.get("usedTerms") or [])],
            "missingTerms": [str(t) for t in (parsed.get("missingTerms") or [])],
            "hindiFeedback": str(parsed.get("hindiFeedback") or "").strip(),
            "improvedEnglishAnswer": str(
                parsed.get("improvedEnglishAnswer") or ""
            ).strip(),
        }
    )
    return reply, feedback


def run_tutor_turn(
    request: TutorChatRequest,
    rag_store: ChapterRAGStore | None = None,
    locked_terms: list[str] | None = None,
    client: Any = None,
) -> TutorChatResponse:
    """Execute one grounded Socratic or Exam Coach turn against a chapter's RAG index."""
    started = time.monotonic()
    store = rag_store or get_rag_store()
    retrieval = store.retrieve(
        chapter_id=request.chapterId,
        query=request.message,
        top_k=4,
    )

    if retrieval.lowConfidence:
        citations: list[SourceCitation] = []
        teacher_notice: str | None = (
            retrieval.teacherNotice or TEACHER_NOTICE_BILINGUAL
        )
    else:
        citations = _deduplicate_citations(retrieval.chunks)
        teacher_notice = None

    recent_history = request.history[-8:]
    context_blocks = "\n\n".join(
        f"[SECTION: {chunk.section} | PAGE: {chunk.page}]\n{chunk.text}"
        for chunk in retrieval.chunks
    )
    terms_list = ", ".join((locked_terms or [])[:40])
    level_guidance = READING_LEVEL_PROFILES[request.readingLevel]

    llm_client = client if client is not None else get_sarvam_client()

    if request.mode == "socratic":
        guardrail_note = (
            "IMPORTANT LOW-CONFIDENCE NOTICE: The student's question is NOT clearly covered "
            "in the uploaded chapter excerpts. Politely tell the student in Devanagari Hindi "
            "that this topic is not clearly present in their uploaded notes and they should verify "
            "it with their teacher. Do NOT fabricate facts."
            if retrieval.lowConfidence
            else (
                "Explain clearly using ONLY the provided chapter excerpts, and end with "
                "exactly 1 short Socratic guiding question in Devanagari Hindi so the student "
                "reasons out the next step."
            )
        )
        system_prompt = (
            "You are BhashaSetu AI Socratic STEM Tutor.\n"
            f"{level_guidance}\n"
            "RULES:\n"
            "1. Write conversational explanations strictly in natural, encouraging Devanagari Hindi "
            "(\\u0900-\\u097f). FORBID Romanised Hinglish.\n"
            f"2. Keep all locked STEM terms verbatim in Latin English: [{terms_list}].\n"
            f"3. {guardrail_note}\n\n"
            f"Chapter Context:\n{context_blocks}"
        )
        messages = (
            [{"role": "system", "content": system_prompt}]
            + [{"role": turn.role, "content": turn.content} for turn in recent_history]
            + [{"role": "user", "content": request.message}]
        )
        reply_text = _call_tutor_chat(
            llm_client,
            messages=messages,
            temperature=0.45,
            max_tokens=700,
            json_mode=False,
        )
        exam_feedback: ExamCoachFeedback | None = None
    else:
        low_conf_instruction = (
            "Note: Retrieved notes had low confidence for this draft; state clearly in "
            "hindiFeedback that the student should confirm missing syllabus details with their teacher.\n"
            if retrieval.lowConfidence
            else ""
        )
        system_prompt = (
            "You are BhashaSetu AI Exam Answer Coach for Indian undergraduate STEM exams.\n"
            f"{level_guidance}\n"
            f"{low_conf_instruction}"
            "Treat the student's message as their drafted English exam answer. Evaluate conceptual "
            "accuracy against the chapter excerpts and technical vocabulary against the locked terms.\n"
            f"Locked STEM Terms: [{terms_list}]\n\n"
            "Return ONLY a valid JSON object with exact keys:\n"
            "{\n"
            '  "reply": "1-2 encouraging sentences in Devanagari Hindi + locked English terms",\n'
            '  "scoreOutOf5": 0,\n'
            '  "usedTerms": ["term1"],\n'
            '  "missingTerms": ["term2"],\n'
            '  "hindiFeedback": "Actionable Devanagari Hindi feedback for full marks",\n'
            '  "improvedEnglishAnswer": "Crisp academic English model answer grounded in chapter"\n'
            "}\n\n"
            f"Chapter Context:\n{context_blocks}"
        )
        messages = (
            [{"role": "system", "content": system_prompt}]
            + [{"role": turn.role, "content": turn.content} for turn in recent_history]
            + [{"role": "user", "content": request.message}]
        )

        raw_reply = _call_tutor_chat(
            llm_client,
            messages=messages,
            temperature=0.25,
            max_tokens=1100,
            json_mode=True,
        )
        try:
            reply_text, exam_feedback = _parse_exam_coach_payload(raw_reply)
        except Exception as exc:
            repair_messages = messages + [
                {"role": "assistant", "content": raw_reply[:3000]},
                {
                    "role": "user",
                    "content": (
                        f"Your previous JSON failed validation ({str(exc)[:400]}). "
                        "Return ONLY the corrected valid JSON object with keys: "
                        "reply, scoreOutOf5, usedTerms, missingTerms, hindiFeedback, improvedEnglishAnswer."
                    ),
                },
            ]
            repaired_raw = _call_tutor_chat(
                llm_client,
                messages=repair_messages,
                temperature=0.1,
                max_tokens=1100,
                json_mode=True,
            )
            try:
                reply_text, exam_feedback = _parse_exam_coach_payload(repaired_raw)
            except (ValidationError, Exception) as retry_exc:
                raise TutorError(
                    "TUTOR_VALIDATION_FAILED",
                    f"Exam Coach response failed validation after repair: {type(retry_exc).__name__}",
                ) from retry_exc

    latency_ms = round((time.monotonic() - started) * 1000, 2)
    logger.info(
        "tutor_turn_complete",
        extra={
            "event": (
                f"tutor_turn_complete mode={request.mode} "
                f"reading_level={request.readingLevel} "
                f"citations_count={len(citations)} "
                f"low_confidence={retrieval.lowConfidence}"
            ),
            "latency_ms": latency_ms,
        },
    )

    return TutorChatResponse(
        reply=reply_text,
        citations=citations,
        lowConfidence=retrieval.lowConfidence,
        teacherNotice=teacher_notice,
        examCoachFeedback=exam_feedback,
    )
