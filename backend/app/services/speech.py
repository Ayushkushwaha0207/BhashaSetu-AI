"""Low-bandwidth Opus TTS (Bulbul v4 Flash) and codemixed ASR (Saaras v4) services."""

from __future__ import annotations

import base64
import binascii
import io
import logging
import re
import time
from pathlib import Path
from typing import Any, Literal

from app.config import get_sarvam_client, get_settings
from app.schemas import AudioMeta, TranscribeResponse
from app.services.bundle_store import sanitize_chapter_id
from app.services.generator import sanitize_audio_script

logger = logging.getLogger("bhashasetu")

ALLOWED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".webm", ".ogg", ".opus", ".wav", ".mp3", ".m4a", ".flac"}
)

EXTENSION_MIME_MAP: dict[str, str] = {
    ".webm": "audio/webm",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".flac": "audio/flac",
}


class SpeechError(Exception):
    """Structured exception raised during TTS synthesis or ASR transcription."""

    def __init__(self, error_code: str, message: str) -> None:
        self.error_code = error_code
        self.message = message
        super().__init__(f"{error_code}: {message}")


def sanitize_keyterms(
    terms: list[str] | None,
    max_terms: int = 50,
    max_term_len: int = 64,
) -> list[str]:
    """Normalize, deduplicate, truncate (<=64 chars), and cap (<=50) ASR keyterms."""
    if not terms:
        return []

    seen_lower: set[str] = set()
    cleaned: list[str] = []
    for raw in terms:
        term = str(raw).strip()
        if not term:
            continue
        term = term[:max_term_len].strip()
        if not term:
            continue
        key = term.lower()
        if key in seen_lower:
            continue
        seen_lower.add(key)
        cleaned.append(term)
        if len(cleaned) >= max_terms:
            break
    return cleaned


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


def _strip_unsupported_kwarg(
    kwargs: dict[str, Any], optional_keys: tuple[str, ...], exc: TypeError
) -> bool:
    msg = str(exc)
    for opt in optional_keys:
        if opt in kwargs and opt in msg:
            del kwargs[opt]
            return True
    match = re.search(r"unexpected keyword argument ['\"]([^'\"]+)['\"]", msg)
    if match and match.group(1) in kwargs and match.group(1) in optional_keys:
        del kwargs[match.group(1)]
        return True
    return False


def synthesize_opus_explainer(
    script_text: str,
    chapter_id: str,
    speaker: str | None = None,
    sample_rate: Literal[16000, 24000] | None = None,
    pace: float = 1.0,
    client: Any = None,
) -> tuple[bytes, AudioMeta]:
    """Synthesize low-bandwidth Opus narration via Sarvam Bulbul v4 Flash."""
    safe_id = sanitize_chapter_id(chapter_id)
    clean_script = sanitize_audio_script(script_text, max_chars=2450)
    if not clean_script:
        raise SpeechError(
            "EMPTY_AUDIO_SCRIPT",
            "Audio script is empty after sanitization.",
        )

    settings = get_settings()
    tts_client = client if client is not None else get_sarvam_client()
    eff_sample_rate: Literal[16000, 24000] = (
        sample_rate if sample_rate is not None else settings.TTS_SAMPLE_RATE
    )
    eff_speaker = speaker or settings.TTS_SPEAKER

    base_kwargs: dict[str, Any] = {
        "text": clean_script,
        "language_code": "hi-IN",
        "model": settings.TTS_MODEL,
        "speaker": eff_speaker,
        "pace": pace,
        "speech_sample_rate": eff_sample_rate,
        "output_audio_codec": "opus",
        "enable_preprocessing": True,
    }
    optional_keys = (
        "enable_preprocessing",
        "output_audio_codec",
        "speech_sample_rate",
        "pace",
    )

    started = time.monotonic()
    response: Any = None
    for attempt in range(3):
        kwargs = dict(base_kwargs)
        try:
            while True:
                try:
                    response = tts_client.text_to_speech.convert(**kwargs)
                    break
                except TypeError as type_err:
                    if _strip_unsupported_kwarg(kwargs, optional_keys, type_err):
                        base_kwargs = {
                            k: v for k, v in base_kwargs.items() if k in kwargs
                        }
                        continue
                    raise
            break
        except Exception as exc:
            status = _extract_status_code(exc)
            if status in (401, 403) or type(exc).__name__ in (
                "UnauthorizedError",
                "ForbiddenError",
            ):
                raise SpeechError(
                    "AUTH_ERROR",
                    f"Sarvam TTS authentication failed ({status or type(exc).__name__}).",
                ) from exc
            if attempt < 2 and _is_transient_error(exc):
                time.sleep(float(2**attempt))
                continue
            raise SpeechError(
                "TTS_API_ERROR",
                f"Sarvam TTS conversion failed: {type(exc).__name__}",
            ) from exc

    audios = (
        response.get("audios")
        if isinstance(response, dict)
        else getattr(response, "audios", None)
    )
    if not audios or not audios[0]:
        raise SpeechError(
            "TTS_EMPTY_AUDIO", "Sarvam TTS returned no base64 audio chunks."
        )

    try:
        raw_bytes = base64.b64decode(audios[0], validate=True)
    except (binascii.Error, ValueError) as exc:
        raise SpeechError(
            "TTS_EMPTY_AUDIO", "Sarvam TTS returned invalid base64 audio."
        ) from exc

    if not raw_bytes:
        raise SpeechError(
            "TTS_EMPTY_AUDIO", "Decoded TTS audio payload is empty."
        )

    duration_sec = max(1, round(len(clean_script) / 14))
    audio_meta = AudioMeta(
        codec="opus",
        sampleRate=eff_sample_rate,
        durationSec=duration_sec,
        audioUrl=f"/api/chapters/{safe_id}/audio.opus",
        sizeBytes=len(raw_bytes),
    )

    latency_ms = round((time.monotonic() - started) * 1000, 2)
    logger.info(
        "tts_opus_synthesized",
        extra={
            "event": (
                f"tts_opus_synthesized codec=opus sample_rate={eff_sample_rate} "
                f"size_bytes={len(raw_bytes)} duration_sec={duration_sec}"
            ),
            "latency_ms": latency_ms,
        },
    )
    return raw_bytes, audio_meta


def transcribe_student_doubt(
    audio_bytes: bytes,
    filename: str,
    content_type: str | None = None,
    locked_terms: list[str] | None = None,
    client: Any = None,
) -> TranscribeResponse:
    """Transcribe a code-mixed Hindi/English student voice doubt using Saaras v4."""
    if not audio_bytes:
        raise SpeechError("EMPTY_AUDIO", "Uploaded audio payload is empty.")

    safe_filename = Path(filename or "doubt.webm").name or "doubt.webm"
    ext = Path(safe_filename).suffix.lower()
    ct_lower = (content_type or "").lower()

    if ext:
        if ext not in ALLOWED_AUDIO_EXTENSIONS and not ct_lower.startswith("audio/"):
            raise SpeechError(
                "UNSUPPORTED_AUDIO_FORMAT",
                f"Unsupported audio format '{ext}'.",
            )
    elif not ct_lower.startswith("audio/"):
        raise SpeechError(
            "UNSUPPORTED_AUDIO_FORMAT",
            "Missing supported audio extension or audio/* content type.",
        )

    resolved_mime = EXTENSION_MIME_MAP.get(ext) or (
        content_type if ct_lower.startswith("audio/") else "audio/webm"
    )
    safe_keyterms = sanitize_keyterms(locked_terms, max_terms=50, max_term_len=64)

    settings = get_settings()
    asr_client = client if client is not None else get_sarvam_client()

    optional_keys = ("keyterms", "mode", "language_code")
    disabled_optional: set[str] = set()

    started = time.monotonic()
    response: Any = None
    for attempt in range(3):
        kwargs: dict[str, Any] = {
            "file": (safe_filename, io.BytesIO(audio_bytes), resolved_mime),
            "model": settings.ASR_MODEL,
        }
        if "mode" not in disabled_optional:
            kwargs["mode"] = "codemix"
        if "language_code" not in disabled_optional:
            kwargs["language_code"] = "hi-IN"
        if safe_keyterms and "keyterms" not in disabled_optional:
            kwargs["keyterms"] = safe_keyterms

        try:
            while True:
                try:
                    response = asr_client.speech_to_text.transcribe(**kwargs)
                    break
                except TypeError as type_err:
                    before = set(kwargs.keys())
                    if _strip_unsupported_kwarg(kwargs, optional_keys, type_err):
                        disabled_optional.update(before - set(kwargs.keys()))
                        continue
                    raise
            break
        except Exception as exc:
            status = _extract_status_code(exc)
            if status in (401, 403) or type(exc).__name__ in (
                "UnauthorizedError",
                "ForbiddenError",
            ):
                raise SpeechError(
                    "AUTH_ERROR",
                    f"Sarvam ASR authentication failed ({status or type(exc).__name__}).",
                ) from exc
            if attempt < 2 and _is_transient_error(exc):
                time.sleep(float(2**attempt))
                continue
            raise SpeechError(
                "ASR_API_ERROR",
                f"Sarvam ASR transcription failed: {type(exc).__name__}",
            ) from exc

    transcript = (
        response.get("transcript", "")
        if isinstance(response, dict)
        else (getattr(response, "transcript", "") or "")
    ).strip()
    detected_language = (
        (
            response.get("language_code")
            if isinstance(response, dict)
            else getattr(response, "language_code", None)
        )
        or "hi-IN"
    )

    latency_ms = round((time.monotonic() - started) * 1000, 2)
    logger.info(
        "asr_transcribed",
        extra={
            "event": (
                f"asr_transcribed audio_bytes_len={len(audio_bytes)} "
                f"keyterms_count={len(safe_keyterms)} detected_language={detected_language}"
            ),
            "latency_ms": latency_ms,
        },
    )
    return TranscribeResponse(
        transcript=transcript,
        detectedLanguage=str(detected_language),
    )
