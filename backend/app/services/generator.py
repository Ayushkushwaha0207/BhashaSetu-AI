"""Two-pass terminology-locked STEM content generator powered by Sarvam 105B."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app.config import get_sarvam_client, get_settings
from app.schemas import (
    GlossaryItem,
    LiteralComparison,
    QuizQuestion,
    ReadingLevel,
    SubjectType,
    SummaryBlock,
    WorkedExample,
)
from app.services.ingestion import DocumentChunk, IngestedChapter

logger = logging.getLogger("bhashasetu")

DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
GENERIC_TERM_STOPWORDS = frozenset(
    {
        "the",
        "is",
        "of",
        "in",
        "a",
        "an",
        "to",
        "and",
        "for",
        "with",
        "from",
        "this",
        "that",
        "chapter",
        "section",
        "example",
        "note",
        "page",
    }
)

# LaTeX commands starting with standard JSON escape initials (\b, \f, \n, \r, \t)
LATEX_COLLISION_PATTERNS: dict[str, re.Pattern[str]] = {
    "b": re.compile(
        r"^(?:beta|binom|bar|big|Big|bigg|Bigg|bmatrix|boldsymbol|bullet|bot|begin|bf)\b"
    ),
    "f": re.compile(r"^(?:frac|forall|flat|fbox)\b"),
    "n": re.compile(r"^(?:nu|nabla|neq|napprox|neg|notin|natural|norm|ni|not)\b"),
    "r": re.compile(
        r"^(?:right(?:arrow|harpoondown|harpoonup)?|Rightarrow|rho|rceil|rfloor|rangle|rm)\b"
    ),
    "t": re.compile(
        r"^(?:theta|Theta|tau|times|text(?:bf|it|tt|rm)?|triangle|to|top|tan|tanh|tilde|therefore)\b"
    ),
}

READING_LEVEL_PROFILES: dict[ReadingLevel, str] = {
    "beginner": (
        "BEGINNER LEVEL: Write short, clear Devanagari Hindi sentences with zero cognitive overload. "
        "Start every concept with an intuitive everyday Indian analogy (e.g., railway ticket queue, "
        "stacked steel tiffin boxes, cricket ball momentum, village water tank flow) BEFORE showing any formula. "
        "Provide gentle step-by-step scaffolding in worked examples."
    ),
    "intermediate": (
        "INTERMEDIATE LEVEL: Use balanced conceptual Devanagari Hindi paired with textbook precision "
        "for 1st/2nd-year undergraduate STEM students. Explain the intuition alongside formulas, "
        "derivations, and standard exam definitions."
    ),
    "exam_ready": (
        "EXAM_READY LEVEL: Use crisp, high-yield university revision style in Devanagari Hindi. "
        "Emphasize derivations, boundary/edge cases, time-space complexity or dimensional unit traps, "
        "and concise English phrasing cues examiners reward."
    ),
}


class GenerationError(Exception):
    """Structured exception raised during LLM content generation."""

    def __init__(self, error_code: str, message: str) -> None:
        self.error_code = error_code
        self.message = message
        super().__init__(f"{error_code}: {message}")


class GeneratedStudyContent(BaseModel):
    """Phase 4 study bundle payload ready for Phase 5 TTS audio attachment."""

    chapterId: str
    title: str
    subject: SubjectType
    readingLevel: ReadingLevel
    lockedGlossary: list[GlossaryItem]
    summaryBlocks: list[SummaryBlock]
    workedExamples: list[WorkedExample]
    quiz: list[QuizQuestion]
    literalComparison: LiteralComparison
    audioScript: str
    qualityWarnings: list[str] = Field(default_factory=list)


def _strip_outer_code_fences(raw_text: str) -> str:
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return stripped


def _extract_balanced_json_slice(text: str) -> str:
    start_idx = -1
    open_ch = ""
    close_ch = ""
    for idx, ch in enumerate(text):
        if ch in "{[":
            start_idx = idx
            open_ch = ch
            close_ch = "}" if ch == "{" else "]"
            break
    if start_idx == -1:
        return text

    depth = 0
    in_string = False
    escaped = False
    for idx in range(start_idx, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start_idx : idx + 1]

    return text[start_idx:]


def _repair_json_escapes_and_commas(text: str) -> str:
    """Repair unescaped LaTeX backslashes inside JSON strings and trailing commas."""
    out: list[str] = []
    n = len(text)
    idx = 0
    in_string = False

    while idx < n:
        ch = text[idx]
        if not in_string:
            if ch == '"':
                in_string = True
                out.append(ch)
                idx += 1
                continue
            if ch == ",":
                look = idx + 1
                while look < n and text[look] in " \t\r\n":
                    look += 1
                if look < n and text[look] in "}]":
                    # Drop trailing comma before closing brace/bracket
                    idx += 1
                    continue
            out.append(ch)
            idx += 1
            continue

        # Inside JSON string literal
        if ch == '"':
            in_string = False
            out.append(ch)
            idx += 1
            continue

        if ch != "\\":
            out.append(ch)
            idx += 1
            continue

        # Backslash inside string
        if idx + 1 >= n:
            out.append("\\\\")
            idx += 1
            continue

        nxt = text[idx + 1]
        if nxt in ('\\', '"', "/"):
            out.append("\\" + nxt)
            idx += 2
            continue

        if nxt == "u" and idx + 6 <= n and re.fullmatch(
            r"[0-9a-fA-F]{4}", text[idx + 2 : idx + 6]
        ):
            out.append(text[idx : idx + 6])
            idx += 6
            continue

        if nxt in LATEX_COLLISION_PATTERNS:
            tail = text[idx + 1 : idx + 24]
            if LATEX_COLLISION_PATTERNS[nxt].match(tail):
                out.append("\\\\" + nxt)
                idx += 2
            else:
                out.append("\\" + nxt)
                idx += 2
            continue

        # Any other backslash escape (\alpha, \lambda, \sum, \{, etc.) is invalid JSON
        out.append("\\\\" + nxt)
        idx += 2

    return "".join(out)


def parse_llm_json(raw_text: str) -> dict[str, Any] | list[Any]:
    """Parse LLM JSON while neutralizing Markdown fences, trailing commas, and LaTeX traps."""
    if not raw_text or not raw_text.strip():
        raise GenerationError("INVALID_LLM_JSON", "LLM returned an empty response.")

    stripped = _strip_outer_code_fences(raw_text)
    candidate = _extract_balanced_json_slice(stripped)
    repaired = _repair_json_escapes_and_commas(candidate)

    try:
        parsed = json.loads(repaired)
    except json.JSONDecodeError as exc:
        raise GenerationError(
            "INVALID_LLM_JSON", f"Failed to parse LLM JSON: {exc.msg}"
        ) from exc

    if not isinstance(parsed, (dict, list)):
        raise GenerationError(
            "INVALID_LLM_JSON", "Parsed JSON root must be an object or array."
        )
    return parsed


def sanitize_audio_script(script: str, max_chars: int = 2300) -> str:
    """Convert raw LaTeX/code tokens into clean spoken text capped cleanly at ``max_chars``."""
    text = script.strip()
    if not text:
        return ""

    # Remove code fences and inline math delimiters
    text = re.sub(r"```[A-Za-z0-9_+-]*\n?", " ", text)
    text = text.replace("```", " ").replace("`", "")
    text = text.replace("$$", " ").replace("$", " ")
    text = text.replace("\\[", " ").replace("\\]", " ")
    text = text.replace("\\(", " ").replace("\\)", " ")

    # Convert common LaTeX constructs into natural spoken phrases
    for _ in range(3):
        updated = re.sub(
            r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}",
            r" \1 divided by \2 ",
            text,
        )
        if updated == text:
            break
        text = updated

    text = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r" square root of \1 ", text)
    text = text.replace("\\times", " times ").replace("×", " times ")
    text = text.replace("\\leq", " less than or equal to ").replace("<=", " less than or equal to ")
    text = text.replace("\\geq", " greater than or equal to ").replace(">=", " greater than or equal to ")
    text = text.replace("\\rightarrow", " gives ").replace("->", " gives ")
    text = re.sub(r"\^\{?2\}?", " squared ", text)
    text = re.sub(r"\^\{?3\}?", " cubed ", text)
    text = re.sub(
        r"(?<=[A-Za-z0-9\)\]])\s*=\s*(?=[A-Za-z0-9\(\[])",
        " बराबर ",
        text,
    )

    # Remove remaining LaTeX backslash commands while keeping symbol word (e.g. \theta -> theta)
    text = re.sub(r"\\left\s*([\(\[\|])", r"\1", text)
    text = re.sub(r"\\right\s*([\)\]\|])", r"\1", text)
    text = re.sub(r"\\([A-Za-z]+)", r" \1 ", text)
    text = text.replace("\\", "").replace("{", " ").replace("}", " ")
    text = re.sub(r"\s+", " ", text).strip()

    if len(text) <= max_chars:
        return text

    window = text[:max_chars]
    # Prefer cutting at sentence boundaries (Devanagari danda or standard punctuation)
    boundary_matches = list(re.finditer(r"[।?!]|\.(?=\s|$)", window))
    if boundary_matches:
        best_end = boundary_matches[-1].end()
        if best_end >= max(1, int(max_chars * 0.35)):
            return window[:best_end].strip()

    if " " in window:
        return window.rsplit(" ", 1)[0].strip()
    return window.strip()


def pack_chunks_for_prompt(
    chunks: list[DocumentChunk], max_chars: int = 24000
) -> str:
    """Format chunks with explicit section/page tags, sampling evenly across oversized chapters."""
    if not chunks:
        return ""

    formatted = [
        f"[CHUNK {chunk.chunkId} | SECTION: {chunk.section} | PAGE: {chunk.page}]\n{chunk.text}"
        for chunk in chunks
    ]
    joined = "\n\n".join(formatted)
    if len(joined) <= max_chars:
        return joined

    total = len(formatted)
    if total == 1:
        return formatted[0][:max_chars]

    avg_len = max(1.0, sum(len(item) for item in formatted) / total)
    target_count = max(2, min(total, int(max_chars / (avg_len + 2))))
    candidate_indices = sorted(
        {round(i * (total - 1) / (target_count - 1)) for i in range(target_count)}
    )

    # Always preserve first, middle, and last coverage within budget
    if 0 not in candidate_indices:
        candidate_indices.insert(0, 0)
    if (total - 1) not in candidate_indices:
        candidate_indices.append(total - 1)

    selected: list[str] = []
    used_chars = 0

    # Reserve the last chunk if needed so end-of-chapter representation is preserved
    first_item = formatted[0]
    last_item = formatted[-1]
    middle_indices = [idx for idx in candidate_indices if idx not in (0, total - 1)]

    if len(first_item) <= max_chars:
        selected.append(first_item)
        used_chars = len(first_item)

    reserved_tail = len(last_item) + 2 if len(last_item) + 2 < max_chars else 0
    for idx in middle_indices:
        piece = formatted[idx]
        added = len(piece) + (2 if selected else 0)
        if used_chars + added + reserved_tail <= max_chars:
            selected.append(piece)
            used_chars += added

    if reserved_tail and used_chars + reserved_tail <= max_chars:
        selected.append(last_item)

    if not selected:
        return first_item[:max_chars]
    return "\n\n".join(selected)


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


def _call_sarvam_chat(
    client: Any,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
) -> str:
    """Invoke ``sarvam-105b`` defensively with kwarg compatibility and backoff retries."""
    settings = get_settings()
    base_kwargs: dict[str, Any] = {
        "model": settings.LLM_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": None,
        "response_format": {"type": "json_object"},
    }
    optional_keys = ("reasoning_effort", "response_format")

    last_exc: Exception | None = None
    for attempt in range(3):
        kwargs = dict(base_kwargs)
        try:
            while True:
                try:
                    response = client.chat.completions(**kwargs)
                    break
                except TypeError as type_err:
                    msg = str(type_err)
                    removed = False
                    for opt in optional_keys:
                        if opt in kwargs and opt in msg:
                            del kwargs[opt]
                            del base_kwargs[opt]
                            removed = True
                            break
                    if not removed:
                        match = re.search(
                            r"unexpected keyword argument ['\"]([^'\"]+)['\"]", msg
                        )
                        if match and match.group(1) in kwargs:
                            bad_key = match.group(1)
                            del kwargs[bad_key]
                            base_kwargs.pop(bad_key, None)
                            removed = True
                    if not removed:
                        raise

            choices = getattr(response, "choices", None) or []
            if not choices:
                raise GenerationError(
                    "EMPTY_LLM_RESPONSE", "Sarvam 105B returned zero choices."
                )
            message = getattr(choices[0], "message", None)
            content = (getattr(message, "content", None) or "").strip()
            if not content:
                raise GenerationError(
                    "EMPTY_LLM_RESPONSE", "Sarvam 105B returned empty message content."
                )
            return content

        except GenerationError:
            raise
        except Exception as exc:
            last_exc = exc
            status = _extract_status_code(exc)
            if status in (401, 403) or type(exc).__name__ in (
                "UnauthorizedError",
                "ForbiddenError",
            ):
                raise GenerationError(
                    "AUTH_ERROR",
                    f"Sarvam AI authentication failed ({status or type(exc).__name__}).",
                ) from exc

            if attempt < 2 and _is_transient_error(exc):
                time.sleep(float(2**attempt))
                continue

            raise GenerationError(
                "LLM_API_ERROR",
                f"Sarvam 105B call failed: {type(exc).__name__}",
            ) from exc

    raise GenerationError(
        "LLM_API_ERROR",
        f"Sarvam 105B call exhausted retries: {type(last_exc).__name__}",
    )


def _normalize_glossary_items(
    parsed: dict[str, Any] | list[Any],
    page_count: int,
    max_terms: int,
) -> list[GlossaryItem]:
    raw_items = parsed.get("glossary", []) if isinstance(parsed, dict) else parsed
    if not isinstance(raw_items, list):
        raise GenerationError(
            "INVALID_GLOSSARY_SCHEMA", "Glossary payload must contain a list."
        )

    seen_lower: set[str] = set()
    glossary: list[GlossaryItem] = []

    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        raw_term = str(entry.get("term", "")).strip()
        if not raw_term or not LATIN_LETTER_RE.search(raw_term):
            continue
        if raw_term.lower() in GENERIC_TERM_STOPWORDS:
            continue

        term = raw_term[:64].strip()
        if len(term) == 0:
            continue
        term_key = term.lower()
        if term_key in seen_lower:
            continue
        seen_lower.add(term_key)

        raw_cue = str(entry.get("hindiCue", "")).strip()
        hindi_cue = raw_cue if raw_cue else f"{term} से संबंधित मुख्य शब्द"

        try:
            raw_page = int(entry.get("page", 1))
        except (TypeError, ValueError):
            raw_page = 1
        clamped_page = max(1, min(page_count, raw_page))

        glossary.append(
            GlossaryItem.model_validate(
                {"term": term, "hindiCue": hindi_cue, "page": clamped_page}
            )
        )
        if len(glossary) >= max_terms:
            break

    return glossary


def extract_locked_glossary(
    ingested: IngestedChapter,
    subject: SubjectType,
    client: Any = None,
    max_terms: int = 30,
) -> list[GlossaryItem]:
    """Pass 1: Extract 15-30 Latin-locked English STEM terms with Hindi cues."""
    started = time.monotonic()
    llm_client = client if client is not None else get_sarvam_client()
    context_text = pack_chunks_for_prompt(ingested.chunks, max_chars=24000)

    system_prompt = (
        f"You are an expert Indian undergraduate {subject} curriculum designer. "
        "Extract 15 to 30 essential English STEM technical terms from the chapter text that "
        "first-generation students MUST retain in Latin English for university exams "
        "(e.g., recursion, call stack, base case, time complexity, torque, momentum, impedance).\n"
        "Return ONLY a valid JSON object with exact schema:\n"
        '{"glossary": [{"term": "English STEM Term", "hindiCue": "Devanagari Hindi cue", "page": 1}]}\n'
        "Rules:\n"
        "- `term` MUST be Latin English (<= 64 chars), concise, and non-generic.\n"
        "- `hindiCue` MUST be in Devanagari Hindi (\\u0900-\\u097f).\n"
        f"- `page` MUST be an integer between 1 and {ingested.pageCount}."
    )
    user_prompt = (
        f"Chapter Title: {ingested.title}\n"
        f"Subject: {subject}\n"
        f"Total Pages: {ingested.pageCount}\n\n"
        f"Chapter Excerpts:\n{context_text}"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    retry_count = 0
    raw_reply = _call_sarvam_chat(
        llm_client, messages=messages, temperature=0.2, max_tokens=1500
    )

    try:
        parsed = parse_llm_json(raw_reply)
        glossary = _normalize_glossary_items(
            parsed, page_count=ingested.pageCount, max_terms=max_terms
        )
        if not glossary:
            raise GenerationError(
                "EMPTY_GLOSSARY", "Glossary extraction yielded zero valid Latin terms."
            )
    except (GenerationError, ValidationError) as exc:
        retry_count = 1
        repair_messages = messages + [
            {"role": "assistant", "content": raw_reply[:3000]},
            {
                "role": "user",
                "content": (
                    f"Repair error ({str(exc)[:400]}). Return ONLY valid JSON matching "
                    '{"glossary": [{"term": "...", "hindiCue": "...", "page": 1}]}.'
                ),
            },
        ]
        repaired_reply = _call_sarvam_chat(
            llm_client, messages=repair_messages, temperature=0.1, max_tokens=1500
        )
        parsed = parse_llm_json(repaired_reply)
        glossary = _normalize_glossary_items(
            parsed, page_count=ingested.pageCount, max_terms=max_terms
        )
        if not glossary:
            raise GenerationError(
                "GENERATION_VALIDATION_FAILED",
                "Pass 1 glossary extraction produced no valid terms after repair.",
            ) from exc

    latency_ms = round((time.monotonic() - started) * 1000, 2)
    logger.info(
        "generator_pass1_complete",
        extra={
            "event": (
                f"generator_pass1_complete glossary_count={len(glossary)} "
                f"retry_count={retry_count}"
            ),
            "latency_ms": latency_ms,
        },
    )
    return glossary


def audit_and_ground_output(
    raw_payload: dict[str, Any],
    ingested: IngestedChapter,
    subject: SubjectType,
    reading_level: ReadingLevel,
    glossary: list[GlossaryItem],
) -> GeneratedStudyContent:
    """Validate Pass 2 JSON, audit chunk citations, sanitize audioScript, and record warnings."""
    warnings: list[str] = []

    valid_pages: set[int] = set()
    valid_sections: set[str] = set()
    for chunk in ingested.chunks:
        valid_sections.add(chunk.section.strip().lower())
        for p in range(chunk.page, chunk.pageEnd + 1):
            valid_pages.add(p)

    # 1. Summary blocks + citation grounding
    raw_summaries = raw_payload.get("summaryBlocks")
    if not isinstance(raw_summaries, list) or not raw_summaries:
        raise GenerationError(
            "INVALID_STUDY_SCHEMA", "summaryBlocks must be a non-empty list."
        )

    audited_summaries: list[SummaryBlock] = []
    for idx, raw_block in enumerate(raw_summaries):
        block = SummaryBlock.model_validate(raw_block)
        orig_page = block.sourceCitation.page
        sec_norm = block.sourceCitation.section.strip().lower()
        page_clamped = orig_page < 1 or orig_page > ingested.pageCount
        new_page = max(1, min(ingested.pageCount, orig_page))

        page_ungrounded = page_clamped or (orig_page not in valid_pages)
        section_ungrounded = sec_norm not in valid_sections and not any(
            sec_norm in s or s in sec_norm for s in valid_sections
        )

        low_conf = block.lowConfidence
        if page_clamped:
            warnings.append(
                f"SummaryBlock[{idx}] citation page {orig_page} clamped to {new_page}."
            )
            low_conf = True
        elif page_ungrounded or section_ungrounded:
            warnings.append(
                f"SummaryBlock[{idx}] citation ({block.sourceCitation.section}, p.{orig_page}) "
                "could not be strictly matched to ingested chunks."
            )
            low_conf = True

        block = block.model_copy(
            update={
                "sourceCitation": block.sourceCitation.model_copy(
                    update={"page": new_page}
                ),
                "lowConfidence": low_conf,
            }
        )
        audited_summaries.append(block)

    # 2. Worked examples + citation page clamping
    raw_examples = raw_payload.get("workedExamples")
    if not isinstance(raw_examples, list) or not raw_examples:
        raise GenerationError(
            "INVALID_STUDY_SCHEMA", "workedExamples must be a non-empty list."
        )

    audited_examples: list[WorkedExample] = []
    for idx, raw_ex in enumerate(raw_examples):
        example = WorkedExample.model_validate(raw_ex)
        orig_page = example.sourceCitation.page
        if orig_page < 1 or orig_page > ingested.pageCount:
            new_page = max(1, min(ingested.pageCount, orig_page))
            warnings.append(
                f"WorkedExample[{idx}] citation page {orig_page} clamped to {new_page}."
            )
            example = example.model_copy(
                update={
                    "sourceCitation": example.sourceCitation.model_copy(
                        update={"page": new_page}
                    )
                }
            )
        audited_examples.append(example)

    # 3. Quiz validation (QuizQuestion validator enforces 0 <= correctIndex < len(options))
    raw_quiz = raw_payload.get("quiz")
    if not isinstance(raw_quiz, list) or not raw_quiz:
        raise GenerationError(
            "INVALID_STUDY_SCHEMA", "quiz must be a non-empty list."
        )
    audited_quiz = [QuizQuestion.model_validate(q) for q in raw_quiz]

    # 4. Literal comparison
    literal_comparison = LiteralComparison.model_validate(
        raw_payload.get("literalComparison")
    )

    # 5. Audio script sanitization
    raw_audio = str(raw_payload.get("audioScript") or "").strip()
    if not raw_audio:
        raise GenerationError(
            "INVALID_STUDY_SCHEMA", "audioScript must be a non-empty string."
        )
    audio_script = sanitize_audio_script(raw_audio, max_chars=2300)
    if len(raw_audio) > 2300:
        warnings.append(
            f"audioScript exceeded 2300 chars ({len(raw_audio)}) and was trimmed cleanly."
        )

    # 6. Script & locked terminology audit (non-fatal warnings)
    combined_summary_text = " ".join(b.codeMixedBody for b in audited_summaries)
    if not DEVANAGARI_RE.search(combined_summary_text):
        warnings.append("summaryBlocks lacked Devanagari Hindi script.")
    if not DEVANAGARI_RE.search(audio_script):
        warnings.append("audioScript lacked Devanagari Hindi script.")

    if glossary:
        summary_lower = combined_summary_text.lower()
        if not any(item.term.lower() in summary_lower for item in glossary):
            warnings.append(
                "No locked English glossary terms were detected verbatim in summaryBlocks."
            )

    return GeneratedStudyContent(
        chapterId=ingested.chapterId,
        title=ingested.title,
        subject=subject,
        readingLevel=reading_level,
        lockedGlossary=glossary,
        summaryBlocks=audited_summaries,
        workedExamples=audited_examples,
        quiz=audited_quiz,
        literalComparison=literal_comparison,
        audioScript=audio_script,
        qualityWarnings=warnings,
    )


def generate_calibrated_module(
    ingested: IngestedChapter,
    subject: SubjectType,
    reading_level: ReadingLevel,
    glossary: list[GlossaryItem] | None = None,
    client: Any = None,
) -> GeneratedStudyContent:
    """Pass 2: Generate a reading-level calibrated, terminology-locked bilingual study module."""
    started = time.monotonic()
    settings = get_settings()
    llm_client = client if client is not None else get_sarvam_client()

    locked_glossary = (
        glossary
        if glossary is not None
        else extract_locked_glossary(ingested, subject, client=llm_client)
    )
    locked_terms_csv = ", ".join(item.term for item in locked_glossary)
    context_text = pack_chunks_for_prompt(ingested.chunks, max_chars=24000)
    level_profile = READING_LEVEL_PROFILES[reading_level]

    system_prompt = (
        f"You are BhashaSetu AI, an expert bilingual Indian undergraduate {subject} tutor.\n"
        f"{level_profile}\n\n"
        "STRICT PEDAGOGICAL & GROUNDING RULES:\n"
        "1. Write ALL conversational explanations strictly in Devanagari Hindi (\\u0900-\\u097f). "
        "NEVER write Romanised Hinglish (for example, NEVER write 'Jab koi function khud ko call karta hai'; "
        "ALWAYS write 'जब कोई function खुद को call करता है').\n"
        f"2. LOCK every English STEM term from this list verbatim in Latin script inside Devanagari sentences: [{locked_terms_csv}].\n"
        "3. Ground EVERY summaryBlock and workedExample strictly in the provided [CHUNK ... | SECTION: ... | PAGE: ...] context. "
        "Cite ONLY valid section names and page numbers from those chunks.\n"
        "4. Preserve math equations in KaTeX ($...$ / $$...$$) and code snippets in fenced Markdown blocks inside summaryBlocks and workedExamples.\n"
        "5. Output ONLY a single valid JSON object with exact keys:\n"
        "   - summaryBlocks: 3 to 5 items with {heading, codeMixedBody, sourceCitation: {section, page}, lowConfidence: false}\n"
        "   - workedExamples: 2 to 3 items with {problem, steps: [string], finalAnswer, sourceCitation: {section, page}}\n"
        "   - quiz: 6 to 9 Bloom MCQs spanning Remember, Understand, Apply with {question, bloomLevel, options: [4 strings], correctIndex: 0..3, explanationHindi}\n"
        "   - literalComparison: {englishOriginal, literalHindiBad, bhashaSetuCodeMixed}\n"
        "   - audioScript: warm 2-minute spoken Hindi+English teacher micro-lesson (<= 2100 chars) spelling out math in words with ZERO LaTeX backslashes or code fences."
    )
    user_prompt = (
        f"Chapter ID: {ingested.chapterId}\n"
        f"Chapter Title: {ingested.title}\n"
        f"Subject: {subject}\n"
        f"Reading Level: {reading_level}\n"
        f"Total Pages: {ingested.pageCount}\n\n"
        f"Source Chunks:\n{context_text}"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    max_tokens = min(settings.LLM_MAX_TOKENS, 3800)

    retry_count = 0
    raw_reply = _call_sarvam_chat(
        llm_client,
        messages=messages,
        temperature=0.35,
        max_tokens=max_tokens,
    )

    try:
        parsed = parse_llm_json(raw_reply)
        if not isinstance(parsed, dict):
            raise GenerationError(
                "INVALID_STUDY_SCHEMA", "Top-level Pass 2 JSON must be an object."
            )
        content = audit_and_ground_output(
            parsed,
            ingested=ingested,
            subject=subject,
            reading_level=reading_level,
            glossary=locked_glossary,
        )
    except (GenerationError, ValidationError, TypeError, KeyError) as exc:
        retry_count = 1
        repair_messages = messages + [
            {"role": "assistant", "content": raw_reply[:4000]},
            {
                "role": "user",
                "content": (
                    f"Your previous JSON failed validation: {str(exc)[:600]}\n"
                    "Return ONLY the corrected valid JSON object matching all required keys and types."
                ),
            },
        ]
        repaired_reply = _call_sarvam_chat(
            llm_client,
            messages=repair_messages,
            temperature=0.1,
            max_tokens=max_tokens,
        )
        try:
            repaired_parsed = parse_llm_json(repaired_reply)
            if not isinstance(repaired_parsed, dict):
                raise GenerationError(
                    "INVALID_STUDY_SCHEMA", "Top-level Pass 2 JSON must be an object."
                )
            content = audit_and_ground_output(
                repaired_parsed,
                ingested=ingested,
                subject=subject,
                reading_level=reading_level,
                glossary=locked_glossary,
            )
        except (GenerationError, ValidationError, TypeError, KeyError) as retry_exc:
            raise GenerationError(
                "GENERATION_VALIDATION_FAILED",
                f"Pass 2 study module failed validation after repair retry: {type(retry_exc).__name__}",
            ) from retry_exc

    latency_ms = round((time.monotonic() - started) * 1000, 2)
    logger.info(
        "generator_module_complete",
        extra={
            "event": (
                f"generator_module_complete reading_level={reading_level} "
                f"glossary_count={len(content.lockedGlossary)} "
                f"summary_count={len(content.summaryBlocks)} "
                f"worked_example_count={len(content.workedExamples)} "
                f"quiz_count={len(content.quiz)} "
                f"audio_script_chars={len(content.audioScript)} "
                f"retry_count={retry_count}"
            ),
            "latency_ms": latency_ms,
        },
    )
    return content
