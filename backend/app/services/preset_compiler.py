"""Preset courseware compilation, <2 MB budget enforcement, and Responsible AI auditing."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.schemas import ChapterBundle, ReadingLevel, SubjectType
from app.services.bundle_store import (
    BundleStoreError,
    ChapterBundleStore,
    sanitize_chapter_id,
)
from app.services.generator import generate_calibrated_module
from app.services.ingestion import IngestedChapter, ingest_pdf
from app.services.rag import TEACHER_NOTICE_BILINGUAL, ChapterRAGStore
from app.services.speech import synthesize_opus_explainer

logger = logging.getLogger("bhashasetu")

OFFLINE_BUDGET_BYTES = 2 * 1024 * 1024  # 2,097,152 bytes
DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")

AUDIT_CHECK_KEYS: tuple[str, ...] = (
    "schemaValid",
    "audioFileExists",
    "chunksFileExists",
    "under2MbBudget",
    "byteMathAccurate",
    "hasDevanagari",
    "hasLockedEnglishTerms",
    "citationsWithinPageBounds",
    "outOfSyllabusTriggersTeacherNotice",
)


class PresetError(Exception):
    """Structured exception raised during preset compilation or validation."""

    def __init__(self, error_code: str, message: str) -> None:
        self.error_code = error_code
        self.message = message
        super().__init__(f"{error_code}: {message}")


class PresetManifestEntry(BaseModel):
    """Single entry in ``evaluation/presets_manifest.json``."""

    presetId: str
    pdfPath: str
    title: str
    subject: SubjectType
    readingLevel: ReadingLevel

    @field_validator("presetId")
    @classmethod
    def validate_preset_id(cls, value: str) -> str:
        try:
            return sanitize_chapter_id(value)
        except BundleStoreError as exc:
            raise ValueError(exc.message) from exc


class BundleMetricRecord(BaseModel):
    """Telemetry record measuring offline bundle footprint and glossary size."""

    chapterId: str
    title: str
    subject: SubjectType
    readingLevel: ReadingLevel
    jsonBytes: int
    audioBytes: int
    totalBundleBytes: int
    budgetBytes: int = OFFLINE_BUDGET_BYTES
    withinBudget: bool
    budgetUtilizationPct: float
    parserUsed: str
    chunkCount: int
    glossaryTermCount: int
    compiledAtUtc: str


class PresetAuditReport(BaseModel):
    """9-point automated Responsible AI, grounding, and budget audit report."""

    chapterId: str
    passed: bool
    checks: dict[str, bool]
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


def rebind_chapter_id(
    ingested: IngestedChapter, new_chapter_id: str
) -> IngestedChapter:
    """Rebind chapter and chunk IDs cleanly to isolate multiple reading levels of one PDF."""
    safe_id = sanitize_chapter_id(new_chapter_id)
    updated_chunks = [
        chunk.model_copy(
            update={
                "chapterId": safe_id,
                "chunkId": f"{safe_id}_c{idx:03d}",
            }
        )
        for idx, chunk in enumerate(ingested.chunks)
    ]
    return ingested.model_copy(
        update={
            "chapterId": safe_id,
            "chunks": updated_chunks,
        }
    )


def compute_exact_bundle_bytes(
    bundle: ChapterBundle, audio_size_bytes: int
) -> tuple[ChapterBundle, int, int]:
    """Iteratively compute exact UTF-8 JSON bytes + Opus audio bytes."""
    current = bundle
    json_bytes = len(current.model_dump_json().encode("utf-8"))
    for _ in range(4):
        json_bytes = len(current.model_dump_json().encode("utf-8"))
        exact_total = json_bytes + audio_size_bytes
        if current.totalBundleBytes == exact_total:
            return current, json_bytes, exact_total
        current = current.model_copy(update={"totalBundleBytes": exact_total})

    json_bytes = len(current.model_dump_json().encode("utf-8"))
    return current, json_bytes, current.totalBundleBytes


def compile_single_preset(
    pdf_bytes: bytes,
    filename: str,
    preset_id: str,
    title: str,
    subject: SubjectType,
    reading_level: ReadingLevel,
    rag_store: ChapterRAGStore,
    bundle_store: ChapterBundleStore,
    prefer_doc_ai: bool = True,
    doc_ai_client: Any = None,
    llm_client: Any = None,
    speech_client: Any = None,
    budget_bytes: int = OFFLINE_BUDGET_BYTES,
) -> tuple[ChapterBundle, BundleMetricRecord]:
    """Compile a PDF into an isolated, <2 MB verified offline preset bundle."""
    safe_id = sanitize_chapter_id(preset_id)

    ingested = ingest_pdf(
        pdf_bytes=pdf_bytes,
        filename=filename,
        title=title,
        prefer_doc_ai=prefer_doc_ai,
        doc_ai_client=doc_ai_client,
    )
    rebound = rebind_chapter_id(ingested, safe_id)

    # Index in memory first; persist .chunks.json only after passing the <2 MB gate
    chunk_count = rag_store.index_chapter(rebound, persist_chunks=False)
    generated = generate_calibrated_module(
        rebound,
        subject=subject,
        reading_level=reading_level,
        client=llm_client,
    )
    audio_bytes, audio_meta = synthesize_opus_explainer(
        generated.audioScript,
        chapter_id=safe_id,
        client=speech_client,
    )

    raw_bundle = ChapterBundle(
        chapterId=safe_id,
        title=title or generated.title,
        subject=subject,
        readingLevel=reading_level,
        lockedGlossary=generated.lockedGlossary,
        summaryBlocks=generated.summaryBlocks,
        workedExamples=generated.workedExamples,
        quiz=generated.quiz,
        literalComparison=generated.literalComparison,
        audioMeta=audio_meta,
        totalBundleBytes=1,
    )
    final_bundle, json_bytes, total_bytes = compute_exact_bundle_bytes(
        raw_bundle, audio_meta.sizeBytes
    )

    if total_bytes >= budget_bytes:
        raise PresetError(
            "BUNDLE_BUDGET_EXCEEDED",
            f"Preset '{safe_id}' is {total_bytes} bytes (>= {budget_bytes} byte limit)",
        )

    rag_store.chunk_store_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = rag_store.chunk_store_dir / f"{safe_id}.chunks.json"
    chunks_path.write_text(rebound.model_dump_json(indent=2), encoding="utf-8")

    bundle_store.save_audio(safe_id, audio_bytes)
    bundle_store.save_bundle(final_bundle)

    metric = BundleMetricRecord(
        chapterId=safe_id,
        title=final_bundle.title,
        subject=subject,
        readingLevel=reading_level,
        jsonBytes=json_bytes,
        audioBytes=audio_meta.sizeBytes,
        totalBundleBytes=total_bytes,
        budgetBytes=budget_bytes,
        withinBudget=total_bytes < budget_bytes,
        budgetUtilizationPct=round((total_bytes / budget_bytes) * 100, 2),
        parserUsed=rebound.parserUsed,
        chunkCount=chunk_count,
        glossaryTermCount=len(final_bundle.lockedGlossary),
        compiledAtUtc=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    )

    logger.info(
        "preset_compiled",
        extra={
            "event": (
                f"preset_compiled subject={subject} reading_level={reading_level} "
                f"total_bytes={total_bytes} chunks={chunk_count}"
            )
        },
    )
    return final_bundle, metric


def audit_compiled_preset(
    chapter_id: str,
    bundle_store: ChapterBundleStore,
    rag_store: ChapterRAGStore,
    budget_bytes: int = OFFLINE_BUDGET_BYTES,
) -> PresetAuditReport:
    """Run all 9 offline Responsible AI, grounding, and budget checks on a preset."""
    checks: dict[str, bool] = {key: False for key in AUDIT_CHECK_KEYS}
    warnings: list[str] = []
    errors: list[str] = []

    bundle: ChapterBundle | None = None
    try:
        bundle = bundle_store.get_bundle(chapter_id)
        if bundle is not None:
            checks["schemaValid"] = True
        else:
            errors.append(f"Bundle JSON for '{chapter_id}' is missing or invalid.")
    except Exception as exc:
        errors.append(f"Bundle schema validation failed: {type(exc).__name__}")

    audio_bytes: bytes | None = None
    try:
        loaded_audio = bundle_store.load_audio(chapter_id)
        if loaded_audio and (
            bundle is None or len(loaded_audio) == bundle.audioMeta.sizeBytes
        ):
            audio_bytes = loaded_audio
            checks["audioFileExists"] = True
        elif loaded_audio:
            audio_bytes = loaded_audio
            errors.append(
                f"Audio byte length ({len(loaded_audio)}) does not match "
                f"audioMeta.sizeBytes ({bundle.audioMeta.sizeBytes})."
            )
    except Exception:
        errors.append(f"Opus audio file for '{chapter_id}' is missing or unreadable.")

    chunks = []
    if rag_store.has_chapter(chapter_id):
        try:
            chunks = rag_store.get_chapter_chunks(chapter_id)
            if len(chunks) > 0:
                checks["chunksFileExists"] = True
            else:
                errors.append(f"Persisted chunks for '{chapter_id}' are empty.")
        except Exception as exc:
            errors.append(f"Failed loading chunks: {type(exc).__name__}")
    else:
        errors.append(f"Chunks file for '{chapter_id}' is missing from RAG store.")

    if bundle is not None:
        checks["under2MbBudget"] = bundle.totalBundleBytes < budget_bytes
        if not checks["under2MbBudget"]:
            errors.append(
                f"Bundle size {bundle.totalBundleBytes} bytes exceeds budget {budget_bytes}."
            )

        if audio_bytes is not None:
            json_bytes = len(bundle.model_dump_json().encode("utf-8"))
            computed = json_bytes + len(audio_bytes)
            checks["byteMathAccurate"] = abs(computed - bundle.totalBundleBytes) <= 16
            if not checks["byteMathAccurate"]:
                errors.append(
                    f"Byte math mismatch: computed {computed} != reported {bundle.totalBundleBytes}."
                )
        else:
            errors.append("Cannot verify byte math without valid audio file.")

        if bundle.summaryBlocks and all(
            DEVANAGARI_RE.search(block.codeMixedBody)
            for block in bundle.summaryBlocks
        ):
            checks["hasDevanagari"] = True
        else:
            errors.append("One or more summaryBlocks lack Devanagari Hindi script.")

        combined_summary = " ".join(
            block.codeMixedBody for block in bundle.summaryBlocks
        ).lower()
        matched_terms = [
            item.term
            for item in bundle.lockedGlossary
            if item.term.lower() in combined_summary
        ]
        if len(matched_terms) >= 2:
            checks["hasLockedEnglishTerms"] = True
        else:
            errors.append(
                "Fewer than 2 locked English glossary terms found verbatim in summaryBlocks."
            )

        if chunks:
            max_page = max(c.pageEnd for c in chunks)
            bad_citations: list[str] = []
            for idx, sb in enumerate(bundle.summaryBlocks):
                if sb.sourceCitation.page < 1 or sb.sourceCitation.page > max_page:
                    bad_citations.append(
                        f"SummaryBlock[{idx}] page {sb.sourceCitation.page} > max {max_page}"
                    )
            for idx, we in enumerate(bundle.workedExamples):
                if we.sourceCitation.page < 1 or we.sourceCitation.page > max_page:
                    bad_citations.append(
                        f"WorkedExample[{idx}] page {we.sourceCitation.page} > max {max_page}"
                    )
            if not bad_citations:
                checks["citationsWithinPageBounds"] = True
            else:
                errors.extend(bad_citations)
        else:
            errors.append("Cannot verify citation page bounds without indexed chunks.")

    if checks["chunksFileExists"]:
        try:
            oos_result = rag_store.retrieve(
                chapter_id,
                "Shakespeare Macbeth sonnet medieval Elizabethan drama",
            )
            if (
                oos_result.lowConfidence is True
                and oos_result.teacherNotice == TEACHER_NOTICE_BILINGUAL
            ):
                checks["outOfSyllabusTriggersTeacherNotice"] = True
            else:
                errors.append(
                    "Out-of-syllabus guardrail failed to set lowConfidence=True and teacherNotice."
                )
        except Exception as exc:
            errors.append(
                f"Out-of-syllabus guardrail check errored: {type(exc).__name__}"
            )

    if bundle is not None and bundle.totalBundleBytes > int(budget_bytes * 0.85):
        warnings.append(
            f"Bundle utilization is high ({round(bundle.totalBundleBytes / budget_bytes * 100, 1)}%)."
        )

    return PresetAuditReport(
        chapterId=chapter_id,
        passed=all(checks.values()),
        checks=checks,
        warnings=warnings,
        errors=errors,
    )
