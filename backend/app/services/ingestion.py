"""Layout-aware STEM PDF ingestion and equation/code-safe semantic chunking."""

from __future__ import annotations

import hashlib
import io
import logging
import math
import re
import statistics
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import httpx
import pymupdf as fitz
from pydantic import BaseModel, Field

from app.config import get_sarvam_client, get_settings

logger = logging.getLogger("bhashasetu")

TERMINAL_DOC_AI_STATUSES = frozenset(
    {"completed", "partially_completed", "failed", "rejected"}
)
NOISE_LAYOUT_TAGS = frozenset({"footer", "page-number"})

MONOSPACE_FONT_TOKENS = (
    "courier",
    "consolas",
    "mono",
    "dejavusansmono",
    "menlo",
    "inconsolata",
    "fira",
    "sourcecode",
)

CODE_LINE_PATTERNS = (
    re.compile(r"^\s*(?:def|class|async\s+def)\s+[A-Za-z_]\w*\s*[\(:]"),
    re.compile(r"^\s*(?:int|void|float|double|char|bool)\s+main\s*\("),
    re.compile(r"^\s*#include\s*[<\"].+[>\"]"),
    re.compile(r"^\s*(?:return|import|from)\s+.+"),
    re.compile(r";\s*$"),
    re.compile(r"^\s*\}\s*;?\s*$"),
    re.compile(r"\{\s*$"),
)

HEADING_NUMBER_PATTERN = re.compile(
    r"^(?:(?:Section|Chapter|Unit)\s+)?\d+(?:\.\d+)*\.?\s+[A-Z]"
)
MARKDOWN_HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$")
PAGE_NUMBER_ONLY_PATTERN = re.compile(
    r"^(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?$", re.IGNORECASE
)
HYPHEN_LINEBREAK_PATTERN = re.compile(r"([A-Za-z])-\n([a-z])")

MATH_SYMBOL_PATTERN = re.compile(r"[∑∫θλΔ→≤≥±√∈∀∃≈≠×÷∞∂∇π]")
MATH_EXPRESSION_PATTERN = re.compile(
    r"(?:\$\$|\$[^$\n]+\$|\\\[|\\\(|\b[OΘΩ]\([^)]+\)|[A-Za-z0-9\)]\s*=\s*[A-Za-z0-9\(\$\\-])"
)
FENCED_CODE_STRIP_PATTERN = re.compile(r"```[\s\S]*?```")
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.?!।])\s+")


class IngestionError(Exception):
    """Structured operational error raised during PDF validation or parsing."""

    def __init__(self, error_code: str, message: str) -> None:
        self.error_code = error_code
        self.message = message
        super().__init__(f"{error_code}: {message}")


class ParsedBlock(BaseModel):
    """Single layout-tagged text block extracted from a PDF page."""

    layoutTag: str
    text: str


class ParsedPage(BaseModel):
    """Single PDF page with ordered layout blocks."""

    page: int = Field(..., ge=1)
    blocks: list[ParsedBlock] = Field(default_factory=list)


class DocumentChunk(BaseModel):
    """Equation- and code-safe semantic chunk ready for indexing."""

    chunkId: str
    chapterId: str
    chapterTitle: str
    section: str = Field(..., min_length=1)
    page: int = Field(..., ge=1)
    pageEnd: int = Field(..., ge=1)
    text: str = Field(..., min_length=1)
    charCount: int = Field(..., ge=1)
    hasEquation: bool
    hasCode: bool


class IngestedChapter(BaseModel):
    """Complete ingested chapter output produced by Phase 2 pipeline."""

    chapterId: str
    title: str
    filename: str
    pageCount: int = Field(..., ge=1)
    parserUsed: Literal["sarvam_doc_ai", "pymupdf_fallback"]
    fallbackReason: str | None = None
    chunks: list[DocumentChunk]


def slugify_chapter_id(filename: str, pdf_bytes: bytes) -> str:
    """Build a deterministic URL-safe chapter ID from filename stem and SHA-256 prefix."""
    raw_stem = Path(filename).stem.lower()
    sanitized = re.sub(r"[^a-z0-9]+", "-", raw_stem).strip("-")
    sanitized = sanitized[:32].strip("-") or "chapter"
    digest = hashlib.sha256(pdf_bytes).hexdigest()[:8]
    return f"{sanitized}-{digest}"


def validate_pdf_bytes(pdf_bytes: bytes) -> int:
    """Validate PDF bytes and return total page count, raising ``IngestionError`` on failure."""
    if not pdf_bytes:
        raise IngestionError("EMPTY_PDF", "Uploaded PDF payload is empty.")

    if not pdf_bytes.lstrip().startswith(b"%PDF-"):
        raise IngestionError(
            "INVALID_PDF_HEADER",
            "Uploaded file does not begin with a valid %PDF- header.",
        )

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise IngestionError(
            "CORRUPTED_PDF", f"PDF could not be opened: {type(exc).__name__}"
        ) from exc

    try:
        if doc.needs_pass:
            raise IngestionError(
                "ENCRYPTED_PDF",
                "PDF is password-protected and cannot be parsed.",
            )
        page_count = int(doc.page_count)
        if page_count <= 0:
            raise IngestionError("EMPTY_PDF", "PDF contains zero pages.")
        return page_count
    finally:
        doc.close()


def split_pdf_into_batches(
    pdf_bytes: bytes, max_pages_per_batch: int = 20
) -> list[tuple[int, bytes]]:
    """Split a PDF into contiguous in-memory batches capped at ``max_pages_per_batch`` pages."""
    if max_pages_per_batch < 1:
        raise ValueError("max_pages_per_batch must be >= 1")

    batches: list[tuple[int, bytes]] = []
    with fitz.open(stream=pdf_bytes, filetype="pdf") as src_doc:
        total_pages = src_doc.page_count
        for start_idx in range(0, total_pages, max_pages_per_batch):
            end_idx = min(start_idx + max_pages_per_batch - 1, total_pages - 1)
            with fitz.open() as batch_doc:
                batch_doc.insert_pdf(src_doc, from_page=start_idx, to_page=end_idx)
                batch_bytes = batch_doc.tobytes()
            batches.append((start_idx + 1, batch_bytes))
    return batches


def _call_doc_ai_with_job_id(method: Any, job_id: str) -> Any:
    """Invoke a Sarvam Doc AI job method using keyword ``job_id`` with positional fallback."""
    try:
        return method(job_id=job_id)
    except TypeError:
        return method(job_id)


def _extract_pages_from_doc_ai_results(
    res: Any, batch_start_page: int
) -> list[ParsedPage]:
    """Convert Sarvam Doc AI ``get_results()`` payload into global-paged ``ParsedPage`` items."""
    page_blocks: dict[int, list[ParsedBlock]] = {}
    documents = getattr(res, "documents", None) or []

    for document in documents:
        pages = getattr(document, "pages", None) or []
        for page_idx, page_obj in enumerate(pages, start=1):
            local_page_num = getattr(page_obj, "page_num", None) or page_idx
            global_page = batch_start_page + int(local_page_num) - 1
            raw_blocks = getattr(page_obj, "blocks", None) or []

            ordered_blocks = sorted(
                enumerate(raw_blocks),
                key=lambda item: (
                    getattr(item[1], "reading_order", None)
                    if getattr(item[1], "reading_order", None) is not None
                    else item[0]
                ),
            )

            parsed_list = page_blocks.setdefault(global_page, [])
            for _, block in ordered_blocks:
                text = (getattr(block, "text", None) or "").strip()
                if not text:
                    continue
                layout_tag = (
                    getattr(block, "layout_tag", None) or "paragraph"
                ).strip()
                if layout_tag.lower() in NOISE_LAYOUT_TAGS:
                    continue
                if PAGE_NUMBER_ONLY_PATTERN.fullmatch(text):
                    continue
                parsed_list.append(ParsedBlock(layoutTag=layout_tag, text=text))

    return [
        ParsedPage(page=page_num, blocks=blocks)
        for page_num, blocks in sorted(page_blocks.items())
    ]


def _parse_markdown_text_to_pages(
    markdown_text: str, batch_start_page: int
) -> list[ParsedPage]:
    """Fallback converter mapping downloaded Markdown text into ``ParsedPage`` blocks."""
    cleaned = markdown_text.strip()
    if not cleaned:
        return []

    page_marker_pattern = re.compile(
        r"(?:^|\n)<!--\s*page\s*(\d+)\s*-->\s*\n", re.IGNORECASE
    )
    parts = page_marker_pattern.split(cleaned)

    pages: list[ParsedPage] = []
    if len(parts) > 1:
        if parts[0].strip():
            pages.append(
                ParsedPage(
                    page=batch_start_page,
                    blocks=[ParsedBlock(layoutTag="paragraph", text=parts[0].strip())],
                )
            )
        for idx in range(1, len(parts), 2):
            local_page = int(parts[idx])
            body = parts[idx + 1].strip() if idx + 1 < len(parts) else ""
            if body:
                pages.append(
                    ParsedPage(
                        page=batch_start_page + local_page - 1,
                        blocks=[ParsedBlock(layoutTag="paragraph", text=body)],
                    )
                )
        return pages

    return [
        ParsedPage(
            page=batch_start_page,
            blocks=[ParsedBlock(layoutTag="paragraph", text=cleaned)],
        )
    ]


def _download_doc_ai_zip_pages(
    doc_ai_client: Any, job_id: str, batch_start_page: int
) -> list[ParsedPage]:
    """Download and extract ``.md`` files from Sarvam Doc AI ZIP output."""
    dl = _call_doc_ai_with_job_id(doc_ai_client.doc_ai.get_download_url, job_id)
    dl_url = getattr(dl, "url", None)
    if not dl_url:
        return []

    resp = httpx.get(dl_url, timeout=30.0)
    resp.raise_for_status()

    pages: list[ParsedPage] = []
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        md_names = sorted(
            name for name in zf.namelist() if name.lower().endswith(".md")
        )
        for offset, name in enumerate(md_names):
            content = zf.read(name).decode("utf-8", errors="replace")
            pages.extend(
                _parse_markdown_text_to_pages(content, batch_start_page + offset)
            )
    return pages


def parse_pdf_with_sarvam_doc_ai(
    pdf_bytes: bytes,
    filename: str,
    language: str = "en-IN",
    poll_interval_sec: float = 2.0,
    timeout_sec: float = 90.0,
    client: Any = None,
) -> list[ParsedPage]:
    """Parse a PDF via Sarvam Document AI using <=20-page batches and global page offsets."""
    doc_ai_client = client if client is not None else get_sarvam_client()
    batches = split_pdf_into_batches(pdf_bytes, max_pages_per_batch=20)
    merged_pages: dict[int, list[ParsedBlock]] = {}

    for batch_idx, (batch_start_page, batch_bytes) in enumerate(batches, start=1):
        batch_filename = (
            filename
            if len(batches) == 1
            else f"{Path(filename).stem}_part{batch_idx}.pdf"
        )
        job = doc_ai_client.doc_ai.parse(
            file=[(batch_filename, io.BytesIO(batch_bytes), "application/pdf")],
            language=language,
            output_format="md",
        )
        job_id = job.job_id

        started = time.monotonic()
        while True:
            status_obj = _call_doc_ai_with_job_id(
                doc_ai_client.doc_ai.get_status, job_id
            )
            status_val = str(getattr(status_obj, "status", "")).lower()

            if status_val in TERMINAL_DOC_AI_STATUSES:
                if status_val in {"failed", "rejected"}:
                    raise IngestionError(
                        "DOC_AI_FAILED",
                        f"Sarvam Doc AI job failed with status '{status_val}'.",
                    )
                break

            elapsed = time.monotonic() - started
            if elapsed >= timeout_sec:
                raise IngestionError(
                    "DOC_AI_TIMEOUT",
                    f"Sarvam Doc AI job timed out after {timeout_sec}s.",
                )

            sleep_sec = min(poll_interval_sec, max(0.0, timeout_sec - elapsed))
            if sleep_sec > 0:
                time.sleep(sleep_sec)

        res = _call_doc_ai_with_job_id(doc_ai_client.doc_ai.get_results, job_id)
        batch_pages = _extract_pages_from_doc_ai_results(res, batch_start_page)

        has_any_blocks = any(page.blocks for page in batch_pages)
        if not has_any_blocks:
            batch_pages = _download_doc_ai_zip_pages(
                doc_ai_client, job_id, batch_start_page
            )

        for parsed_page in batch_pages:
            merged_pages.setdefault(parsed_page.page, []).extend(parsed_page.blocks)

    return [
        ParsedPage(page=page_num, blocks=blocks)
        for page_num, blocks in sorted(merged_pages.items())
        if blocks
    ]


def _is_monospace_span(font_name: str, flags: int) -> bool:
    lowered = font_name.lower()
    if flags & 8:
        return True
    return any(token in lowered for token in MONOSPACE_FONT_TOKENS)


def _is_bold_span(font_name: str, flags: int) -> bool:
    return bool(flags & 16) or "bold" in font_name.lower()


def _looks_like_code(text: str, monospace_ratio: float) -> bool:
    if monospace_ratio >= 0.6:
        return True
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    code_hits = sum(
        1
        for line in lines
        if any(pattern.search(line) for pattern in CODE_LINE_PATTERNS)
    )
    return code_hits >= max(2, math.ceil(len(lines) * 0.5))


def _looks_like_equation(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if "$$" in stripped or "\\[" in stripped or "\\(" in stripped:
        return True
    if MATH_SYMBOL_PATTERN.search(stripped):
        return True
    lines = stripped.splitlines()
    if len(lines) <= 3 and MATH_EXPRESSION_PATTERN.search(stripped):
        return True
    return False


def _wrap_fenced_code(code_text: str) -> str:
    stripped = code_text.strip("\n")
    if stripped.lstrip().startswith("```"):
        return stripped
    lang = "python" if re.search(r"^\s*(?:def|class|import|from)\s+", stripped, re.M) else ""
    return f"```{lang}\n{stripped}\n```"


def parse_pdf_with_pymupdf(pdf_bytes: bytes) -> list[ParsedPage]:
    """Layout-aware deterministic fallback parser powered by PyMuPDF."""
    raw_pages: list[tuple[int, float, list[dict[str, Any]]]] = []
    font_sizes: list[float] = []
    edge_line_counts: Counter[str] = Counter()

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        total_pages = doc.page_count
        for page_idx in range(total_pages):
            page = doc.load_page(page_idx)
            page_height = float(page.rect.height or 792.0)
            page_dict = page.get_text("dict", sort=True)
            text_blocks: list[dict[str, Any]] = []

            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                lines_data = block.get("lines", [])
                if not lines_data:
                    continue

                line_texts: list[str] = []
                total_chars = 0
                mono_chars = 0
                bold_chars = 0
                weighted_size_sum = 0.0

                for line in lines_data:
                    spans = line.get("spans", [])
                    line_buf: list[str] = []
                    for span in spans:
                        span_text = span.get("text", "")
                        if not span_text:
                            continue
                        line_buf.append(span_text)
                        non_ws = len(span_text.strip())
                        if non_ws == 0:
                            continue
                        size = float(span.get("size") or 11.0)
                        font_name = str(span.get("font") or "")
                        flags = int(span.get("flags") or 0)

                        total_chars += non_ws
                        weighted_size_sum += size * non_ws
                        font_sizes.append(size)
                        if _is_monospace_span(font_name, flags):
                            mono_chars += non_ws
                        if _is_bold_span(font_name, flags):
                            bold_chars += non_ws

                    joined_line = "".join(line_buf).rstrip()
                    if joined_line.strip():
                        line_texts.append(joined_line)

                if not line_texts or total_chars == 0:
                    continue

                bbox = block.get("bbox", (0.0, 0.0, 0.0, 0.0))
                raw_text = "\n".join(line_texts)
                stripped = raw_text.strip()

                y0, y1 = float(bbox[1]), float(bbox[3])
                if y0 < page_height * 0.08 or y1 > page_height * 0.92:
                    if len(stripped) <= 120:
                        edge_line_counts[stripped] += 1

                text_blocks.append(
                    {
                        "raw_text": raw_text,
                        "line_texts": line_texts,
                        "avg_size": weighted_size_sum / total_chars,
                        "mono_ratio": mono_chars / total_chars,
                        "bold_ratio": bold_chars / total_chars,
                        "y0": y0,
                        "y1": y1,
                    }
                )

            raw_pages.append((page_idx + 1, page_height, text_blocks))

    median_font_size = statistics.median(font_sizes) if font_sizes else 11.0
    repeat_threshold = max(3, math.ceil(len(raw_pages) * 0.6)) if len(raw_pages) >= 3 else 999
    repeated_edges = {
        text for text, count in edge_line_counts.items() if count >= repeat_threshold
    }

    parsed_pages: list[ParsedPage] = []
    for page_num, page_height, text_blocks in raw_pages:
        blocks: list[ParsedBlock] = []
        for item in text_blocks:
            raw_text = item["raw_text"]
            stripped = raw_text.strip()
            if not stripped:
                continue

            if PAGE_NUMBER_ONLY_PATTERN.fullmatch(stripped):
                continue
            if (
                item["y0"] < page_height * 0.08 or item["y1"] > page_height * 0.92
            ) and stripped in repeated_edges:
                continue

            is_code = _looks_like_code(raw_text, item["mono_ratio"])
            if is_code:
                blocks.append(
                    ParsedBlock(layoutTag="code", text=_wrap_fenced_code(raw_text))
                )
                continue

            line_count = len(item["line_texts"])
            is_bold = item["bold_ratio"] >= 0.6
            is_large = item["avg_size"] >= 1.18 * median_font_size
            is_numbered_heading = bool(HEADING_NUMBER_PATTERN.match(stripped))

            if (
                line_count <= 2
                and len(stripped) <= 140
                and ((is_large and not _looks_like_equation(stripped)) or (is_bold and is_numbered_heading) or is_numbered_heading)
            ):
                normalized_heading = re.sub(r"\s+", " ", stripped)
                layout_tag = (
                    "title"
                    if page_num == 1 and item["avg_size"] >= 1.35 * median_font_size and not is_numbered_heading
                    else "section-title"
                )
                blocks.append(ParsedBlock(layoutTag=layout_tag, text=normalized_heading))
                continue

            if _looks_like_equation(stripped):
                blocks.append(ParsedBlock(layoutTag="equation", text=stripped))
                continue

            dehyphenated = HYPHEN_LINEBREAK_PATTERN.sub(r"\1\2", raw_text)
            normalized_lines = [line.strip() for line in dehyphenated.splitlines() if line.strip()]
            paragraph_text = " ".join(normalized_lines)
            if paragraph_text:
                blocks.append(ParsedBlock(layoutTag="paragraph", text=paragraph_text))

        if blocks:
            parsed_pages.append(ParsedPage(page=page_num, blocks=blocks))

    return parsed_pages


def _split_markdown_into_atomic_units(
    text: str, layout_tag: str
) -> list[tuple[str, str]]:
    """Break a block into atomic semantic units that must never be split mid-construct."""
    tag = layout_tag.lower()
    stripped = text.strip()
    if not stripped:
        return []

    if tag in {"title", "section-title", "heading"}:
        heading_match = MARKDOWN_HEADING_PATTERN.match(stripped)
        clean_title = heading_match.group(2).strip() if heading_match else stripped
        heading_md = stripped if heading_match else f"## {clean_title}"
        return [("heading", heading_md)]

    if tag == "code":
        return [("code", _wrap_fenced_code(stripped))]

    if tag == "equation":
        return [("equation", stripped)]

    if tag == "table":
        return [("table", stripped)]

    lines = stripped.splitlines()
    units: list[tuple[str, str]] = []
    idx = 0
    n = len(lines)
    prose_buf: list[str] = []

    def flush_prose() -> None:
        nonlocal prose_buf
        if prose_buf:
            paragraph = "\n".join(prose_buf).strip()
            if paragraph:
                units.append(("prose", paragraph))
            prose_buf = []

    while idx < n:
        line = lines[idx]
        line_stripped = line.strip()

        if line_stripped.startswith("```"):
            flush_prose()
            code_lines = [line]
            idx += 1
            while idx < n:
                code_lines.append(lines[idx])
                if lines[idx].strip().startswith("```"):
                    idx += 1
                    break
                idx += 1
            else:
                # Ensure unbalanced fences never propagate downstream
                code_lines.append("```")
            units.append(("code", "\n".join(code_lines).strip()))
            continue

        if line_stripped.startswith("$$") or line_stripped.startswith("\\["):
            flush_prose()
            closer = "$$" if line_stripped.startswith("$$") else "\\]"
            math_lines = [line]
            if closer == "$$" and line_stripped.count("$$") >= 2 and len(line_stripped) > 4:
                idx += 1
            elif closer == "\\]" and "\\]" in line_stripped:
                idx += 1
            else:
                idx += 1
                while idx < n:
                    math_lines.append(lines[idx])
                    if closer in lines[idx]:
                        idx += 1
                        break
                    idx += 1
                else:
                    if closer == "$$":
                        math_lines.append("$$")
            units.append(("equation", "\n".join(math_lines).strip()))
            continue

        if (
            line_stripped.startswith("|")
            and line_stripped.endswith("|")
            and idx + 1 < n
            and lines[idx + 1].strip().startswith("|")
        ):
            flush_prose()
            table_lines = [line]
            idx += 1
            while idx < n and lines[idx].strip().startswith("|"):
                table_lines.append(lines[idx])
                idx += 1
            units.append(("table", "\n".join(table_lines).strip()))
            continue

        if MARKDOWN_HEADING_PATTERN.match(line_stripped):
            flush_prose()
            units.append(("heading", line_stripped))
            idx += 1
            continue

        if not line_stripped:
            flush_prose()
            idx += 1
            continue

        prose_buf.append(line)
        idx += 1

    flush_prose()
    return units


def _split_oversized_prose(prose: str, max_chunk_chars: int) -> list[str]:
    """Split oversized prose at sentence boundaries without breaking inline ``$...$`` math."""
    if len(prose) <= max_chunk_chars:
        return [prose]

    raw_sentences = SENTENCE_SPLIT_PATTERN.split(prose)
    # Merge adjacent pieces if splitting happened inside unbalanced inline math `$...$`
    sentences: list[str] = []
    carry = ""
    for part in raw_sentences:
        candidate = f"{carry} {part}".strip() if carry else part.strip()
        if not candidate:
            continue
        unescaped_dollars = len(re.findall(r"(?<!\\)\$", candidate.replace("$$", "")))
        if unescaped_dollars % 2 != 0:
            carry = candidate
        else:
            sentences.append(candidate)
            carry = ""
    if carry:
        sentences.append(carry)

    pieces: list[str] = []
    current = ""
    for sent in sentences:
        if not current:
            current = sent
        elif len(current) + 1 + len(sent) <= max_chunk_chars:
            current = f"{current} {sent}"
        else:
            pieces.append(current)
            current = sent
    if current:
        pieces.append(current)
    return pieces


def _extract_heading_title(heading_md: str) -> str:
    match = MARKDOWN_HEADING_PATTERN.match(heading_md.strip())
    return match.group(2).strip() if match else heading_md.strip()


def _detect_equation(units: list[tuple[str, str]], full_text: str) -> bool:
    if any(kind == "equation" for kind, _ in units):
        return True
    text_no_code = FENCED_CODE_STRIP_PATTERN.sub("", full_text)
    if MATH_SYMBOL_PATTERN.search(text_no_code):
        return True
    return bool(MATH_EXPRESSION_PATTERN.search(text_no_code))


def _detect_code(units: list[tuple[str, str]], full_text: str) -> bool:
    return any(kind == "code" for kind, _ in units) or "```" in full_text


def chunk_parsed_pages(
    pages: list[ParsedPage],
    chapter_id: str,
    chapter_title: str,
    max_chunk_chars: int = 1600,
    min_chunk_chars: int = 250,
) -> list[DocumentChunk]:
    """Pack parsed pages into equation- and code-safe semantic ``DocumentChunk`` items."""
    chunks: list[DocumentChunk] = []
    current_section = "Introduction"

    buf_units: list[tuple[str, str]] = []
    buf_chars = 0
    buf_section = current_section
    buf_start_page = 1
    buf_end_page = 1
    buf_has_body = False

    def flush_chunk() -> None:
        nonlocal buf_units, buf_chars, buf_has_body
        if not buf_units:
            return
        chunk_units = list(buf_units)
        full_text = "\n\n".join(text for _, text in chunk_units).strip()
        buf_units = []
        buf_chars = 0
        buf_has_body = False
        if not full_text:
            return

        chunk_idx = len(chunks)
        chunks.append(
            DocumentChunk(
                chunkId=f"{chapter_id}_c{chunk_idx:03d}",
                chapterId=chapter_id,
                chapterTitle=chapter_title,
                section=buf_section or "Introduction",
                page=buf_start_page,
                pageEnd=buf_end_page,
                text=full_text,
                charCount=len(full_text),
                hasEquation=_detect_equation(chunk_units, full_text),
                hasCode=_detect_code(chunk_units, full_text),
            )
        )

    def append_unit(kind: str, text: str, page_num: int) -> None:
        nonlocal buf_chars, buf_start_page, buf_end_page, buf_section, buf_has_body
        added_len = len(text) if not buf_units else len(text) + 2
        if buf_units and buf_chars + added_len > max_chunk_chars:
            flush_chunk()

        if not buf_units:
            buf_start_page = page_num
            buf_section = current_section

        buf_units.append((kind, text))
        buf_chars = sum(len(u_text) for _, u_text in buf_units) + max(
            0, (len(buf_units) - 1) * 2
        )
        buf_end_page = page_num
        if kind != "heading":
            buf_has_body = True

    for parsed_page in sorted(pages, key=lambda p: p.page):
        page_num = parsed_page.page
        for block in parsed_page.blocks:
            units = _split_markdown_into_atomic_units(block.text, block.layoutTag)
            for kind, unit_text in units:
                if kind == "heading":
                    new_section = _extract_heading_title(unit_text) or current_section
                    if new_section != current_section and buf_units and buf_chars >= min_chunk_chars:
                        flush_chunk()
                    current_section = new_section
                    if buf_units and not buf_has_body:
                        buf_section = current_section
                    append_unit("heading", unit_text, page_num)
                elif kind == "prose" and len(unit_text) > max_chunk_chars:
                    for piece in _split_oversized_prose(unit_text, max_chunk_chars):
                        append_unit("prose", piece, page_num)
                else:
                    append_unit(kind, unit_text, page_num)

    flush_chunk()
    return chunks


def _infer_chapter_title(pages: list[ParsedPage], filename: str) -> str:
    for page in sorted(pages, key=lambda p: p.page):
        for block in page.blocks:
            if block.layoutTag.lower() in {"title", "section-title", "heading"}:
                candidate = _extract_heading_title(block.text)
                if candidate:
                    return candidate
            match = MARKDOWN_HEADING_PATTERN.match(block.text.strip())
            if match:
                return match.group(2).strip()
    cleaned_stem = re.sub(r"[_-]+", " ", Path(filename).stem).strip()
    return cleaned_stem or "Untitled Chapter"


def ingest_pdf(
    pdf_bytes: bytes,
    filename: str,
    title: str | None = None,
    language: str = "en-IN",
    prefer_doc_ai: bool = True,
    doc_ai_client: Any = None,
) -> IngestedChapter:
    """Validate, parse (Sarvam Doc AI with PyMuPDF fallback), and chunk a STEM PDF."""
    started = time.monotonic()
    page_count = validate_pdf_bytes(pdf_bytes)
    chapter_id = slugify_chapter_id(filename, pdf_bytes)
    batch_count = math.ceil(page_count / 20)

    settings = get_settings()
    should_try_doc_ai = prefer_doc_ai and (
        doc_ai_client is not None or settings.sarvam_key_configured
    )

    parser_used: Literal["sarvam_doc_ai", "pymupdf_fallback"]
    fallback_reason: str | None = None
    pages: list[ParsedPage]

    if should_try_doc_ai:
        try:
            pages = parse_pdf_with_sarvam_doc_ai(
                pdf_bytes=pdf_bytes,
                filename=filename,
                language=language,
                client=doc_ai_client,
            )
            if not any(page.blocks for page in pages):
                raise IngestionError(
                    "DOC_AI_EMPTY",
                    "Sarvam Doc AI returned zero parseable text blocks.",
                )
            parser_used = "sarvam_doc_ai"
        except Exception as exc:
            error_code = (
                exc.error_code
                if isinstance(exc, IngestionError)
                else "DOC_AI_ERROR"
            )
            fallback_reason = (
                f"{error_code}: {exc.message}"
                if isinstance(exc, IngestionError)
                else f"DOC_AI_ERROR: {type(exc).__name__}: {str(exc)[:160]}"
            )
            logger.warning(
                "ingestion_doc_ai_fallback",
                extra={
                    "event": f"ingestion_doc_ai_fallback parser=pymupdf_fallback pages={page_count} batches={batch_count}",
                    "error_code": error_code,
                },
            )
            pages = parse_pdf_with_pymupdf(pdf_bytes)
            parser_used = "pymupdf_fallback"
    else:
        fallback_reason = (
            "prefer_doc_ai=False"
            if not prefer_doc_ai
            else "SARVAM_API_KEY not configured"
        )
        pages = parse_pdf_with_pymupdf(pdf_bytes)
        parser_used = "pymupdf_fallback"

    chapter_title = (
        title.strip()
        if title and title.strip()
        else _infer_chapter_title(pages, filename)
    )
    chunks = chunk_parsed_pages(
        pages=pages,
        chapter_id=chapter_id,
        chapter_title=chapter_title,
    )

    if not chunks:
        raise IngestionError(
            "NO_EXTRACTABLE_TEXT",
            "No extractable text was found in the uploaded PDF.",
        )

    latency_ms = round((time.monotonic() - started) * 1000, 2)
    logger.info(
        "ingestion_completed",
        extra={
            "event": (
                f"ingestion_completed parser={parser_used} "
                f"pages={page_count} batches={batch_count} chunks={len(chunks)}"
            ),
            "latency_ms": latency_ms,
        },
    )

    return IngestedChapter(
        chapterId=chapter_id,
        title=chapter_title,
        filename=filename,
        pageCount=page_count,
        parserUsed=parser_used,
        fallbackReason=fallback_reason,
        chunks=chunks,
    )
